"""Score a hand-made lookup-table decomposition against the learned VPD solution.

The hand construction: one component per vocab token in each embedding (V = one-hot
of the token, U = that token's embedding vector; CI = 1 iff the input contains the
token) and one component per class in the unembedding (V = the class's readout
direction, U = one-hot of the class; CI = 1 iff the fact's target is the class).

Usage: modal run test_handmade.py [--model-name V10_d16_O5_F50_s0] [--learned-run <dir>]
"""

from pathlib import Path

import modal

app = modal.App("vpd-handmade-test")

REPO = Path(__file__).parent.parent  # the param-decomp repo this folder lives in

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("wandb")
    .add_local_file(REPO / "pyproject.toml", "/repo/pyproject.toml", copy=True)
    .add_local_file(REPO / "README.md", "/repo/README.md", copy=True)
    .add_local_file(REPO / "LICENSE", "/repo/LICENSE", copy=True)
    .add_local_file(REPO / "MANIFEST.in", "/repo/MANIFEST.in", copy=True)
    .add_local_dir(REPO / "param_decomp", "/repo/param_decomp", copy=True)
    .run_commands("pip install /repo")
    .add_local_python_source("model")
)

MODEL_CFGS = {
    "V10_d16_O5_F50_s0": {"n_input_vocab": 10, "d_MLP": 16, "n_output_vocab": 5, "n_facts": 50, "seed": 0},
    "V10_d32_O5_F50_s0": {"n_input_vocab": 10, "d_MLP": 32, "n_output_vocab": 5, "n_facts": 50, "seed": 0},
    "V10_d64_O5_F100_s0": {"n_input_vocab": 10, "d_MLP": 64, "n_output_vocab": 5, "n_facts": 100, "seed": 0},
    "V20_d32_O10_F200_s0": {"n_input_vocab": 20, "d_MLP": 32, "n_output_vocab": 10, "n_facts": 200, "seed": 0},
    "V20_d128_O10_F400_s0": {"n_input_vocab": 20, "d_MLP": 128, "n_output_vocab": 10, "n_facts": 400, "seed": 0},
    "V30_d64_O10_F500_s0": {"n_input_vocab": 30, "d_MLP": 64, "n_output_vocab": 10, "n_facts": 500, "seed": 0},
}
STEPS = 10000
N_REPEATS = 200

LOSS_METRICS = [
    {"type": "ImportanceMinimalityLoss", "coeff": 3e-3, "pnorm": 1.0, "beta": 0},
    {"type": "StochasticReconLoss", "coeff": 1.0},
    {"type": "StochasticReconLayerwiseLoss", "coeff": 1.0},
]
COEFFS = {"ImportanceMinimalityLoss": 3e-3, "StochasticReconLoss": 1.0, "StochasticReconLayerwiseLoss": 1.0}


def run_batch(model, batch):
    return model(batch)


def recon_loss_kl(pred, target):
    import torch
    import torch.nn.functional as F

    assert pred.shape == target.shape
    log_q = torch.log_softmax(pred, dim=-1)
    p = torch.softmax(target, dim=-1)
    n_positions = pred.numel() // pred.shape[-1]
    return F.kl_div(log_q, p, reduction="sum"), n_positions


@app.function(image=image, secrets=[modal.Secret.from_name("wandb")], timeout=3600)
def score(model_name: str, checkpoint_bytes: bytes, learned_state_bytes: bytes) -> dict:
    import io

    import torch

    from model import SimpleModel
    from param_decomp.component_model import CIOutputs, ComponentModel
    from param_decomp.configs import PDConfig
    from param_decomp.decomposition_targets import resolve_decomposition_targets
    from param_decomp.metrics.context import MetricContext
    from param_decomp.metrics.dispatch import instantiate_metrics

    model_cfg = MODEL_CFGS[model_name]
    device = "cpu"
    torch.manual_seed(0)

    def make_target():
        m = SimpleModel(**model_cfg)
        m.load_state_dict(torch.load(io.BytesIO(checkpoint_bytes), map_location=device))
        m.eval()
        m.requires_grad_(False)
        return m

    def make_pd_config(c_emb, c_unemb):
        return PDConfig(
            seed=0,
            n_mask_samples=1,
            ci_config={"mode": "layerwise", "fn_type": "mlp", "hidden_dims": [16]},
            sampling="continuous",
            sigmoid_type="leaky_hard",
            decomposition_targets=[
                {"module_pattern": "first_token_emb", "C": c_emb},
                {"module_pattern": "second_token_emb", "C": c_emb},
                {"module_pattern": "unemb", "C": c_unemb},
            ],
            use_delta_component=True,
            loss_metrics=LOSS_METRICS,
            components_optimizer={"lr_schedule": {"start_val": 1e-3, "fn_type": "cosine", "warmup_pct": 0.0, "final_val_frac": 0.0}},
            ci_fn_optimizer={"lr_schedule": {"start_val": 1e-3, "fn_type": "cosine", "warmup_pct": 0.0, "final_val_frac": 0.0}},
            steps=STEPS,
            batch_size=model_cfg["n_facts"],
        )

    def make_component_model(pd_config):
        target = make_target()
        targets = resolve_decomposition_targets(target, pd_config.decomposition_targets)
        cm = ComponentModel(
            target_model=target,
            run_batch=run_batch,
            decomposition_targets=targets,
            ci_config=pd_config.ci_config,
            sigmoid_type=pd_config.sigmoid_type,
        )
        cm.to(device)
        return cm

    def evaluate(cm, ci_outputs, inputs):
        pd_config_for_metrics = make_pd_config(1, 1)  # C not used by these metrics
        metrics, _ = instantiate_metrics(pd_config_for_metrics, cm, device)
        weight_deltas = cm.calc_weight_deltas()
        with torch.no_grad():
            out = cm(inputs, cache_type="input")
            ctx = MetricContext(
                model=cm,
                batch=inputs,
                target_out=out.output,
                pre_weight_acts=out.cache,
                ci=ci_outputs,
                weight_deltas=weight_deltas,
                step=STEPS,
                total_steps=STEPS,
                use_delta_component=True,
                sampling="continuous",
                n_mask_samples=1,
                reconstruction_loss=recon_loss_kl,
                is_eval=False,
            )
            sums = {name: 0.0 for name in metrics}
            for _ in range(N_REPEATS):
                for name, m in metrics.items():
                    sums[name] += m.update(ctx).item()
        losses = {name: s / N_REPEATS for name, s in sums.items()}
        losses["total"] = sum(COEFFS[n] * v for n, v in losses.items() if n in COEFFS)
        losses["rel_weight_delta"] = {
            name: (weight_deltas[name].norm() / cm.target_weight(name).norm()).item()
            for name in weight_deltas
        }
        losses["ci_l0"] = {
            name: (v > 0.1).float().sum(dim=-1).mean().item()
            for name, v in ci_outputs.lower_leaky.items()
        }
        return losses

    # ---------------- Hand-made construction ----------------
    n_vocab = model_cfg["n_input_vocab"]
    n_classes = model_cfg["n_output_vocab"]
    hand_cm = make_component_model(make_pd_config(c_emb=n_vocab, c_unemb=n_classes))
    target_sd = make_target().state_dict()
    inputs = make_target().inputs.clone()
    targets_tensor = make_target().targets.clone()

    with torch.no_grad():
        for emb in ["first_token_emb", "second_token_emb"]:
            comp = hand_cm.components[emb]
            comp.V.data = torch.eye(n_vocab)
            comp.U.data = target_sd[f"{emb}.weight"].clone()
        comp = hand_cm.components["unemb"]
        comp.V.data = target_sd["unemb.weight"].T.clone()
        comp.U.data = torch.eye(n_classes)

    def one_hot_ci(indices, n):
        return torch.nn.functional.one_hot(indices, n).float()

    hand_ci_dict = {
        "first_token_emb": one_hot_ci(inputs[:, 0], n_vocab),
        "second_token_emb": one_hot_ci(inputs[:, 1], n_vocab),
        "unemb": one_hot_ci(targets_tensor, n_classes),
    }
    hand_ci = CIOutputs(
        lower_leaky=hand_ci_dict,
        upper_leaky={k: v.clone() for k, v in hand_ci_dict.items()},
        pre_sigmoid={k: v.clone() for k, v in hand_ci_dict.items()},
    )
    hand_losses = evaluate(hand_cm, hand_ci, inputs)

    # ---------------- Learned decomposition ----------------
    learned_cm = make_component_model(
        make_pd_config(c_emb=2 * n_vocab, c_unemb=4 * n_classes)
    )
    learned_cm.load_state_dict(torch.load(io.BytesIO(learned_state_bytes), map_location=device))
    learned_cm.eval()
    with torch.no_grad():
        out = learned_cm(inputs, cache_type="input")
        learned_ci = learned_cm.calc_causal_importances(
            pre_weight_acts=out.cache, sampling="continuous", detach_inputs=True
        )
    learned_losses = evaluate(learned_cm, learned_ci, inputs)

    return {"hand": hand_losses, "learned": learned_losses}


@app.local_entrypoint()
def main(model_name: str = "V10_d16_O5_F50_s0", learned_run: str = ""):
    learned_run = learned_run or model_name
    base = Path(__file__).parent
    checkpoint_bytes = (base / "checkpoints" / f"{model_name}.pt").read_bytes()
    learned_state_bytes = (base / "decomposition" / learned_run / "component_model.pt").read_bytes()

    result = score.remote(model_name, checkpoint_bytes, learned_state_bytes)

    for which in ["hand", "learned"]:
        r = result[which]
        print(f"\n=== {which} ===")
        for k in ["ImportanceMinimalityLoss", "StochasticReconLoss", "StochasticReconLayerwiseLoss", "total"]:
            print(f"  {k}: {r[k]:.6f}")
        print(f"  rel_weight_delta: { {k: round(v, 4) for k, v in r['rel_weight_delta'].items()} }")
        print(f"  ci_l0: { {k: round(v, 2) for k, v in r['ci_l0'].items()} }")
