"""VPD training initialized from the hand-made lookup-table decomposition.

Components start as: embeddings V = identity (one-hot per token), U = embedding rows;
unemb V = class readout directions, U = identity. The CI MLP is pre-fitted to the
hand CI pattern (1 iff the fact uses the component's token/class) before training.

Usage: modal run decompose_handinit.py
"""

from pathlib import Path

import modal

app = modal.App("vpd-memorization-handinit")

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

WANDB_PROJECT = "VPD-memorization"

MODEL_CFG = {"n_input_vocab": 10, "d_MLP": 16, "n_output_vocab": 5, "n_facts": 50, "seed": 0}
MODEL_NAME = "V10_d16_O5_F50_s0"
STEPS = 10000
CI_PREFIT_STEPS = 5000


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
def decompose(checkpoint_bytes: bytes) -> dict:
    import io

    import torch
    import wandb
    from torch.utils.data import DataLoader, IterableDataset

    from model import SimpleModel
    from param_decomp.configs import Cadence, PDConfig, RuntimeConfig
    from param_decomp.optimize import Trainer

    device = "cpu"
    n_vocab = MODEL_CFG["n_input_vocab"]
    n_classes = MODEL_CFG["n_output_vocab"]

    target_model = SimpleModel(**MODEL_CFG)
    target_model.load_state_dict(torch.load(io.BytesIO(checkpoint_bytes), map_location=device))
    target_model.eval()

    inputs = target_model.inputs.clone()
    targets_tensor = target_model.targets.clone()

    class FullBatchFacts(IterableDataset):
        def __iter__(self):
            while True:
                yield inputs

    pd_config = PDConfig(
        seed=0,
        n_mask_samples=1,
        ci_config={"mode": "layerwise", "fn_type": "mlp", "hidden_dims": [16]},
        sampling="continuous",
        sigmoid_type="leaky_hard",
        decomposition_targets=[
            {"module_pattern": "first_token_emb", "C": n_vocab},
            {"module_pattern": "second_token_emb", "C": n_vocab},
            {"module_pattern": "unemb", "C": n_classes},
        ],
        use_delta_component=True,
        loss_metrics=[
            {"type": "ImportanceMinimalityLoss", "coeff": 3e-3, "pnorm": 1.0, "beta": 0},
            {"type": "StochasticReconLoss", "coeff": 1.0},
            {"type": "StochasticReconLayerwiseLoss", "coeff": 1.0},
        ],
        components_optimizer={
            "lr_schedule": {"start_val": 1e-3, "fn_type": "cosine", "warmup_pct": 0.0, "final_val_frac": 0.0}
        },
        ci_fn_optimizer={
            "lr_schedule": {"start_val": 1e-3, "fn_type": "cosine", "warmup_pct": 0.0, "final_val_frac": 0.0}
        },
        steps=STEPS,
        batch_size=MODEL_CFG["n_facts"],
        faithfulness_warmup_steps=0,
    )
    runtime_config = RuntimeConfig(autocast_bf16=False, device=device, dp=None)

    trainer = Trainer(
        target_model=target_model,
        run_batch=run_batch,
        reconstruction_loss=recon_loss_kl,
        pd_config=pd_config,
        runtime_config=runtime_config,
    )
    cm = trainer.component_model

    # ---- Set components to the hand-made construction ----
    target_sd = {k: v.clone() for k, v in target_model.state_dict().items()}
    with torch.no_grad():
        for emb in ["first_token_emb", "second_token_emb"]:
            cm.components[emb].V.data = torch.eye(n_vocab)
            cm.components[emb].U.data = target_sd[f"{emb}.weight"].clone()
        cm.components["unemb"].V.data = target_sd["unemb.weight"].T.clone()
        cm.components["unemb"].U.data = torch.eye(n_classes)

    # ---- Pre-fit the CI MLP to the hand CI pattern ----
    hand_ci = {
        "first_token_emb": torch.nn.functional.one_hot(inputs[:, 0], n_vocab).float(),
        "second_token_emb": torch.nn.functional.one_hot(inputs[:, 1], n_vocab).float(),
        "unemb": torch.nn.functional.one_hot(targets_tensor, n_classes).float(),
    }
    with torch.no_grad():
        cache = cm(inputs, cache_type="input").cache
    prefit_opt = torch.optim.Adam(cm.ci_fn.parameters(), lr=1e-3)
    for _ in range(CI_PREFIT_STEPS):
        prefit_opt.zero_grad()
        ci = cm.calc_causal_importances(pre_weight_acts=cache, sampling="continuous")
        loss = sum(
            torch.nn.functional.mse_loss(ci.lower_leaky[k], hand_ci[k])
            + torch.nn.functional.mse_loss(ci.upper_leaky[k], hand_ci[k])
            for k in hand_ci
        )
        loss.backward()
        prefit_opt.step()
    with torch.no_grad():
        ci0 = cm.calc_causal_importances(pre_weight_acts=cache, sampling="continuous")
        prefit_err = {
            k: (ci0.lower_leaky[k] - hand_ci[k]).abs().max().item() for k in hand_ci
        }

    init_state = {
        "component_V": {n: cm.components[n].V.detach().clone() for n in cm.target_module_paths},
        "component_U": {n: cm.components[n].U.detach().clone() for n in cm.target_module_paths},
        "component_weight": {
            n: (cm.components[n].V.detach() @ cm.components[n].U.detach()).clone()
            for n in cm.target_module_paths
        },
        "ci_lower_leaky": {k: v.detach().clone() for k, v in ci0.lower_leaky.items()},
    }

    # ---- Standard VPD training from this starting point ----
    run = wandb.init(
        project=WANDB_PROJECT,
        name=f"vpd_handinit_{MODEL_NAME}",
        config={"target_model": MODEL_CFG, "ci_prefit_steps": CI_PREFIT_STEPS,
                **pd_config.model_dump(mode="json")},
    )

    class WandbSink:
        def __init__(self):
            self.final_snapshot = None

        def log(self, metrics, step):
            wandb.log(metrics, step=step)

        def console(self, *lines):
            pass

        def checkpoint(self, snapshot):
            self.final_snapshot = snapshot

        def finish(self):
            wandb.finish()

    sink = WandbSink()
    trainer.run(DataLoader(FullBatchFacts(), batch_size=None), sink, Cadence(train_log_every=100), eval_loop=None)
    run_url = run.url
    sink.finish()
    assert sink.final_snapshot is not None

    # ---- Post-training analysis + drift from the hand init ----
    cm.eval()
    with torch.no_grad():
        target_out = cm(inputs, cache_type="input")
        ci = cm.calc_causal_importances(
            pre_weight_acts=target_out.cache, sampling="continuous", detach_inputs=True
        )
        analysis = {
            "inputs": inputs,
            "targets": targets_tensor,
            "logits": target_out.output,
            "ci_lower_leaky": {k: v.detach().clone() for k, v in ci.lower_leaky.items()},
            "ci_upper_leaky": {k: v.detach().clone() for k, v in ci.upper_leaky.items()},
            "weight_deltas": {k: v.detach().clone() for k, v in cm.calc_weight_deltas().items()},
            "component_V": {},
            "component_U": {},
            "component_weight_sum": {},
            "target_weight": {k: v.clone() for k, v in target_sd.items()},
            "init_state": init_state,
        }
        drift = {}
        for name in cm.target_module_paths:
            comp = cm.components[name]
            analysis["component_V"][name] = comp.V.detach().clone()
            analysis["component_U"][name] = comp.U.detach().clone()
            analysis["component_weight_sum"][name] = comp.weight.detach().clone()

            w_init = init_state["component_weight"][name]  # (v_dim, u_dim) summed per component below
            V0, U0 = init_state["component_V"][name], init_state["component_U"][name]
            V1, U1 = comp.V.detach(), comp.U.detach()
            per_comp_rel = []
            for c in range(V0.shape[1]):
                w0 = torch.outer(V0[:, c], U0[c])
                w1 = torch.outer(V1[:, c], U1[c])
                per_comp_rel.append(((w1 - w0).norm() / w0.norm().clamp_min(1e-9)).item())
            ci_diff = (ci.lower_leaky[name] - init_state["ci_lower_leaky"][name]).abs()
            drift[name] = {
                "mean_rel_component_change": sum(per_comp_rel) / len(per_comp_rel),
                "max_rel_component_change": max(per_comp_rel),
                "mean_abs_ci_change": ci_diff.mean().item(),
                "max_abs_ci_change": ci_diff.max().item(),
                "final_ci_l0": (ci.lower_leaky[name] > 0.1).float().sum(dim=-1).mean().item(),
            }
        del w_init

    analysis_buffer = io.BytesIO()
    torch.save(analysis, analysis_buffer)
    snapshot_buffer = io.BytesIO()
    torch.save(sink.final_snapshot.component_model, snapshot_buffer)

    return {
        "wandb_url": run_url,
        "prefit_max_ci_error": prefit_err,
        "drift": drift,
        "analysis": analysis_buffer.getvalue(),
        "component_model_state": snapshot_buffer.getvalue(),
    }


@app.local_entrypoint()
def main():
    checkpoint_path = Path(__file__).parent / "checkpoints" / f"{MODEL_NAME}.pt"
    result = decompose.remote(checkpoint_path.read_bytes())

    out_dir = Path(__file__).parent / "decomposition" / f"{MODEL_NAME}_handinit"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis.pt").write_bytes(result["analysis"])
    (out_dir / "component_model.pt").write_bytes(result["component_model_state"])

    print(f"wandb run: {result['wandb_url']}")
    print(f"CI prefit max error per module: {result['prefit_max_ci_error']}")
    for name, d in result["drift"].items():
        print(f"{name}:")
        for k, v in d.items():
            print(f"  {k}: {v:.4f}")
    print(f"Saved to {out_dir}")
