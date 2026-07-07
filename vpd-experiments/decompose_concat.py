"""VPD on the 2-matrix (concatenated-embedding, 2-hot input) view of the trained model.

Usage: modal run decompose_concat.py
"""

from pathlib import Path

import modal

app = modal.App("vpd-memorization-decomposition-concat")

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
C_EMB = 40
C_UNEMB = 20
STEPS = 10000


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
def decompose(checkpoint_bytes: bytes, pd_seed: int = 0) -> dict:
    import io

    import torch
    import wandb
    from torch.utils.data import DataLoader, IterableDataset

    from model import SimpleModel, TwoHotModel
    from param_decomp.configs import Cadence, PDConfig, RuntimeConfig
    from param_decomp.optimize import Trainer

    device = "cpu"
    simple_model = SimpleModel(**MODEL_CFG)
    simple_model.load_state_dict(torch.load(io.BytesIO(checkpoint_bytes), map_location=device))
    simple_model.eval()

    target_model = TwoHotModel.from_simple_model(simple_model)
    target_model.eval()
    with torch.no_grad():
        assert torch.allclose(
            simple_model(simple_model.inputs), target_model(target_model.inputs), atol=1e-5
        ), "TwoHotModel must be equivalent to SimpleModel"
        assert (
            (target_model(target_model.inputs).argmax(-1) == target_model.targets).all()
        ), "target model should memorize perfectly"

    inputs = target_model.inputs.clone()

    class FullBatchFacts(IterableDataset):
        def __iter__(self):
            while True:
                yield inputs

    pd_config = PDConfig(
        seed=pd_seed,
        n_mask_samples=1,
        ci_config={"mode": "layerwise", "fn_type": "mlp", "hidden_dims": [16]},
        sampling="continuous",
        sigmoid_type="leaky_hard",
        decomposition_targets=[
            {"module_pattern": "emb", "C": C_EMB},
            {"module_pattern": "unemb", "C": C_UNEMB},
        ],
        use_delta_component=True,
        loss_metrics=[
            {"type": "ImportanceMinimalityLoss", "coeff": 3e-3, "pnorm": 1.0, "beta": 0},
            {"type": "StochasticReconLoss", "coeff": 1.0},
            {"type": "StochasticReconLayerwiseLoss", "coeff": 1.0},
        ],
        components_optimizer={
            "lr_schedule": {
                "start_val": 1e-3,
                "fn_type": "cosine",
                "warmup_pct": 0.0,
                "final_val_frac": 0.0,
            }
        },
        ci_fn_optimizer={
            "lr_schedule": {
                "start_val": 1e-3,
                "fn_type": "cosine",
                "warmup_pct": 0.0,
                "final_val_frac": 0.0,
            }
        },
        steps=STEPS,
        batch_size=MODEL_CFG["n_facts"],
        faithfulness_warmup_steps=200,
        faithfulness_warmup_lr=0.01,
        faithfulness_warmup_weight_decay=0.1,
    )
    runtime_config = RuntimeConfig(autocast_bf16=False, device=device, dp=None)

    run_suffix = f"_pdseed{pd_seed}" if pd_seed != 0 else ""
    run = wandb.init(
        project=WANDB_PROJECT,
        name=f"vpd_concat_{MODEL_NAME}{run_suffix}",
        config={"target_model": MODEL_CFG, **pd_config.model_dump(mode="json")},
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
    train_loader = DataLoader(FullBatchFacts(), batch_size=None)

    trainer = Trainer(
        target_model=target_model,
        run_batch=run_batch,
        reconstruction_loss=recon_loss_kl,
        pd_config=pd_config,
        runtime_config=runtime_config,
    )
    trainer.run(train_loader, sink, Cadence(train_log_every=100), eval_loop=None)
    run_url = run.url
    sink.finish()
    assert sink.final_snapshot is not None

    component_model = trainer.component_model
    component_model.eval()
    with torch.no_grad():
        target_out = component_model(inputs, cache_type="input")
        ci = component_model.calc_causal_importances(
            pre_weight_acts=target_out.cache,
            detach_inputs=True,
            sampling="continuous",
        )
        analysis = {
            "inputs": inputs,
            "targets": target_model.targets.clone(),
            "logits": target_out.output,
            "ci_lower_leaky": {k: v.detach().clone() for k, v in ci.lower_leaky.items()},
            "ci_upper_leaky": {k: v.detach().clone() for k, v in ci.upper_leaky.items()},
            "weight_deltas": {
                k: v.detach().clone() for k, v in component_model.calc_weight_deltas().items()
            },
            "component_V": {},
            "component_U": {},
            "component_weight_sum": {},
            "target_weight": {},
        }
        for name in component_model.target_module_paths:
            comp = component_model.components[name]
            analysis["component_V"][name] = comp.V.detach().clone()
            analysis["component_U"][name] = comp.U.detach().clone()
            analysis["component_weight_sum"][name] = comp.weight.detach().clone()
        for name, param in target_model.state_dict().items():
            analysis["target_weight"][name] = param.clone()

    analysis_buffer = io.BytesIO()
    torch.save(analysis, analysis_buffer)
    snapshot_buffer = io.BytesIO()
    torch.save(sink.final_snapshot.component_model, snapshot_buffer)

    ci_l0 = {
        name: (v > 0.1).float().sum(dim=-1).mean().item()
        for name, v in analysis["ci_lower_leaky"].items()
    }
    return {
        "wandb_url": run_url,
        "ci_l0": ci_l0,
        "analysis": analysis_buffer.getvalue(),
        "component_model_state": snapshot_buffer.getvalue(),
    }


@app.local_entrypoint()
def main(pd_seed: int = 0):
    checkpoint_path = Path(__file__).parent / "checkpoints" / f"{MODEL_NAME}.pt"
    result = decompose.remote(checkpoint_path.read_bytes(), pd_seed)

    dir_suffix = f"_pdseed{pd_seed}" if pd_seed != 0 else ""
    out_dir = Path(__file__).parent / "decomposition" / f"{MODEL_NAME}_concat{dir_suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis.pt").write_bytes(result["analysis"])
    (out_dir / "component_model.pt").write_bytes(result["component_model_state"])

    print(f"wandb run: {result['wandb_url']}")
    print(f"CI L0 (mean components active per fact, threshold 0.1): {result['ci_l0']}")
    print(f"Saved analysis + component model to {out_dir}")
