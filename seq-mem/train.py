"""Train SimpleModel memorizers on Modal, logging to wandb.

Usage: modal run train.py
"""

import json
from pathlib import Path

import modal

app = modal.App("vpd-memorization-training")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.7.1", "wandb")
    .add_local_python_source("model")
)

WANDB_PROJECT = "VPD-memorization"


def run_name(cfg: dict) -> str:
    return (
        f"V{cfg['n_input_vocab']}_d{cfg['d_MLP']}_O{cfg['n_output_vocab']}"
        f"_F{cfg['n_facts']}_s{cfg['seed']}"
    )


@app.function(image=image, secrets=[modal.Secret.from_name("wandb")], timeout=1800)
def train_one(cfg: dict) -> dict:
    import io

    import torch
    import wandb

    from model import SimpleModel

    torch.manual_seed(cfg["seed"])
    model = SimpleModel(
        n_input_vocab=cfg["n_input_vocab"],
        d_MLP=cfg["d_MLP"],
        n_output_vocab=cfg["n_output_vocab"],
        n_facts=cfg["n_facts"],
        seed=cfg["seed"],
    )
    n_params = sum(p.numel() for p in model.parameters())

    run = wandb.init(project=WANDB_PROJECT, name=run_name(cfg), config={**cfg, "n_params": n_params})

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    max_steps = cfg["max_steps"]
    accuracy = model.evaluate()
    for step in range(max_steps):
        optimizer.zero_grad()
        _, loss = model(model.inputs, model.targets)
        loss.backward()
        optimizer.step()

        if step % 100 == 0 or step == max_steps - 1:
            accuracy = model.evaluate()
            wandb.log({"loss": loss.item(), "accuracy": accuracy}, step=step)
            if accuracy == 1.0 and loss.item() < 0.01:
                break

    final_loss = loss.item()
    accuracy = model.evaluate()
    wandb.log({"loss": final_loss, "accuracy": accuracy, "final_step": step})
    run_url = run.url
    wandb.finish()

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return {
        "cfg": cfg,
        "n_params": n_params,
        "accuracy": accuracy,
        "final_loss": final_loss,
        "steps": step + 1,
        "wandb_url": run_url,
        "state_dict": buffer.getvalue(),
    }


CONFIG_SETS = {
    "v1": [
        {"n_input_vocab": 10, "d_MLP": 16, "n_output_vocab": 5, "n_facts": 50},
        {"n_input_vocab": 10, "d_MLP": 32, "n_output_vocab": 5, "n_facts": 50},
        {"n_input_vocab": 10, "d_MLP": 64, "n_output_vocab": 5, "n_facts": 100},
        {"n_input_vocab": 20, "d_MLP": 32, "n_output_vocab": 10, "n_facts": 200},
        {"n_input_vocab": 20, "d_MLP": 128, "n_output_vocab": 10, "n_facts": 400},
        {"n_input_vocab": 30, "d_MLP": 64, "n_output_vocab": 10, "n_facts": 500},
    ],
    # d_MLP smaller than both vocabularies: tokens must share hidden dimensions.
    "small_d": [
        {"n_input_vocab": 20, "d_MLP": 8, "n_output_vocab": 10, "n_facts": 30},
        {"n_input_vocab": 20, "d_MLP": 8, "n_output_vocab": 10, "n_facts": 100},
        {"n_input_vocab": 30, "d_MLP": 16, "n_output_vocab": 20, "n_facts": 300},
        {"n_input_vocab": 50, "d_MLP": 16, "n_output_vocab": 20, "n_facts": 500},
    ],
}


@app.local_entrypoint()
def main(config_set: str = "v1"):
    base = {"seed": 0, "lr": 3e-3, "max_steps": 50000}
    configs = [{**cfg, **base} for cfg in CONFIG_SETS[config_set]]

    out_dir = Path(__file__).parent / "checkpoints"
    out_dir.mkdir(exist_ok=True)

    summaries = []
    for result in train_one.map(configs):
        name = run_name(result["cfg"])
        (out_dir / f"{name}.pt").write_bytes(result.pop("state_dict"))
        summaries.append(result)
        print(
            f"{name}: accuracy={result['accuracy']:.3f} loss={result['final_loss']:.4f} "
            f"steps={result['steps']} params={result['n_params']} {result['wandb_url']}"
        )

    (out_dir / f"results_{config_set}.json").write_text(json.dumps(summaries, indent=2))
    print(f"\nSaved {len(summaries)} checkpoints to {out_dir}")
