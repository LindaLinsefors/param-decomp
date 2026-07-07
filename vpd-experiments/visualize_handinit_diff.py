"""Plot the change in component U/V over training for the hand-init runs:
(final - init) per matrix entry.

Usage: python visualize_handinit_diff.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

INK = "#333333"
MUTED = "#767676"

plt.rcParams.update(
    {
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": "#cccccc",
        "font.size": 9,
        "figure.facecolor": "white",
    }
)

BASE = Path(__file__).parent / "decomposition"
N_VOCAB = 10
SLOT_LABELS = [f"t1={i}" for i in range(N_VOCAB)] + [f"t2={i}" for i in range(N_VOCAB)]


def heatmap(ax, mat, *, yticklabels, ylabel, title):
    vmax = np.abs(mat).max()
    ax.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(mat.shape[1]), labels=[str(c) for c in range(mat.shape[1])], fontsize=7)
    ax.set_yticks(range(mat.shape[0]), labels=yticklabels, fontsize=7)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, color=INK)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot(run_name, module_specs, fname):
    analysis = torch.load(BASE / run_name / "analysis.pt", weights_only=False)
    init = analysis["init_state"]
    n_cols = len(module_specs)
    fig, axes = plt.subplots(2, n_cols, figsize=(5 + 3.5 * n_cols, 8), squeeze=False)
    for col, (module, v_rows, v_label, u_rows, u_label) in enumerate(module_specs):
        dV = (analysis["component_V"][module] - init["component_V"][module]).float().numpy()
        dU = (analysis["component_U"][module] - init["component_U"][module]).float().numpy().T
        heatmap(axes[0][col], dV, yticklabels=v_rows, ylabel=v_label, title=f"{module}: ΔV (read)")
        heatmap(axes[1][col], dU, yticklabels=u_rows, ylabel=u_label, title=f"{module}: ΔU (write)")
        axes[1][col].set_xlabel("component")
        fig.colorbar(axes[0][col].images[0], ax=axes[0][col], shrink=0.85)
        fig.colorbar(axes[1][col].images[0], ax=axes[1][col], shrink=0.85)
        rel_v = np.linalg.norm(dV) / np.linalg.norm(init["component_V"][module].float().numpy())
        rel_u = np.linalg.norm(dU) / np.linalg.norm(init["component_U"][module].float().numpy())
        print(f"{run_name} {module}: rel dV = {rel_v:.3f}, rel dU = {rel_u:.3f}")
    fig.suptitle(
        f"Change over training, final − init ({run_name}): ΔV (top), ΔU (bottom)",
        y=1.0,
        fontsize=12,
    )
    fig.tight_layout()
    out = BASE / run_name / "figures" / fname
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


d_labels = [str(i) for i in range(16)]
tok_labels = [str(i) for i in range(N_VOCAB)]
class_labels = [str(i) for i in range(5)]

plot(
    "V10_d16_O5_F50_s0_handinit",
    [
        ("first_token_emb", tok_labels, "token id", d_labels, "d_MLP dim"),
        ("second_token_emb", tok_labels, "token id", d_labels, "d_MLP dim"),
        ("unemb", d_labels, "d_MLP dim", class_labels, "output class"),
    ],
    "component_UV_diff.png",
)
plot(
    "V10_d16_O5_F50_s0_concat_handinit",
    [
        ("emb", SLOT_LABELS, "input slot", d_labels, "d_MLP dim"),
        ("unemb", d_labels, "d_MLP dim", class_labels, "output class"),
    ],
    "component_UV_diff.png",
)
