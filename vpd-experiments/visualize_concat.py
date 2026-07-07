"""Visualize the VPD decomposition of the concatenated-embedding (2-hot) model view.

Usage: python visualize_concat.py [run_dir_suffix]   e.g. python visualize_concat.py _pdseed1
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

MODEL_NAME = "V10_d16_O5_F50_s0"
N_VOCAB = 10
CI_ALIVE_THRESHOLD = 0.1

DIR_SUFFIX = sys.argv[1] if len(sys.argv) > 1 else ""
RUN_DIR = Path(__file__).parent / "decomposition" / f"{MODEL_NAME}_concat{DIR_SUFFIX}"
FIG_DIR = RUN_DIR / "figures"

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

SLOT_LABELS = [f"t1={i}" for i in range(N_VOCAB)] + [f"t2={i}" for i in range(N_VOCAB)]


def load():
    analysis = torch.load(RUN_DIR / "analysis.pt", weights_only=False)
    ci = {m: analysis["ci_lower_leaky"][m].float().numpy() for m in ["emb", "unemb"]}
    inputs = analysis["inputs"].numpy()
    targets = analysis["targets"].numpy()
    return analysis, ci, inputs, targets


def alive_components(ci_mat: np.ndarray) -> np.ndarray:
    return np.where((ci_mat > CI_ALIVE_THRESHOLD).any(axis=0))[0]


def canonicalize_signs(analysis, anchor_by_module):
    """Flip (V[:, c], U[c, :]) pairs so the anchor vector's strongest entry is positive.

    Pure display convention: the rank-1 product V[:, c] ⊗ U[c, :] is unchanged.
    """
    for module, anchor in anchor_by_module.items():
        V = analysis["component_V"][module]
        U = analysis["component_U"][module]
        for c in range(V.shape[1]):
            vec = V[:, c] if anchor == "V" else U[c]
            if vec[vec.abs().argmax()] < 0:
                V[:, c] *= -1
                U[c] *= -1


def slot_alignment(ci_mat: np.ndarray, inputs: np.ndarray) -> np.ndarray:
    """Mean CI per (input slot, component): slots 0-9 first token, 10-19 second token."""
    out = np.zeros((2 * N_VOCAB, ci_mat.shape[1]))
    for tok in range(N_VOCAB):
        m1 = inputs[:, 0] == tok
        m2 = inputs[:, 1] == tok
        if m1.any():
            out[tok] = ci_mat[m1].mean(axis=0)
        if m2.any():
            out[N_VOCAB + tok] = ci_mat[m2].mean(axis=0)
    return out


def class_alignment(ci_mat: np.ndarray, targets: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((n_classes, ci_mat.shape[1]))
    for c in range(n_classes):
        mask = targets == c
        if mask.any():
            out[c] = ci_mat[mask].mean(axis=0)
    return out


def order_by_argmax(alignment: np.ndarray, alive: np.ndarray) -> np.ndarray:
    return alive[np.argsort(np.argmax(alignment[:, alive], axis=0), kind="stable")]


def heatmap(ax, mat, *, cmap, vmin, vmax, xticklabels, yticklabels, xlabel, ylabel, title):
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(mat.shape[1]), labels=xticklabels, fontsize=7)
    ax.set_yticks(range(mat.shape[0]), labels=yticklabels, fontsize=7)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, color=INK)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def fig_component_alignment(align_emb, align_unemb, order_emb, order_unemb):
    fig, axes = plt.subplots(
        1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [len(order_emb), len(order_unemb)]}
    )
    heatmap(
        axes[0],
        align_emb[:, order_emb],
        cmap="Blues",
        vmin=0,
        vmax=1,
        xticklabels=[str(c) for c in order_emb],
        yticklabels=SLOT_LABELS,
        xlabel="component",
        ylabel="input slot (2-hot position)",
        title="emb (concatenated)\nmean CI by input slot",
    )
    im = heatmap(
        axes[1],
        align_unemb[:, order_unemb],
        cmap="Blues",
        vmin=0,
        vmax=1,
        xticklabels=[str(c) for c in order_unemb],
        yticklabels=[str(c) for c in range(align_unemb.shape[0])],
        xlabel="component",
        ylabel="target class",
        title="unemb\nmean CI by target class",
    )
    axes[0].axhline(N_VOCAB - 0.5, color="#555555", linewidth=1.2)
    fig.colorbar(im, ax=axes, shrink=0.9, label="mean causal importance")
    fig.suptitle(
        "Which component is causally important for which input slot / class "
        "(line separates first-token from second-token slots)",
        y=1.02,
        fontsize=12,
    )
    fig.savefig(FIG_DIR / "component_alignment.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_ci_per_fact(ci, inputs, targets, order_emb, order_unemb):
    fact_order = np.lexsort((inputs[:, 1], inputs[:, 0], targets))
    fact_labels = [f"({inputs[i, 0]},{inputs[i, 1]})->{targets[i]}" for i in fact_order]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 9),
        sharey=True,
        gridspec_kw={"width_ratios": [len(order_emb), len(order_unemb)]},
    )
    for ax, module, order in [(axes[0], "emb", order_emb), (axes[1], "unemb", order_unemb)]:
        mat = ci[module][fact_order][:, order]
        im = heatmap(
            ax,
            mat,
            cmap="Blues",
            vmin=0,
            vmax=1,
            xticklabels=[str(c) for c in order],
            yticklabels=fact_labels,
            xlabel="component",
            ylabel="fact (t1,t2)->class" if module == "emb" else "",
            title=module,
        )
        class_change = np.where(np.diff(targets[fact_order]) != 0)[0]
        for y in class_change:
            ax.axhline(y + 0.5, color="#999999", linewidth=0.7)
    fig.colorbar(im, ax=axes, shrink=0.6, label="causal importance")
    fig.suptitle(
        "Causal importance of each alive component, per fact (rows grouped by target class)",
        y=0.94,
        fontsize=12,
    )
    fig.savefig(FIG_DIR / "ci_per_fact.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_component_weights(analysis, order_emb, order_unemb):
    fig, axes = plt.subplots(
        1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [len(order_emb), len(order_unemb)]}
    )
    emb_V = analysis["component_V"]["emb"].float().numpy()[:, order_emb]
    vmax = np.abs(emb_V).max()
    heatmap(
        axes[0],
        emb_V,
        cmap="RdBu",
        vmin=-vmax,
        vmax=vmax,
        xticklabels=[str(c) for c in order_emb],
        yticklabels=SLOT_LABELS,
        xlabel="component",
        ylabel="input slot (read)",
        title="emb (concatenated): V weights",
    )
    axes[0].axhline(N_VOCAB - 0.5, color="#555555", linewidth=1.2)
    fig.colorbar(axes[0].images[0], ax=axes[0], shrink=0.9)

    unemb_U = analysis["component_U"]["unemb"].float().numpy()[order_unemb].T
    vmax = np.abs(unemb_U).max()
    heatmap(
        axes[1],
        unemb_U,
        cmap="RdBu",
        vmin=-vmax,
        vmax=vmax,
        xticklabels=[str(c) for c in order_unemb],
        yticklabels=[str(i) for i in range(unemb_U.shape[0])],
        xlabel="component",
        ylabel="output class (write)",
        title="unemb: U weights",
    )
    fig.colorbar(axes[1].images[0], ax=axes[1], shrink=0.9)
    fig.suptitle(
        "Component weight structure (emb: which 2-hot slot each component reads; "
        "unemb: which class each component writes)",
        y=1.02,
        fontsize=12,
    )
    fig.savefig(FIG_DIR / "component_weights.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_component_uv(analysis, order_emb, order_unemb):
    """Full V (read) and U (write) vectors of every alive component, per module."""
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 9),
        gridspec_kw={"width_ratios": [len(order_emb), len(order_unemb)]},
    )
    specs = [
        (0, "emb", order_emb, SLOT_LABELS, "input slot", "d_MLP dim"),
        (1, "unemb", order_unemb, [str(i) for i in range(16)], "d_MLP dim", "output class"),
    ]
    for col, module, order, v_row_labels, v_label, u_label in specs:
        V = analysis["component_V"][module].float().numpy()[:, order]
        U = analysis["component_U"][module].float().numpy()[order].T
        for row, (mat, which, ylabel, yticklabels) in enumerate(
            [
                (V, "V (read)", v_label, v_row_labels),
                (U, "U (write)", u_label, [str(i) for i in range(U.shape[0])]),
            ]
        ):
            ax = axes[row, col]
            vmax = np.abs(mat).max()
            heatmap(
                ax,
                mat,
                cmap="RdBu",
                vmin=-vmax,
                vmax=vmax,
                xticklabels=[str(c) for c in order],
                yticklabels=yticklabels,
                xlabel="component" if row == 1 else "",
                ylabel=ylabel,
                title=f"{module}: {which}",
            )
            fig.colorbar(ax.images[0], ax=ax, shrink=0.85)
        if module == "emb":
            axes[0, col].axhline(N_VOCAB - 0.5, color="#555555", linewidth=1.2)
    fig.suptitle(
        "All alive components: read vector V (top) and write vector U (bottom), columns aligned",
        y=1.0,
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "component_UV.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(exist_ok=True)
    analysis, ci, inputs, targets = load()
    canonicalize_signs(analysis, {"emb": "V", "unemb": "U"})

    align_emb = slot_alignment(ci["emb"], inputs)
    align_unemb = class_alignment(ci["unemb"], targets, n_classes=5)
    order_emb = order_by_argmax(align_emb, alive_components(ci["emb"]))
    order_unemb = order_by_argmax(align_unemb, alive_components(ci["unemb"]))

    fig_component_alignment(align_emb, align_unemb, order_emb, order_unemb)
    fig_ci_per_fact(ci, inputs, targets, order_emb, order_unemb)
    fig_component_weights(analysis, order_emb, order_unemb)
    fig_component_uv(analysis, order_emb, order_unemb)

    print(f"Figures written to {FIG_DIR}")
    for module, order in [("emb", order_emb), ("unemb", order_unemb)]:
        l0 = (ci[module] > CI_ALIVE_THRESHOLD).sum(axis=1).mean()
        print(f"{module}: {len(order)} alive components {order.tolist()}, mean CI L0 = {l0:.2f}")

    # How many emb components read across both halves of the 2-hot input?
    emb_V = analysis["component_V"]["emb"].float().numpy()
    for c in order_emb:
        v = np.abs(emb_V[:, c])
        first_half, second_half = v[:N_VOCAB].max(), v[N_VOCAB:].max()
        if min(first_half, second_half) > 0.3 * max(first_half, second_half):
            print(f"emb component {c} reads BOTH halves (|V| max t1: {first_half:.2f}, t2: {second_half:.2f})")


if __name__ == "__main__":
    main()
