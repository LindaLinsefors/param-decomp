"""Visualize the VPD decomposition of a SimpleModel run.

Usage: python visualize.py [run_dir_name]   e.g. python visualize.py V10_d16_O5_F50_s0_pdseed1
"""

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

CI_ALIVE_THRESHOLD = 0.1

RUN_NAME = sys.argv[1] if len(sys.argv) > 1 else "V10_d16_O5_F50_s0"
RUN_DIR = Path(__file__).parent / "decomposition" / RUN_NAME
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

MODULES = ["first_token_emb", "second_token_emb", "unemb"]
MODULE_TITLES = {
    "first_token_emb": "first_token_emb",
    "second_token_emb": "second_token_emb",
    "unemb": "unemb",
}


def load():
    analysis = torch.load(RUN_DIR / "analysis.pt", weights_only=False)
    ci = {m: analysis["ci_lower_leaky"][m].float().numpy() for m in MODULES}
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


def group_mean_ci(ci_mat: np.ndarray, groups: np.ndarray, n_groups: int) -> np.ndarray:
    out = np.zeros((n_groups, ci_mat.shape[1]))
    for g in range(n_groups):
        mask = groups == g
        if mask.any():
            out[g] = ci_mat[mask].mean(axis=0)
    return out


def order_by_argmax(alignment: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """Order alive component indices by which group they respond to most."""
    return alive[np.argsort(np.argmax(alignment[:, alive], axis=0), kind="stable")]


def thin_ticks(labels, max_ticks):
    n = len(labels)
    if n <= max_ticks:
        return list(range(n)), labels
    step = math.ceil(n / max_ticks)
    idx = list(range(0, n, step))
    return idx, [labels[i] for i in idx]


def heatmap(ax, mat, *, cmap, vmin, vmax, xticklabels, yticklabels, xlabel, ylabel, title):
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    xt, xl = thin_ticks(xticklabels, 60)
    yt, yl = thin_ticks(yticklabels, 50)
    ax.set_xticks(xt, labels=xl, fontsize=7)
    ax.set_yticks(yt, labels=yl, fontsize=7)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, color=INK)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def fig_component_alignment(ci, inputs, targets, comp_order, n_vocab, n_classes):
    """Mean CI of each component, grouped by the token / class it should care about."""
    total_c = sum(len(comp_order[m]) for m in MODULES)
    figsize = (max(13.0, 0.22 * total_c + 6), max(3.6, 0.3 * n_vocab + 1.2))
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    specs = [
        ("first_token_emb", inputs[:, 0], n_vocab, "first token"),
        ("second_token_emb", inputs[:, 1], n_vocab, "second token"),
        ("unemb", targets, n_classes, "target class"),
    ]
    for ax, (module, groups, n_groups, group_label) in zip(axes, specs):
        order = comp_order[module]
        alignment = group_mean_ci(ci[module], groups, n_groups)[:, order]
        im = heatmap(
            ax,
            alignment,
            cmap="Blues",
            vmin=0,
            vmax=1,
            xticklabels=[str(c) for c in order],
            yticklabels=[str(g) for g in range(n_groups)],
            xlabel="component",
            ylabel=group_label,
            title=f"{MODULE_TITLES[module]}\nmean CI by {group_label}",
        )
    fig.colorbar(im, ax=axes, shrink=0.9, label="mean causal importance")
    fig.suptitle("Which component is causally important for which token / class", y=1.1, fontsize=12)
    fig.savefig(FIG_DIR / "component_alignment.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_ci_per_fact(ci, inputs, targets, comp_order):
    """Per-fact CI across alive components, facts sorted by target class."""
    fact_order = np.lexsort((inputs[:, 1], inputs[:, 0], targets))
    fact_labels = [
        f"({inputs[i, 0]},{inputs[i, 1]})->{targets[i]}" for i in fact_order
    ]
    total_c = sum(len(comp_order[m]) for m in MODULES)
    figsize = (max(13.0, 0.22 * total_c + 6), max(9.0, min(22.0, 0.05 * len(fact_order) + 7)))
    fig, axes = plt.subplots(1, 3, figsize=figsize, sharey=True)
    for ax, module in zip(axes, MODULES):
        order = comp_order[module]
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
            ylabel="fact (t1,t2)->class" if module == MODULES[0] else "",
            title=MODULE_TITLES[module],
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


def fig_component_weights(analysis, comp_order, n_vocab):
    """Signed component read/write weights, diverging scale."""
    total_c = sum(len(comp_order[m]) for m in MODULES)
    figsize = (max(13.0, 0.22 * total_c + 6), max(3.6, 0.3 * n_vocab + 1.2))
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    specs = [
        ("first_token_emb", "V", "token id (read)"),
        ("second_token_emb", "V", "token id (read)"),
        ("unemb", "U", "output class (write)"),
    ]
    for ax, (module, which, ylabel) in zip(axes, specs):
        order = comp_order[module]
        if which == "V":
            mat = analysis["component_V"][module].float().numpy()[:, order]
        else:
            mat = analysis["component_U"][module].float().numpy()[order].T
        vmax = np.abs(mat).max()
        im = heatmap(
            ax,
            mat,
            cmap="RdBu",
            vmin=-vmax,
            vmax=vmax,
            xticklabels=[str(c) for c in order],
            yticklabels=[str(i) for i in range(mat.shape[0])],
            xlabel="component",
            ylabel=ylabel,
            title=f"{MODULE_TITLES[module]}: {which} weights",
        )
        fig.colorbar(im, ax=ax, shrink=0.9)
    fig.suptitle(
        "Component weight structure (embeddings: which token each component reads; "
        "unemb: which class each component writes)",
        y=1.06,
        fontsize=12,
    )
    fig.savefig(FIG_DIR / "component_weights.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_component_uv(analysis, comp_order):
    """Full V (read) and U (write) vectors of every alive component, per module."""
    row_labels = {
        "first_token_emb": ("token id", "d_MLP dim"),
        "second_token_emb": ("token id", "d_MLP dim"),
        "unemb": ("d_MLP dim", "output class"),
    }
    total_c = sum(len(comp_order[m]) for m in MODULES)
    d_mlp = analysis["target_weight"]["unemb.weight"].shape[1]
    figsize = (max(14.0, 0.25 * total_c + 6), max(8.0, min(18.0, 0.09 * d_mlp + 7)))
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    for col, module in enumerate(MODULES):
        order = comp_order[module]
        V = analysis["component_V"][module].float().numpy()[:, order]
        U = analysis["component_U"][module].float().numpy()[order].T
        v_label, u_label = row_labels[module]
        for row, (mat, which, ylabel) in enumerate([(V, "V (read)", v_label), (U, "U (write)", u_label)]):
            ax = axes[row, col]
            vmax = np.abs(mat).max()
            heatmap(
                ax,
                mat,
                cmap="RdBu",
                vmin=-vmax,
                vmax=vmax,
                xticklabels=[str(c) for c in order],
                yticklabels=[str(i) for i in range(mat.shape[0])],
                xlabel="component" if row == 1 else "",
                ylabel=ylabel,
                title=f"{MODULE_TITLES[module]}: {which}",
            )
            fig.colorbar(ax.images[0], ax=ax, shrink=0.85)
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
    canonicalize_signs(
        analysis,
        {"first_token_emb": "V", "second_token_emb": "V", "unemb": "U"},
    )
    n_vocab = analysis["target_weight"]["first_token_emb.weight"].shape[0]
    n_classes = analysis["target_weight"]["unemb.weight"].shape[0]

    comp_order = {}
    specs = {
        "first_token_emb": (inputs[:, 0], n_vocab),
        "second_token_emb": (inputs[:, 1], n_vocab),
        "unemb": (targets, n_classes),
    }
    for module, (groups, n_groups) in specs.items():
        alive = alive_components(ci[module])
        alignment = group_mean_ci(ci[module], groups, n_groups)
        comp_order[module] = order_by_argmax(alignment, alive)

    fig_component_alignment(ci, inputs, targets, comp_order, n_vocab, n_classes)
    fig_ci_per_fact(ci, inputs, targets, comp_order)
    fig_component_weights(analysis, comp_order, n_vocab)
    fig_component_uv(analysis, comp_order)

    print(f"Figures written to {FIG_DIR}")
    for module in MODULES:
        alive = comp_order[module]
        l0 = (ci[module] > CI_ALIVE_THRESHOLD).sum(axis=1).mean()
        print(f"{module}: {len(alive)} alive components {alive.tolist()}, mean CI L0 = {l0:.2f}")


if __name__ == "__main__":
    main()
