"""Draw the proposal's two test experiments from saved scores (no model fitting)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "outputs" / "final_evaluation"
FIGURES = ROOT / "report" / "figures"
METHODS = {"tfidf": ("TF-IDF", "#1f5784", "o"), "minilm": ("MiniLM L6", "#a14520", "s")}


def learning_curve():
    values = pd.read_csv(SCORES / "learning_curve.csv")
    target = json.loads((ROOT / "outputs/tfidf_validation/lock.json").read_text())["target_macro_f1"]
    fig, ax = plt.subplots(figsize=(8.5, 3.5), layout="constrained")
    ax.axhline(target, color="#646a72", lw=1, linestyle="--", label=f"Locked target  {target:.4f}")
    for key, (label, color, marker) in METHODS.items():
        rows = values.loc[values.method.eq(key)].sort_values("n_train")
        ax.errorbar(rows.n_train, rows.macro_f1_mean, yerr=rows.macro_f1_sd, marker=marker,
                    capsize=4, lw=2, color=color, label=label)
    counts = sorted(values.n_train.unique())
    ax.set_xscale("log")
    ax.set_xticks(counts, [f"{n:,}" for n in counts])
    ax.minorticks_off()
    ax.set(xlabel="Training labels (log scale)", ylabel="Test Macro-F1")
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(FIGURES / "learning_curve.png", dpi=220)
    plt.close(fig)


def length_pairs():
    scores = pd.read_csv(SCORES / "conditions.csv")
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.5, 3.1), layout="constrained")
    for ax, (method, (label, color, _)) in zip(axes, METHODS.items()):
        paired = scores.loc[scores.budget.eq(10) & scores.method.eq(method)].pivot(
            index="seed", columns="cap", values="macro_f1"
        )[[48, 192]]
        for _, row in paired.iterrows():
            ax.plot([0, 1], row, color=color, alpha=.45, marker=".", lw=1)
        mean = paired.mean()
        ax.plot([0, 1], mean, color=color, marker="o", lw=2.5)
        for x, score in enumerate(mean):
            ax.annotate(f"{score:.3f}", (x, score), xytext=(0, 10 if x else -16),
                        textcoords="offset points", ha="center", color=color, weight="bold")
        ax.set(title=label, xlim=(-.23, 1.23), xlabel="Body subword cap")
        ax.set_xticks([0, 1], ["48", "192"])
        ax.margins(y=.21)
    axes[0].set_ylabel("Test Macro-F1")
    fig.savefig(FIGURES / "length_pairs.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.axisbelow": True, "grid.alpha": .16})
    learning_curve()
    length_pairs()
