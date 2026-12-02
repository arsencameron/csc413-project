"""Turn results/runs.jsonl into the report's tables (results.md) and figures (png + pdf) under results/figures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "runs.jsonl"
FIGURES = ROOT / "results" / "figures"
NAMES = {"deeplob": "DeepLOB (CNN + LSTM)", "transformer": "CNN + Transformer"}
COLORS = {"deeplob": "#0072B2", "transformer": "#D55E00"}  # Okabe-Ito blue and vermillion
RATE_COLORS = ["#E69F00", "#009E73", "#56B4E9", "#000000"]  # Okabe-Ito, lowest to highest rate
CLASS_NAMES = ["down", "stationary", "up"]
BASELINES = {"majority": "Majority class", "linear": "Linear, last snapshot"}
EPOCHS, SEED, LR = 50, 42, 1e-3  # the real experiment runs and the rate both models chose
FOCUS_T, FOCUS_K = 100, 10  # configuration of the sweep, training curves and confusion matrices
F1_SPAN = 0.024  # y-range of every f1_vs_T panel, so the k panels are zoomed equally
WIDTH = 5.5  # NeurIPS text width in inches

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    runs = [json.loads(line) for line in RESULTS.read_text().splitlines() if line.strip()]
    deep = [r for r in runs if "history" in r and r["epochs"] == EPOCHS and r["seed"] == SEED and r["model"] in NAMES]
    grid = {(r["model"], r["T"], r["k"]): r for r in deep if r["lr"] == LR}
    sweep = {(r["model"], r["lr"]): r for r in deep if (r["T"], r["k"]) == (FOCUS_T, FOCUS_K)}
    baselines = {(r["k"], r["model"]): r for r in runs if r["model"] in BASELINES}  # drops reruns
    windows, horizons = sorted({T for _, T, _ in grid}), sorted({k for _, _, k in grid})
    rates = sorted({lr for _, lr in sweep})
    cells = lambda r: f"{r['test']['macro_f1']:.3f} | {r['test']['accuracy']:.3f} | {r['val']['epoch']}"

    lines = [f"## Main results (test set, lr={LR}, seed {SEED}, {EPOCHS} epochs, best validation epoch)", "",
             "| k | T | " + " | ".join(f"{NAMES[m]} macro-F1 | {NAMES[m]} accuracy | {NAMES[m]} best epoch" for m in NAMES) + " |",
             "|" + "---|" * (2 + 3 * len(NAMES))]
    lines += [f"| {k} | {T} | " + " | ".join(cells(grid[m, T, k]) for m in NAMES) + " |" for k in horizons for T in windows]
    if baselines:
        lines += ["", f"## Baselines (test set, T={FOCUS_T})", "", "| k | model | macro-F1 | accuracy |", "|---|---|---|---|"]
        lines += [f"| {k} | {BASELINES[m]} | {baselines[k, m]['test']['macro_f1']:.3f} | {baselines[k, m]['test']['accuracy']:.3f} |"
                  for k in horizons for m in BASELINES if (k, m) in baselines]
    lines += ["", f"## Learning-rate sweep (T={FOCUS_T}, k={FOCUS_K})", "",
              "| model | lr | val macro-F1 | test macro-F1 | best epoch |", "|---|---|---|---|---|"]
    lines += [f"| {NAMES[m]} | {lr:g} | {sweep[m, lr]['val']['macro_f1']:.3f} | {sweep[m, lr]['test']['macro_f1']:.3f} | "
              f"{sweep[m, lr]['val']['epoch']} |" for m in NAMES for lr in rates]
    (FIGURES / "results.md").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, len(horizons), figsize=(WIDTH, 2.2))
    for ax, k in zip(axes, horizons):
        scores = {m: [grid[m, T, k]["test"]["macro_f1"] for T in windows] for m in NAMES}
        for m in NAMES:
            ax.plot(windows, scores[m], "o-", color=COLORS[m], label=NAMES[m])
        middle = (min(map(min, scores.values())) + max(map(max, scores.values()))) / 2
        ax.set(xlabel="Window length T (snapshots)", ylabel="Test macro-F1", xticks=windows,
               ylim=(middle - F1_SPAN / 2, middle + F1_SPAN / 2))
        ax.text(0.03, 0.95, f"k = {k}", transform=ax.transAxes, va="top", weight="bold")
        ax.grid(axis="y", alpha=0.3)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, "f1_vs_T")

    fig, (loss_ax, f1_ax) = plt.subplots(1, 2, figsize=(WIDTH, 2.4))
    for m in NAMES:
        run = grid[m, FOCUS_T, FOCUS_K]
        epochs, best = [h["epoch"] for h in run["history"]], run["val"]["epoch"]
        loss_ax.plot(epochs, [h["train_loss"] for h in run["history"]], ":", color=COLORS[m], label="train")
        loss_ax.plot(epochs, [h["val_loss"] for h in run["history"]], "-", color=COLORS[m], label="validation")
        f1_ax.plot(epochs, [h["val_macro_f1"] for h in run["history"]], "-", color=COLORS[m], label=NAMES[m])
        for ax, key in ((loss_ax, "val_loss"), (f1_ax, "val_macro_f1")):
            ax.plot(best, run["history"][best - 1][key], "*", color=COLORS[m], ms=11, mec="black", mew=0.6, zorder=3,
                    label=f"best epoch ({best})" if ax is f1_ax else None)
    loss_ax.set(xlabel="Epoch", ylabel="Cross-entropy loss")
    f1_ax.set(xlabel="Epoch", ylabel="Validation macro-F1")
    loss_ax.grid(alpha=0.3); f1_ax.grid(alpha=0.3)
    handles = loss_ax.get_legend_handles_labels()[0][:2]  # line styles only: colour is the model
    loss_ax.legend([plt.Line2D([], [], ls=h.get_linestyle(), color="gray") for h in handles], ["train", "validation"], loc="lower left")
    fig.legend(*f1_ax.get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07), fontsize=7)
    fig.tight_layout()
    save(fig, "training_curves")

    fig, axes = plt.subplots(len(horizons), len(NAMES), figsize=(WIDTH, 2.35 * len(horizons)), squeeze=False,
                             sharey=True, layout="constrained")
    for row, k in zip(axes, horizons):
        for ax, m in zip(row, NAMES):
            matrix = np.array(grid[m, FOCUS_T, k]["test"]["confusion_matrix"], dtype=float)
            matrix /= matrix.sum(1, keepdims=True)
            image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
            for i, j in np.ndindex(matrix.shape):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color="white" if matrix[i, j] > 0.5 else "black")
            ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                   xlabel="Predicted class", title=f"{NAMES[m]}, k = {k}")
            ax.title.set_size(8)
            ax.spines[:].set_visible(False)
        row[0].set(ylabel="True class")
    fig.colorbar(image, ax=axes, shrink=0.6, label="Fraction of true class")
    save(fig, "confusion")

    fig, axes = plt.subplots(1, len(NAMES), figsize=(WIDTH, 2.3), sharey=True)
    for ax, m in zip(axes, NAMES):
        for lr, color in zip(rates, RATE_COLORS):
            history = sweep[m, lr]["history"]
            ax.plot([h["epoch"] for h in history], [h["val_macro_f1"] for h in history], color=color, label=f"{lr:g}")
        ax.set(xlabel="Epoch")
        ax.text(0.97, 0.05, NAMES[m], transform=ax.transAxes, ha="right", weight="bold", color=COLORS[m])
        ax.grid(alpha=0.3)
    axes[0].set(ylabel="Validation macro-F1")
    axes[0].legend(title="Learning rate", ncol=2, loc="lower left", bbox_to_anchor=(0.25, 0.12))
    fig.tight_layout()
    save(fig, "lr_sweep")
    print(f"{len(deep)} deep runs, {len(grid)} grid, {len(sweep)} sweep, {len(baselines)} baseline -> {FIGURES}")


if __name__ == "__main__":
    main()
