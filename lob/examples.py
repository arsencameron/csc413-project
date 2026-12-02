"""Plot one correct and one wrong test prediction of a trained model, with the mid-price it saw."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from lob.data import make_loaders
from lob.models import MODELS

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "results" / "figures"
CLASS_NAMES = ["down", "stationary", "up"]
AFTER = 10  # snapshots shown after the window, which the model never sees
ASK, BID = 0, 2  # columns of the best ask and best bid price


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="deeplob")
    parser.add_argument("--T", type=int, default=100)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--weights", default=None, help="defaults to results/weights/<model>_T<T>_k<k>.pt")
    args = parser.parse_args()
    weights = args.weights or ROOT / "results" / "weights" / f"{args.model}_T{args.T}_k{args.k}.pt"

    data = make_loaders(T=args.T, k=args.k, batch_size=512)[2].dataset  # test windows, in time order
    model = MODELS[args.model]()
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        probs = torch.cat([model(data.x[torch.as_tensor(ends)[:, None] + torch.arange(1 - args.T, 1)]).softmax(1)
                           for ends in torch.as_tensor(data.ends).split(512)])
    confidence, pred = probs.max(1)
    truth = data.y[data.ends]
    ends = torch.as_tensor(data.ends)
    has_after = torch.zeros(len(ends), dtype=torch.bool)
    has_after[:-AFTER] = ends[AFTER:] - ends[:-AFTER] == AFTER  # the next snapshots belong to the same stock and day

    # the most confident caught move, and the most confident mistake
    picks = {"Correct": (confidence * (has_after & (pred == truth) & (truth != 1))).argmax().item(),
             "Wrong": (confidence * (has_after & (pred != truth))).argmax().item()}
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.3))
    for ax, (name, i) in zip(axes, picks.items()):
        end = ends[i].item()
        rows = data.x[end - args.T + 1:end + AFTER + 1]
        steps = range(1 - args.T, AFTER + 1)
        ax.plot(steps, (rows[:, ASK] + rows[:, BID]) / 2, color="black", lw=1)
        ax.axvspan(0, AFTER, color="0.85", lw=0)
        ax.set(xlabel="Snapshot (0 = time of prediction)",
               title=f"{name}\ntrue {CLASS_NAMES[truth[i]]}, predicted {CLASS_NAMES[pred[i]]} (p = {confidence[i]:.2f})")
        ax.title.set_size(8)
        print(name, "test window", i, "probabilities", [round(p, 3) for p in probs[i].tolist()])
    axes[0].set(ylabel="Mid-price (z-score)")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"examples.{ext}", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    main()
