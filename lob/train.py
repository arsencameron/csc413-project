"""Train a model, keep the epoch with the best validation macro-F1, score it once on test, log the run."""
import argparse
import json
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.nn.functional import cross_entropy

from lob.data import HORIZONS, make_loaders
from lob.models import MODELS

ROOT = Path(__file__).resolve().parent.parent
CLASSES = [0, 1, 2]  # down, stationary, up


@torch.no_grad()
def evaluate(model, loader, device):
    """Loss, macro-F1, accuracy, per-class precision and recall, and confusion matrix over a whole loader."""
    model.eval()
    logits, truth = map(torch.cat, zip(*[(model(x.to(device)).cpu(), y) for x, y in loader]))
    pred = logits.argmax(1)
    precision, recall, f1, _ = precision_recall_fscore_support(truth, pred, labels=CLASSES, zero_division=0)
    return {"loss": cross_entropy(logits, truth).item(),
            "macro_f1": float(f1.mean()),
            "accuracy": float(accuracy_score(truth, pred)),
            "per_class_precision": precision.tolist(),
            "per_class_recall": recall.tolist(),
            "confusion_matrix": confusion_matrix(truth, pred, labels=CLASSES).tolist()}


def train(model, loaders, args):
    """Returns the run record that is appended to the results file."""
    train_loader, val_loader, test_loader = loaders
    device = torch.device(args.device)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    run_id = uuid4().hex
    checkpoint = Path(args.checkpoint_dir) / run_id / "best.pt"
    checkpoint.parent.mkdir(parents=True)

    best, history = {"macro_f1": -1.0}, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = cross_entropy(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
        val = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": loss_sum / len(train_loader.dataset),
                        "val_loss": val["loss"], "val_macro_f1": val["macro_f1"]})
        print(f"epoch {epoch}/{args.epochs} train_loss={history[-1]['train_loss']:.4f} "
              f"val_loss={val['loss']:.4f} val_macro_f1={val['macro_f1']:.4f}", flush=True)
        if val["macro_f1"] > best["macro_f1"]:
            best = {**val, "epoch": epoch}
            torch.save(model.state_dict(), checkpoint)

    model.load_state_dict(torch.load(checkpoint, map_location=device))
    test = evaluate(model, test_loader, device)
    print(f"best epoch {best['epoch']}: test_macro_f1={test['macro_f1']:.4f} test_accuracy={test['accuracy']:.4f}")

    record = {"run_id": run_id, "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              **vars(args), "val": best, "test": test, "history": history, "checkpoint": str(checkpoint),
              "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                    capture_output=True, text=True).stdout.strip()}
    Path(args.results_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.results_file, "a") as f:
        f.write(json.dumps(record) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="linear")
    parser.add_argument("--T", type=int, default=100, help="snapshots per window")
    parser.add_argument("--k", type=int, choices=HORIZONS, default=10, help="label horizon")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints"))
    parser.add_argument("--results-file", default=str(ROOT / "results" / "runs.jsonl"))
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    loaders = make_loaders(T=args.T, k=args.k, batch_size=args.batch_size, seed=args.seed)
    print("windows:", {name: len(loader.dataset) for name, loader in zip(("train", "val", "test"), loaders)})
    train(MODELS[args.model](), loaders, args)


if __name__ == "__main__":
    main()
