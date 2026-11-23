"""Majority-class baseline: always predict the most common training label."""
import argparse
import json
from datetime import datetime, timezone

import torch
from torch import nn

from lob.data import HORIZONS, make_loaders
from lob.train import ROOT, evaluate


class MajorityClass(nn.Module):
    """Majority-class baseline: same logits (log training class frequencies) for every input.

    Not in MODELS: it has no trainable parameters, so run it with `python -m lob.baselines`.
    """

    def __init__(self, train_labels):
        super().__init__()
        counts = torch.bincount(train_labels, minlength=3).float()
        self.register_buffer("logits", (counts / counts.sum()).log())

    def forward(self, x):
        return self.logits.expand(x.shape[0], 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--T", type=int, default=100)
    parser.add_argument("--k", type=int, choices=HORIZONS, default=10)
    parser.add_argument("--results-file", default=str(ROOT / "results" / "runs.jsonl"))
    args = parser.parse_args()

    train, val, test = make_loaders(T=args.T, k=args.k, batch_size=4096)
    train_labels = train.dataset.y[train.dataset.ends]
    model = MajorityClass(train_labels)

    record = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "model": "majority", "T": args.T, "k": args.k,
              "val": evaluate(model, val, torch.device("cpu")),
              "test": evaluate(model, test, torch.device("cpu"))}
    print(f"majority class = {int(model.logits.argmax())}, "
          f"test_macro_f1={record['test']['macro_f1']:.4f} test_accuracy={record['test']['accuracy']:.4f}")
    with open(args.results_file, "a") as f:
        f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()