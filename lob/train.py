import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import version
import math
from pathlib import Path
import platform
import random
from uuid import uuid4

import numpy as np
import torch
from torch import nn

from lob.metrics import CLASS_MAPPING, compute_metrics
from lob.models import build_model
from lob.run_logging import append_run, git_metadata


@dataclass(frozen=True)
class TrainConfig:
    model: str = "linear"
    source: str = "stub"
    data_path: str = "data/fi2010.npz"
    T: int = 100
    k: int = 10
    seed: int = 42
    epochs: int = 5
    batch_size: int = 64
    lr: float = 0.001
    device: str = "cpu"
    checkpoint_dir: str = "checkpoints"
    results_file: str = "results/runs.jsonl"

    def validate(self):
        if self.source not in ("stub", "fi2010"):
            raise ValueError("source must be stub or fi2010")
        if any(type(value) is not int or value <= 0 for value in (self.T, self.epochs, self.batch_size)):
            raise ValueError("T, epochs, and batch_size must be positive integers")
        if type(self.k) is not int or self.k not in (10, 20, 30, 50, 100):
            raise ValueError("k must be one of 10, 20, 30, 50, 100")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be positive and finite")
        if self.device not in ("cpu", "cuda", "mps"):
            raise ValueError("device must be cpu, cuda, or mps")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is not available")
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is not available")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_epoch(model, loader, optimizer, device):
    model.train()
    loss_sum, count = 0.0, 0
    criterion = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        if not torch.isfinite(loss).item():
            raise ValueError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * y.size(0)
        count += y.size(0)
    if not count:
        raise ValueError("Training loader is empty")
    return loss_sum / count


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    truth, predictions = [], []
    loss_sum, count = 0.0, 0
    criterion = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        if not torch.isfinite(loss).item():
            raise ValueError("Non-finite evaluation loss")
        loss_sum += loss.item() * y.size(0)
        count += y.size(0)
        truth.append(y.cpu())
        predictions.append(logits.argmax(dim=1).cpu())
    if not count:
        raise ValueError("Evaluation loader is empty")
    return {
        **compute_metrics(torch.cat(truth).numpy(), torch.cat(predictions).numpy()),
        "loss": loss_sum / count,
    }


def train(model, train_loader, val_loader, test_loader, config, *, data_metadata=None):
    config.validate()
    split_sizes = {
        name: len(loader.dataset)
        for name, loader in zip(("train", "validation", "test"), (train_loader, val_loader, test_loader))
    }
    if not all(split_sizes.values()):
        raise ValueError("Train, validation, and test datasets must be nonempty")
    seed_everything(config.seed)
    device = torch.device(config.device)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    run_id = uuid4().hex
    checkpoint_path = (Path(config.checkpoint_dir) / run_id / "best.pt").resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=False)
    resolved_config = {**asdict(config), "optimizer": "Adam"}
    metadata = dict(data_metadata or {})
    best_f1 = -math.inf
    for epoch in range(1, config.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        validation = evaluate(model, val_loader, device)
        score = validation["macro_f1"]
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Validation macro-F1 must be finite and in [0, 1]")
        if score > best_f1:
            best_f1 = score
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": epoch,
                "validation_metrics": validation,
                "config": resolved_config,
                "class_mapping": CLASS_MAPPING,
                "data_metadata": metadata,
                "split_sizes": split_sizes,
            }, checkpoint_path)
        print(
            f"Epoch {epoch}/{config.epochs} train_loss={train_loss:.4f} "
            f"val_loss={validation['loss']:.4f} val_macro_f1={score:.4f}"
        )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = evaluate(model, test_loader, device)
    record = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": resolved_config,
        "seed": config.seed,
        "model": config.model,
        "T": config.T,
        "k": config.k,
        "source": config.source,
        "class_mapping": CLASS_MAPPING,
        "data_metadata": metadata,
        "split_sizes": split_sizes,
        "best_epoch": checkpoint["epoch"],
        "validation_metrics": checkpoint["validation_metrics"],
        "test_metrics": test_metrics,
        "checkpoint_path": str(checkpoint_path),
        "device": str(device),
        "versions": {
            "python": platform.python_version(),
            **{package: version(package) for package in ("torch", "numpy", "scikit-learn")},
        },
        "git": git_metadata(),
    }
    append_run(config.results_file, record)
    print(f"Best epoch: {record['best_epoch']}; test_macro_f1={test_metrics['macro_f1']:.4f}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Results: {Path(config.results_file).resolve()}")
    return record


def main():
    parser = argparse.ArgumentParser(description="Train a LOB classifier and log its best-checkpoint metrics")
    parser.add_argument("--source", choices=["stub", "fi2010"], required=True)
    parser.add_argument("--data-path", default="data/fi2010.npz")
    parser.add_argument("--model", choices=["linear"], default="linear")
    parser.add_argument("--T", type=int, default=100)
    parser.add_argument("--k", type=int, choices=[10, 20, 30, 50, 100], default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--results-file", default="results/runs.jsonl")
    config = TrainConfig(**vars(parser.parse_args()))
    try:
        config.validate()
    except ValueError as error:
        parser.error(str(error))

    seed_everything(config.seed)
    loader_args = {"T": config.T, "k": config.k, "batch_size": config.batch_size, "seed": config.seed}
    if config.source == "stub":
        from lob.stub_data import make_loaders

        loaders = make_loaders(**loader_args)
        metadata = {
            "kind": "synthetic",
            "normalization": None,
            "split": "independent_random_tensors",
            "horizon_semantics": "k is validated but does not define a synthetic forecasting target",
        }
    else:
        from lob.data import make_loaders

        try:
            loaders = make_loaders(data_path=config.data_path, **loader_args)
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
        metadata = loaders[0].dataset.metadata
        print(f"FI-2010 windows: {metadata['windowing']['window_counts']}")
        for limitation in metadata["windowing"]["limitations"]:
            print(f"Data limitation: {limitation}")
    model = build_model(config.model)
    train(model, *loaders, config, data_metadata=metadata)


if __name__ == "__main__":
    main()
