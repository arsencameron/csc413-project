import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from lob.metrics import CLASS_MAPPING


FEATURE_NAMES = [
    f"{side}_{kind}_{level}"
    for level in range(1, 11)
    for side, kind in (("ask", "price"), ("ask", "vol"), ("bid", "price"), ("bid", "vol"))
]


class WindowDataset(Dataset):
    def __init__(self, features, labels, starts, T, metadata):
        self.features = features
        self.labels = labels
        self.starts = starts
        self.T = T
        self.metadata = metadata

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = int(self.starts[index])
        return self.features[start:start + self.T], self.labels[start + self.T - 1]


def make_loaders(data_path="data/fi2010.npz", T=100, k=10, batch_size=64, seed=42):
    if any(type(value) is not int or value <= 0 for value in (T, batch_size)):
        raise ValueError("T and batch_size must be positive integers")
    if type(k) is not int or k not in (10, 20, 30, 50, 100):
        raise ValueError("k must be one of 10, 20, 30, 50, 100")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    path = Path(data_path).resolve()
    label_column = f"label_k{k}"
    required = ["stock", "day", "split", *FEATURE_NAMES, label_column]
    with np.load(path, allow_pickle=False) as archive:
        missing = set(required) - set(archive.files)
        if missing:
            raise ValueError(f"FI-2010 archive is missing columns: {sorted(missing)}")
        arrays = {name: archive[name] for name in required}
    stock, day, split = (arrays[name] for name in ("stock", "day", "split"))
    if stock.ndim != 1 or not stock.size or any(a.shape != stock.shape for a in arrays.values()):
        raise ValueError("FI-2010 columns must be nonempty, equal-length 1D arrays")
    if stock.dtype.kind not in "iu" or not np.isin(stock, [1, 2, 3, 4, 5]).all():
        raise ValueError("stock IDs must be integers in {1, 2, 3, 4, 5}")
    if not np.isin(split, ["train", "val", "test"]).all():
        raise ValueError("split must contain only train, val, or test")
    if not np.isin(day, ["1-7", "8", "9", "10"]).all() or not np.array_equal(day == "1-7", split != "test"):
        raise ValueError("Notebook day groups must be 1-7 for train/val and 8, 9, or 10 for test")
    labels = arrays[label_column]
    if labels.dtype.kind not in "iu" or not np.isin(labels, [0, 1, 2]).all():
        raise ValueError("Exported labels must already be integers in {0, 1, 2}; do not remap them")
    if any(arrays[name].dtype.kind not in "fiu" for name in FEATURE_NAMES):
        raise ValueError("Order-book features must be numeric")
    features = np.column_stack([arrays[name] for name in FEATURE_NAMES]).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Order-book features must be finite")

    statistics = {}
    for stock_id in np.unique(stock):
        mask = stock == stock_id
        training = features[mask & (split == "train")].astype(np.float64)
        if not len(training):
            raise ValueError(f"Stock {stock_id} has no training snapshots to fit normalization")
        mean, std = training.mean(axis=0), training.std(axis=0)
        scale = np.where(std == 0, 1.0, std)
        features[mask] = (features[mask] - mean) / scale
        statistics[str(stock_id)] = {
            "mean": mean.tolist(), "scale": scale.tolist(), "training_snapshots": len(training),
        }
    if not np.isfinite(features).all():
        raise ValueError("Normalization produced non-finite features")

    boundaries = np.flatnonzero(np.r_[
        True,
        (stock[1:] != stock[:-1]) | (day[1:] != day[:-1]) | (split[1:] != split[:-1]),
        True,
    ])
    starts = {name: [] for name in ("train", "val", "test")}
    for begin, end in zip(boundaries[:-1], boundaries[1:]):
        if end - begin >= T:
            starts[str(split[begin])].append(np.arange(begin, end - T + 1, dtype=np.int64))
    for name in starts:
        if not starts[name]:
            raise ValueError(f"No {name} windows of length T={T} fit within the exported segments")
        starts[name] = np.concatenate(starts[name])

    metadata = {
        "kind": "fi2010",
        "source_path": str(path),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "feature_names": FEATURE_NAMES.copy(),
        "label_column": label_column,
        "class_mapping": CLASS_MAPPING.copy(),
        "normalization": {
            "input": "NoAuction_DecPre",
            "method": "per_stock_per_feature_train_zscore",
            "ddof": 0,
            "zero_variance_scale": 1.0,
            "stocks": statistics,
        },
        "split": {
            "policy": "notebook_exported_per_stock_80_20_days_1_7_test_days_8_10",
            "snapshot_counts": {name: int(np.sum(split == name)) for name in starts},
            "stock_boundaries": "exported_stock_ids_from_notebook_cuts",
        },
        "windowing": {
            "T": T,
            "stride": 1,
            "boundaries": ["stock", "split", "day_group", "contiguous_segment"],
            "window_counts": {name: len(indices) for name, indices in starts.items()},
            "target": "supplied_label_at_last_snapshot",
            "future_label_purge": False,
            "limitations": [
                "Individual day boundaries within the exported 1-7 block are unavailable.",
                "Supplied labels are unchanged; future-label overlap across boundaries is not excluded.",
            ],
        },
    }
    features = torch.from_numpy(features)
    labels = torch.from_numpy(labels.astype(np.int64))
    return tuple(
        DataLoader(
            WindowDataset(features, labels, indices, T, metadata),
            batch_size=batch_size,
            shuffle=name == "train",
            generator=torch.Generator().manual_seed(seed + offset),
            num_workers=0,
            drop_last=False,
        )
        for offset, (name, indices) in enumerate(starts.items())
    )
