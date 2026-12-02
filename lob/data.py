"""FI-2010 loaders: per-stock z-score and windows that stay inside one stock."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "fi2010.npz"
HORIZONS = (10, 20, 30, 50, 100)
SPLITS = ("train", "val", "test")
BOOK_COLS = [f"{side}_{kind}_{lvl}" for lvl in range(1, 11)
             for side, kind in (("ask", "price"), ("ask", "vol"), ("bid", "price"), ("bid", "vol"))]


class Windows(Dataset):
    """Each item is the last T snapshots and the label of the final one.

    A window is kept only if it lies inside one segment, so none mixes stocks, days or splits.
    """

    def __init__(self, x, y, segment, T):
        self.x, self.y, self.T = torch.from_numpy(x), torch.from_numpy(y), T
        ends = np.arange(T - 1, len(x))
        self.ends = ends[segment[ends] == segment[ends - T + 1]]

    def __len__(self):
        return len(self.ends)

    def __getitem__(self, i):
        end = self.ends[i]
        return self.x[end - self.T + 1:end + 1], self.y[end]


def make_loaders(T=100, k=10, batch_size=64, seed=42, path=DATA_FILE):
    """Train, validation and test loaders of (batch, T, 40) windows with labels 0 down, 1 stationary, 2 up."""
    if k not in HORIZONS:
        raise ValueError(f"k must be one of {HORIZONS}")

    if not Path(path).exists():
        raise FileNotFoundError(f"{path} is missing; run `python -m lob.build_data` first")
    data = np.load(path)
    stock, day, split = data["stock"], data["day"], data["split"]
    x = np.stack([data[c] for c in BOOK_COLS], axis=1).astype(np.float64)
    y = data[f"label_k{k}"].astype(np.int64)

    # z-score each stock with statistics from its own training rows only
    for s in np.unique(stock):
        rows, fit = stock == s, x[(stock == s) & (split == "train")]
        x[rows] = (x[rows] - fit.mean(0)) / fit.std(0)
    x = x.astype(np.float32)

    # a new segment starts wherever the stock, day or split changes
    key = np.char.add(np.char.add(stock.astype(str), day), split)
    segment = np.r_[0, np.cumsum(key[1:] != key[:-1])]

    return tuple(
        DataLoader(Windows(x[split == name], y[split == name], segment[split == name], T),
                   batch_size=batch_size, shuffle=name == "train",
                   generator=torch.Generator().manual_seed(seed))
        for name in SPLITS)
