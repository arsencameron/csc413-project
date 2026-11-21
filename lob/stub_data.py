import torch
from torch.utils.data import DataLoader, TensorDataset


def make_loaders(T=100, k=10, batch_size=64, seed=42, sizes=(256, 96, 96)):
    if any(type(value) is not int or value <= 0 for value in (T, batch_size)):
        raise ValueError("T and batch_size must be positive integers")
    if type(k) is not int or k not in (10, 20, 30, 50, 100):
        raise ValueError("k must be one of 10, 20, 30, 50, 100")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if len(sizes) != 3 or any(type(size) is not int or size < 3 for size in sizes):
        raise ValueError("sizes must contain three integers of at least 3")

    loaders = []
    for split, size in enumerate(sizes):
        generator = torch.Generator().manual_seed(seed + split)
        x = torch.randn(size, T, 40, generator=generator, dtype=torch.float32)
        y = (torch.arange(size) % 3)[torch.randperm(size, generator=generator)]
        loaders.append(DataLoader(
            TensorDataset(x, y),
            batch_size=batch_size,
            shuffle=split == 0,
            generator=torch.Generator().manual_seed(seed + 10 + split),
            num_workers=0,
            drop_last=False,
        ))
    return tuple(loaders)
