import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from lob.data import FEATURE_NAMES, make_loaders


class FI2010DataTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "fi2010.npz"
        rows = []
        for stock in (1, 2):
            rows.extend((stock, "1-7", "train") for _ in range(12))
            rows.extend((stock, "1-7", "val") for _ in range(3))
        for day in ("8", "9", "10"):
            for stock in (1, 2):
                rows.extend((stock, day, "test") for _ in range(3))
        stock, day, split = zip(*rows)
        self.arrays = {
            "stock": np.array(stock, dtype=np.int8),
            "day": np.array(day),
            "split": np.array(split),
        }
        index = np.arange(len(rows))
        for j, name in enumerate(FEATURE_NAMES):
            self.arrays[name] = (index * (j + 1) + np.array(stock) * 100).astype(np.float32)
        self.arrays[FEATURE_NAMES[-1]] = np.array(stock, dtype=np.float32) * 100
        for j, k in enumerate((10, 20, 30, 50, 100)):
            self.arrays[f"label_k{k}"] = ((index + j) % 3).astype(np.int8)
        self.save()

    def save(self):
        np.savez_compressed(self.path, **self.arrays)

    def load(self, **kwargs):
        return make_loaders(data_path=self.path, T=2, batch_size=5, **kwargs)

    def test_feature_order_shapes_and_exported_split_counts(self):
        self.assertEqual(FEATURE_NAMES[:4], ["ask_price_1", "ask_vol_1", "bid_price_1", "bid_vol_1"])
        self.assertEqual(FEATURE_NAMES[-4:], ["ask_price_10", "ask_vol_10", "bid_price_10", "bid_vol_10"])
        loaders = self.load()
        self.assertEqual([len(loader.dataset) for loader in loaders], [22, 4, 12])
        for loader in loaders:
            x, y = next(iter(loader))
            self.assertEqual(x.shape[1:], (2, 40))
            self.assertEqual(x.dtype, torch.float32)
            self.assertEqual(y.dtype, torch.int64)
            self.assertEqual(y.ndim, 1)
            self.assertEqual(sum(len(y) for _, y in loader), len(loader.dataset))
        self.assertIsInstance(loaders[0].sampler, RandomSampler)
        self.assertIsInstance(loaders[1].sampler, SequentialSampler)
        self.assertIsInstance(loaders[2].sampler, SequentialSampler)

    def test_no_window_crosses_available_boundaries(self):
        for loader, split in zip(self.load(), ("train", "val", "test")):
            for start in loader.dataset.starts:
                for key in ("stock", "day", "split"):
                    values = self.arrays[key][start:start + 2]
                    self.assertTrue(np.all(values == values[0]))
                self.assertEqual(self.arrays["split"][start], split)

    def test_endpoint_labels_all_horizons_are_not_remapped_or_purged(self):
        for k in (10, 20, 30, 50, 100):
            with self.subTest(k=k):
                for loader in self.load(k=k):
                    dataset = loader.dataset
                    for index, start in enumerate(dataset.starts):
                        _, y = dataset[index]
                        self.assertEqual(y.item(), self.arrays[f"label_k{k}"][start + 1])
                self.assertEqual(len(self.load(k=k)[0].dataset), 22)

    def test_per_stock_per_feature_training_only_scaler_and_constant_feature(self):
        loaders = self.load()
        metadata = loaders[0].dataset.metadata
        original = np.column_stack([self.arrays[name] for name in FEATURE_NAMES])
        for stock in (1, 2):
            training = original[(self.arrays["stock"] == stock) & (self.arrays["split"] == "train")]
            mean = training.mean(axis=0, dtype=np.float64)
            std = training.std(axis=0, dtype=np.float64)
            scale = np.where(std == 0, 1, std)
            stats = metadata["normalization"]["stocks"][str(stock)]
            np.testing.assert_allclose(stats["mean"], mean)
            np.testing.assert_allclose(stats["scale"], scale)
            self.assertEqual(stats["scale"][-1], 1)
            for loader in loaders:
                for index, start in enumerate(loader.dataset.starts):
                    if self.arrays["stock"][start] == stock:
                        expected = (original[start:start + 2] - mean) / scale
                        np.testing.assert_allclose(loader.dataset[index][0].numpy(), expected, rtol=1e-6, atol=1e-6)
        self.assertEqual(json.loads(json.dumps(metadata, allow_nan=False)), metadata)
        self.assertEqual(metadata["split"]["snapshot_counts"], {"train": 24, "val": 6, "test": 18})
        self.assertFalse(metadata["windowing"]["future_label_purge"])

    def test_validation_and_test_values_cannot_change_training_statistics(self):
        before = self.load()
        old_stats = before[0].dataset.metadata["normalization"]
        held_out = self.arrays["split"] != "train"
        for name in FEATURE_NAMES:
            self.arrays[name][held_out] += 10000
        self.save()
        after = self.load()
        self.assertEqual(old_stats, after[0].dataset.metadata["normalization"])
        self.assertTrue(torch.equal(before[0].dataset[0][0], after[0].dataset[0][0]))
        self.assertFalse(torch.equal(before[1].dataset[0][0], after[1].dataset[0][0]))

    def test_seed_reproducibility_and_lazy_shared_storage(self):
        first, second = self.load(seed=5), self.load(seed=5)
        for left, right in zip(first, second):
            for (x1, y1), (x2, y2) in zip(left, right):
                self.assertTrue(torch.equal(x1, x2))
                self.assertTrue(torch.equal(y1, y2))
        self.assertEqual(first[0].dataset.features.ndim, 2)
        self.assertEqual(first[0].dataset.features.data_ptr(), first[1].dataset.features.data_ptr())

    def test_short_segments_and_invalid_arguments(self):
        loaders = make_loaders(data_path=self.path, T=3)
        self.assertEqual([len(loader.dataset) for loader in loaders], [20, 2, 6])
        for kwargs in (
            {"T": 4}, {"T": 0}, {"T": True}, {"k": 15},
            {"batch_size": 0}, {"seed": -1}, {"seed": 2**32},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                make_loaders(data_path=self.path, **kwargs)
        with self.assertRaises(FileNotFoundError):
            make_loaders(data_path=self.path.with_name("missing.npz"))

    def test_invalid_archive_schema_and_values(self):
        original = {key: value.copy() for key, value in self.arrays.items()}
        for case in ("missing", "shape", "nonfinite", "labels", "split", "day", "stock", "no_training"):
            with self.subTest(case=case):
                self.arrays = {key: value.copy() for key, value in original.items()}
                if case == "missing":
                    del self.arrays["ask_price_1"]
                elif case == "shape":
                    self.arrays["ask_price_1"] = self.arrays["ask_price_1"][:-1]
                elif case == "nonfinite":
                    self.arrays["ask_price_1"][0] = np.nan
                elif case == "labels":
                    self.arrays["label_k10"][0] = 3
                elif case == "split":
                    self.arrays["split"][0] = "other"
                elif case == "day":
                    self.arrays["day"][0] = "8"
                elif case == "stock":
                    self.arrays["stock"][0] = 0
                else:
                    self.arrays["stock"][-3:] = 3
                self.save()
                with self.assertRaises(ValueError):
                    self.load()

    def test_cli_fixture_saves_real_source_and_scaler_and_missing_file_fails(self):
        results = Path(self.directory.name) / "runs.jsonl"
        command = [
            sys.executable, "-m", "lob.train", "--source", "fi2010",
            "--data-path", str(self.path), "--model", "linear",
            "--T", "2", "--k", "20", "--epochs", "1", "--device", "cpu",
            "--checkpoint-dir", str(Path(self.directory.name) / "checkpoints"),
            "--results-file", str(results),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=120)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        records = [json.loads(line) for line in results.read_text().splitlines()]
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["source"], "fi2010")
        self.assertEqual(record["config"]["data_path"], str(self.path))
        checkpoint = torch.load(record["checkpoint_path"], map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["data_metadata"], record["data_metadata"])
        self.assertEqual(record["data_metadata"]["label_column"], "label_k20")
        self.assertIn("stocks", checkpoint["data_metadata"]["normalization"])
        failed = subprocess.run(
            command + ["--data-path", str(self.path.with_name("missing.npz"))],
            capture_output=True, text=True, timeout=120,
        )
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual(len(results.read_text().splitlines()), 1)
