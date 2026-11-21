import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lob.metrics import compute_metrics
from lob.models import build_model
from lob.stub_data import make_loaders
from lob.train import TrainConfig, evaluate, seed_everything, train, train_epoch


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def config(self, directory, **kwargs):
        return TrainConfig(
            T=2, batch_size=6, epochs=2,
            checkpoint_dir=str(Path(directory) / "checkpoints"),
            results_file=str(Path(directory) / "runs.jsonl"),
            **kwargs,
        )

    def test_linear_forward_backward_and_model_names(self):
        model = build_model("linear")
        for T in (1, 17, 100):
            logits = model(torch.randn(3, T, 40))
            self.assertEqual(logits.shape, (3, 3))
            nn.CrossEntropyLoss()(logits, torch.tensor([0, 1, 2])).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        with self.assertRaises(ValueError):
            build_model("deeplob")

    def test_evaluation_aggregates_full_split_and_weighted_loss(self):
        logits = torch.tensor([[8., 0., 0.], [0., 8., 0.], [0., 0., 8.], [0., 8., 0.]])
        labels = torch.tensor([0, 1, 0, 2])
        loader = DataLoader(TensorDataset(logits, labels), batch_size=3)
        result = evaluate(nn.Identity(), loader, torch.device("cpu"))
        expected = compute_metrics(labels.numpy(), logits.argmax(1).numpy())
        for key in expected:
            self.assertEqual(result[key], expected[key])
        self.assertAlmostEqual(result["loss"], nn.functional.cross_entropy(logits, labels).item(), places=5)

    def test_learnable_fixture_loss_decreases(self):
        seed_everything(42)
        y = torch.arange(60) % 3
        x = torch.zeros(60, 2, 40)
        x[torch.arange(60), -1, y] = 5
        loader = DataLoader(TensorDataset(x, y), batch_size=60)
        model = build_model("linear")
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
        before = evaluate(model, loader, torch.device("cpu"))["loss"]
        for _ in range(20):
            train_epoch(model, loader, optimizer, torch.device("cpu"))
        after = evaluate(model, loader, torch.device("cpu"))["loss"]
        self.assertLess(after, before / 2)

    def test_real_training_reloads_and_appends_one_row(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            config = self.config(directory)
            seed_everything(config.seed)
            loaders = make_loaders(T=2, batch_size=6, sizes=(12, 9, 9))
            model = build_model("linear")
            record = train(model, *loaders, config)
            rows = [json.loads(line) for line in Path(config.results_file).read_text().splitlines()]
            self.assertEqual(rows, [record])
            checkpoint = torch.load(record["checkpoint_path"], map_location="cpu", weights_only=True)
            restored = build_model(checkpoint["config"]["model"])
            restored.load_state_dict(checkpoint["model_state"])
            for current, saved in zip(model.parameters(), restored.parameters()):
                self.assertTrue(torch.equal(current, saved))
            self.assertEqual(record["test_metrics"], evaluate(restored, loaders[2], torch.device("cpu")))
            self.assertEqual(record["split_sizes"], {"train": 12, "validation": 9, "test": 9})
            self.assertEqual(record["source"], "stub")
            self.assertEqual(record["config"]["optimizer"], "Adam")
            self.assertEqual(record["class_mapping"], {"0": "down", "1": "stationary", "2": "up"})

    def test_best_not_last_checkpoint_and_first_tie_wins(self):
        for scores, best_epoch in (([0.8, 0.2], 1), ([0.8, 0.8], 1), ([0.0, 0.5], 2), ([0., 0.], 1)):
            with self.subTest(scores=scores), tempfile.TemporaryDirectory() as directory:
                config = self.config(directory)
                loaders = make_loaders(T=2, sizes=(3, 3, 3))
                model = build_model("linear")
                events = []

                def fake_train(model, loader, optimizer, device):
                    epoch = 1 + events.count("train")
                    with torch.no_grad():
                        for parameter in model.parameters():
                            parameter.fill_(epoch)
                    events.append("train")
                    return 1.0

                def fake_evaluate(model, loader, device):
                    if loader is loaders[1]:
                        events.append("validation")
                        score = scores[events.count("validation") - 1]
                    else:
                        self.assertIs(loader, loaders[2])
                        events.append("test")
                        self.assertTrue(all(torch.all(p == best_epoch) for p in model.parameters()))
                        score = 0.3
                    return {**compute_metrics([0, 1, 2], [0, 1, 2]), "macro_f1": score, "loss": 1.0}

                with patch("lob.train.train_epoch", side_effect=fake_train), patch(
                    "lob.train.evaluate", side_effect=fake_evaluate
                ), contextlib.redirect_stdout(io.StringIO()):
                    record = train(model, *loaders, config)
                self.assertEqual(record["best_epoch"], best_epoch)
                self.assertEqual(events, ["train", "validation", "train", "validation", "test"])

    def test_empty_loader_and_invalid_config_do_not_log(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            loaders = make_loaders(T=2, sizes=(3, 3, 3))
            empty = DataLoader(TensorDataset(torch.empty(0, 2, 40), torch.empty(0, dtype=torch.long)))
            with self.assertRaises(ValueError):
                evaluate(build_model("linear"), empty, torch.device("cpu"))
            for overrides in ({"epochs": 0}, {"T": 0}, {"k": 15}, {"lr": float("nan")}, {"seed": -1}):
                with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                    train(build_model("linear"), *loaders, replace(config, **overrides))
            with self.assertRaises(ValueError):
                train(build_model("linear"), empty, *loaders[1:], config)
            self.assertFalse(Path(config.results_file).exists())

    def test_nonfinite_loss_or_validation_score_does_not_log(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            loaders = make_loaders(T=2, sizes=(3, 3, 3))
            model = build_model("linear")
            with torch.no_grad():
                next(model.parameters()).fill_(float("nan"))
            with self.assertRaises(ValueError):
                train(model, *loaders, config)
            with patch("lob.train.evaluate", return_value={"macro_f1": float("nan"), "loss": 1.0}):
                with self.assertRaises(ValueError):
                    train(build_model("linear"), *loaders, config)
            self.assertFalse(Path(config.results_file).exists())

    def test_seeded_cpu_runs_reproduce(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            config = self.config(directory)
            records = []
            for _ in range(2):
                seed_everything(config.seed)
                loaders = make_loaders(T=2, batch_size=6, seed=config.seed, sizes=(12, 9, 9))
                records.append(train(build_model("linear"), *loaders, config))
            self.assertEqual(records[0]["validation_metrics"], records[1]["validation_metrics"])
            self.assertEqual(records[0]["test_metrics"], records[1]["test_metrics"])
            self.assertNotEqual(records[0]["run_id"], records[1]["run_id"])
            self.assertEqual(len(Path(config.results_file).read_text().splitlines()), 2)

    def test_cli_smoke_and_invalid_source(self):
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory) / "runs.jsonl"
            command = [
                sys.executable, "-m", "lob.train", "--source", "stub",
                "--model", "linear", "--T", "7", "--k", "50", "--epochs", "1",
                "--seed", "9", "--device", "cpu", "--checkpoint-dir", directory,
                "--results-file", str(results),
            ]
            completed = subprocess.run(command, capture_output=True, text=True, timeout=120)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            rows = [json.loads(line) for line in results.read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual([rows[0][key] for key in ("T", "k", "seed", "source")], [7, 50, 9, "stub"])
            self.assertTrue(Path(rows[0]["checkpoint_path"]).is_file())
            completed = subprocess.run(
                command + ["--source", "unknown"], capture_output=True, text=True, timeout=120
            )
            self.assertNotEqual(completed.returncode, 0)
            self.assertEqual(len(results.read_text().splitlines()), 1)
