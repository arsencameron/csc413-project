import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lob.run_logging import append_run, git_metadata


class RunLoggingTests(unittest.TestCase):
    def test_appends_preserving_nested_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results" / "runs.jsonl"
            first = {"run_id": "one", "config": {"seed": 7}, "scores": {"macro_f1": 0.2}}
            second = {"run_id": "two", "confusion_matrix": [[1, 0, 0], [0, 2, 0], [0, 0, 3]]}
            append_run(path, first)
            original = path.read_bytes()
            append_run(path, second)
            self.assertTrue(path.read_bytes().startswith(original))
            self.assertEqual([json.loads(line) for line in path.read_text().splitlines()], [first, second])

    def test_serialization_failure_does_not_touch_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runs.jsonl"
            for record in ({"bad": object()}, {"bad": float("nan")}):
                with self.assertRaises((TypeError, ValueError)):
                    append_run(path, record)
                self.assertFalse(path.exists())
            append_run(path, {"valid": True})
            original = path.read_bytes()
            with self.assertRaises(ValueError):
                append_run(path, {"bad": float("inf")})
            self.assertEqual(path.read_bytes(), original)

    def test_git_is_optional(self):
        with patch("lob.run_logging.subprocess.run", side_effect=FileNotFoundError):
            self.assertEqual(git_metadata(), {"revision": None, "dirty": None})
