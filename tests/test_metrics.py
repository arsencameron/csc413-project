import json
import unittest

import numpy as np

from lob.metrics import compute_metrics


class MetricsTests(unittest.TestCase):
    def test_hand_computed_metrics_and_orientation(self):
        result = compute_metrics([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 0, 2])
        self.assertAlmostEqual(result["accuracy"], 4 / 6)
        self.assertAlmostEqual(result["macro_f1"], (0.5 + 0.8 + 2 / 3) / 3)
        np.testing.assert_allclose(result["per_class_precision"], [0.5, 2 / 3, 1])
        np.testing.assert_allclose(result["per_class_recall"], [0.5, 1, 0.5])
        self.assertEqual(result["confusion_matrix"], [[1, 1, 0], [0, 2, 0], [1, 0, 1]])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_perfect_predictions(self):
        result = compute_metrics([0, 1, 2], [0, 1, 2])
        self.assertEqual(result["macro_f1"], 1)
        self.assertEqual(result["accuracy"], 1)

    def test_majority_predictions(self):
        result = compute_metrics([0, 1, 1, 2], [1, 1, 1, 1])
        self.assertAlmostEqual(result["macro_f1"], 2 / 9)
        self.assertEqual(result["per_class_precision"], [0, 0.5, 0])
        self.assertEqual(result["per_class_recall"], [0, 1, 0])

    def test_absent_classes_still_count_in_macro_f1(self):
        result = compute_metrics([1, 1], [1, 1])
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)
        self.assertEqual(result["confusion_matrix"], [[0, 0, 0], [0, 2, 0], [0, 0, 0]])

    def test_invalid_inputs(self):
        for truth, predictions in (
            ([], []), ([0], [0, 1]), ([[0]], [[0]]), ([0], [3]),
            ([-1], [0]), ([0.5], [0]), ([np.nan], [0]), (["up"], [0]),
            ([0], [[0.2, 0.3, 0.5]]),
        ):
            with self.subTest(truth=truth, predictions=predictions):
                with self.assertRaises(ValueError):
                    compute_metrics(truth, predictions)
