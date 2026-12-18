import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from threshold_tuner.cli import load_sample
from threshold_tuner.tuner import (
    Box, Detection, Truth, best_threshold, iou, keep_at, score_at, sweep,
)


class TestIou(unittest.TestCase):
    def test_same_box_is_one(self):
        self.assertEqual(iou(Box(0, 0, 10, 10), Box(0, 0, 10, 10)), 1.0)

    def test_no_overlap_is_zero(self):
        self.assertEqual(iou(Box(0, 0, 10, 10), Box(20, 20, 30, 30)), 0.0)

    def test_half_overlap(self):
        # overlap 50, union 150
        self.assertAlmostEqual(iou(Box(0, 0, 10, 10), Box(5, 0, 15, 10)), 1 / 3)


class TestThreshold(unittest.TestCase):
    def setUp(self):
        self.detections, self.truths = load_sample()

    def test_keep_at_filters_low_scores(self):
        kept = keep_at(self.detections, 0.9)
        self.assertEqual([d.label for d in kept], ["person", "car"])

    def test_bad_threshold_raises(self):
        with self.assertRaises(ValueError):
            keep_at(self.detections, 1.5)

    def test_high_threshold_misses_objects(self):
        row = score_at(self.detections, self.truths, 0.9)
        self.assertEqual(row["true_pos"], 2)
        self.assertEqual(row["false_neg"], 3)
        self.assertEqual(row["precision"], 1.0)

    def test_low_threshold_keeps_junk(self):
        row = score_at(self.detections, self.truths, 0.2)
        self.assertEqual(row["kept"], 10)
        self.assertEqual(row["true_pos"], 5)
        self.assertEqual(row["false_pos"], 5)
        self.assertEqual(row["recall"], 1.0)

    def test_duplicate_box_counts_as_wrong(self):
        # at 0.5 the second person box on the same person is a false positive
        row = score_at(self.detections, self.truths, 0.5)
        self.assertEqual(row["true_pos"], 5)
        self.assertEqual(row["false_pos"], 1)

    def test_wrong_label_never_matches(self):
        det = [Detection("cat", 0.99, Box(0, 0, 10, 10))]
        truth = [Truth("dog", Box(0, 0, 10, 10))]
        self.assertEqual(score_at(det, truth, 0.5)["true_pos"], 0)

    def test_nothing_kept_gives_zero_precision(self):
        row = score_at(self.detections, self.truths, 0.99)
        self.assertEqual(row["kept"], 0)
        self.assertEqual(row["precision"], 0.0)
        self.assertEqual(row["f1"], 0.0)

    def test_sweep_covers_zero_to_one(self):
        rows = sweep(self.detections, self.truths)
        self.assertEqual(rows[0]["threshold"], 0.0)
        self.assertEqual(rows[-1]["threshold"], 1.0)
        self.assertEqual(len(rows), 21)

    def test_best_threshold_on_sample(self):
        best = best_threshold(self.detections, self.truths)
        self.assertEqual(best["threshold"], 0.55)
        self.assertEqual(best["false_pos"], 0)
        self.assertEqual(best["recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
