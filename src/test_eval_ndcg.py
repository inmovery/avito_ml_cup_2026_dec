"""Юнит-тесты для eval_ndcg.py."""

import unittest
import numpy as np

try:
    from src.eval_ndcg import (
        ValMeta,
        assert_early_only,
        compute_feed_ndcg,
        evaluate_predictions,
        per_feed_zscore,
    )
except ImportError:
    from eval_ndcg import (
        ValMeta,
        assert_early_only,
        compute_feed_ndcg,
        evaluate_predictions,
        per_feed_zscore,
    )


class TestEvalNDCG(unittest.TestCase):
    def _make_meta(self, late_nonzero: bool = False) -> ValMeta:
        feed_indptr = np.array([0, 3, 6, 9, 12, 15, 18], dtype=np.int64)
        item_id = np.array(
            [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180],
            dtype=np.int64,
        )
        target = np.array(
            [1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1 if late_nonzero else 0, 0, 0],
            dtype=np.int8,
        )
        early_mask = np.array([True, True, True, True, True, False], dtype=bool)
        is_w4 = np.array([False, False, False, True, True, False], dtype=bool)
        is_w4_clean = np.array([False, False, False, True, False, False], dtype=bool)
        d36_fold = np.array([0, 1, 2, 3, 4, 0], dtype=np.int8)
        return ValMeta(
            feed_indptr=feed_indptr,
            item_id=item_id,
            target=target,
            early_mask=early_mask,
            is_w4=is_w4,
            is_w4_clean=is_w4_clean,
            d36_fold=d36_fold,
        )

    def test_late_lock_enforced(self):
        meta_bad = self._make_meta(late_nonzero=True)
        with self.assertRaises(RuntimeError):
            assert_early_only(meta_bad)

        meta_ok = self._make_meta(late_nonzero=False)
        assert_early_only(meta_ok)

    def test_deterministic_tie_break_float32(self):
        indptr = np.array([0, 3], dtype=np.int64)
        scores = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        items = np.array([30, 10, 20], dtype=np.int64)
        targets = np.array([0, 1, 0], dtype=np.int8)
        ndcg = compute_feed_ndcg(scores, targets, items, indptr)
        self.assertAlmostEqual(ndcg[0], 1.0, places=6)

        targets2 = np.array([0, 0, 1], dtype=np.int8)
        ndcg2 = compute_feed_ndcg(scores, targets2, items, indptr)
        self.assertAlmostEqual(ndcg2[0], 1.0 / np.log2(3.0), places=6)

    def test_paired_evaluation_and_zscore(self):
        meta = self._make_meta(late_nonzero=False)
        base = np.zeros(18, dtype=np.float32)
        cand = np.array(
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float32,
        )
        rep = evaluate_predictions(cand, meta, baseline_scores=base)
        self.assertEqual(rep["objective"], "maximize_ndcg_unbounded")
        self.assertFalse(rep["late_labels_used"])
        self.assertEqual(rep["n_early_feeds"], 5)
        self.assertIn("n_ties_float32", rep)
        self.assertGreater(rep["n_ties_float32"], 0)  # cand has repeated 0.0 scores
        self.assertAlmostEqual(rep["slices"]["W1"]["mean"], 1.0, places=6)
        self.assertGreater(rep["slices"]["W1"]["delta"], 0.0)

        unique_scores = np.arange(18, dtype=np.float32)
        rep_unique = evaluate_predictions(unique_scores, meta)
        self.assertEqual(rep_unique["n_ties_float32"], 0)
        self.assertEqual(rep_unique["feeds_with_ties_float32"], 0)

        z = per_feed_zscore(cand, meta.feed_indptr)
        self.assertEqual(z.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(z)))


if __name__ == "__main__":
    unittest.main()
