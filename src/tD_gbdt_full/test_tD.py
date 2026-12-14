"""Unit tests for Wave 1 · Track D (`tD_gbdt_full`).

Covers:
(a) Clean ExposureModel monotonicity, e_hat(0, M) == 1.0, clipping, D-Init = log(e_hat), save/load.
(b) Strict day < d causality of train Group C stats (with UNSORTED feed_ts): mutating day >= d
    targets leaves ALL features on days <= d bitwise identical, while days > d reflect updates.
(c) Strict `user_id == 0` guard: anonymous users NEVER aggregate user stats and ALL 6 user
    causal features are strictly 0.0 across train, val, and test.
(d) `H == 0`, `emb_idx == -1`, `M == 1`, zero-norm embeddings, and `f5 == -1e-3` edge safety
    with 0 NaN/Inf across all 89 float32 features.
(e) Fast tie-broken NDCG equivalence with `src/eval_ndcg.py` + end-to-end mini smoke test of
    feature extraction, CatBoost/LightGBM/XGBoost training, D36 OOF blend, `--reuse-features`,
    and `eval_ndcg.py` with `late_labels_used=False`.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

import numpy as np

try:
    from src.eval_ndcg import ValMeta, assert_early_only, compute_feed_ndcg
    from src.tD_gbdt_full.exposure import DEFAULT_M_BIN_EDGES, ExposureModel
    from src.tD_gbdt_full.features import (
        FEATURE_NAMES,
        GROUP_A_NAMES,
        GROUP_B_NAMES,
        GROUP_C_NAMES,
        N_FEATURES,
        NO_MATCH_AGE,
        _close_memmap,
        build_all_features,
        msk_day_from_ts,
    )
    from src.tD_gbdt_full.train_gbdt import (
        _fast_feed_ndcg_nb,
        build_arg_parser,
        run_pipeline,
    )
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.eval_ndcg import ValMeta, assert_early_only, compute_feed_ndcg
    from src.tD_gbdt_full.exposure import DEFAULT_M_BIN_EDGES, ExposureModel
    from src.tD_gbdt_full.features import (
        FEATURE_NAMES,
        GROUP_A_NAMES,
        GROUP_B_NAMES,
        GROUP_C_NAMES,
        N_FEATURES,
        NO_MATCH_AGE,
        _close_memmap,
        build_all_features,
        msk_day_from_ts,
    )
    from src.tD_gbdt_full.train_gbdt import (
        _fast_feed_ndcg_nb,
        build_arg_parser,
        run_pipeline,
    )


def _write_synthetic_split(
    split_dir: Path,
    rng: np.random.Generator,
    n_feeds: int,
    day_offsets: np.ndarray,
    base_ts_utc: int,
    item_pool: np.ndarray,
    user_pool: np.ndarray,
    cat_pool: np.ndarray,
    n_emb: int = 80,
    is_train: bool = False,
    is_val: bool = False,
    early_mask: np.ndarray | None = None,
    include_edge_cases: bool = True,
) -> Dict[str, np.ndarray]:
    """Creates a synthetic memmap split conforming 1-to-1 to Wave 0 data_prep.py schema."""
    split_dir.mkdir(parents=True, exist_ok=True)
    dim = 128

    # L2-normalized fp16 item embeddings, with a few intentionally invalid zero vectors
    raw_emb = rng.standard_normal((n_emb, dim)).astype(np.float32)
    norms = np.linalg.norm(raw_emb, axis=1, keepdims=True)
    raw_emb = raw_emb / np.maximum(norms, 1e-8)
    item_emb_valid = np.ones(n_emb, dtype=np.bool_)
    if n_emb > 5:
        raw_emb[0] = 0.0
        item_emb_valid[0] = False
    item_emb_fp16 = raw_emb.astype(np.float16)

    feed_ids = rng.integers(10_000, 9_000_000, size=n_feeds, dtype=np.int64)
    # MSK timestamps across day_offsets (intentionally UNSORTED!)
    feed_ts = (
        np.int64(base_ts_utc)
        + day_offsets.astype(np.int64) * np.int64(86400)
        + rng.integers(0, 80_000, size=n_feeds, dtype=np.int64)
    )

    user_ids = rng.choice(user_pool, size=n_feeds).astype(np.int64)
    # Inject ~20% anonymous user_id == 0 across all days
    anon_idx = np.arange(0, n_feeds, 5)
    user_ids[anon_idx] = 0

    raw_uemb = rng.standard_normal((n_feeds, dim)).astype(np.float32)
    unorms = np.linalg.norm(raw_uemb, axis=1, keepdims=True)
    raw_uemb = raw_uemb / np.maximum(unorms, 1e-8)
    if include_edge_cases and n_feeds > 4:
        raw_uemb[2] = 0.0  # zero-norm user embedding edge case
    user_emb_fp16 = raw_uemb.astype(np.float16)

    # Feed lengths & history lengths with edge cases (M=1, M>150, H=0)
    feed_lens = rng.integers(8, 22, size=n_feeds, dtype=np.int64)
    hist_lens = rng.integers(0, 18, size=n_feeds, dtype=np.int64)
    if include_edge_cases and n_feeds >= 6:
        feed_lens[0] = 1        # single-candidate feed
        hist_lens[0] = 0        # H == 0
        hist_lens[1] = 0        # H == 0 with M > 1
        hist_lens[3] = 40       # H > 32 to exercise L3/L10/L32 windows
        if is_train:
            feed_lens[4] = 160  # M > 150 flag test

    feed_indptr = np.zeros(n_feeds + 1, dtype=np.int64)
    feed_indptr[1:] = np.cumsum(feed_lens)
    hist_indptr = np.zeros(n_feeds + 1, dtype=np.int64)
    hist_indptr[1:] = np.cumsum(hist_lens)

    n_cand = int(feed_indptr[-1])
    n_hist = int(hist_indptr[-1])

    cand_item_id = rng.choice(item_pool, size=n_cand).astype(np.int64)
    cand_cat_id = rng.choice(cat_pool, size=n_cand).astype(np.int16)
    cand_f1_f5 = rng.standard_normal((n_cand, 5)).astype(np.float32)
    cand_f1_f5[:, 4] = np.abs(cand_f1_f5[:, 4])  # mostly positive freshness f5
    # Inject f2 == 0 and f5 == -1e-3 division edge cases
    cand_f1_f5[::7, 1] = 0.0
    if n_cand > 10:
        cand_f1_f5[3, 4] = np.float32(-1e-3)

    cand_emb_idx = rng.integers(-1, n_emb, size=n_cand, dtype=np.int32)
    cand_emb_idx[::5] = -1  # 20% missing candidate embeddings
    if include_edge_cases and n_feeds >= 3:
        # Force feed 2 to have ALL cand_emb_idx == -1
        cand_emb_idx[feed_indptr[2] : feed_indptr[3]] = -1

    hist_item_id = rng.choice(item_pool, size=n_hist).astype(np.int64)
    hist_cat_id = rng.choice(cat_pool, size=n_hist).astype(np.int16)
    hist_event_type = rng.integers(1, 5, size=n_hist, dtype=np.int8)
    hist_source = rng.integers(0, 10, size=n_hist, dtype=np.int8)
    hist_emb_idx = rng.integers(-1, n_emb, size=n_hist, dtype=np.int32)
    hist_emb_idx[::4] = -1  # 25% missing history embeddings
    if include_edge_cases and n_feeds >= 4:
        # Ensure feed 3 has at least one exact candidate-history match
        c0 = int(feed_indptr[3])
        h0 = int(hist_indptr[3])
        if feed_lens[3] > 0 and hist_lens[3] > 2:
            hist_item_id[h0 + 2] = cand_item_id[c0]

    # Save common arrays
    np.save(split_dir / "feed_indptr.npy", feed_indptr)
    np.save(split_dir / "hist_indptr.npy", hist_indptr)
    np.save(split_dir / "feed_id.npy", feed_ids)
    np.save(split_dir / "feed_ts.npy", feed_ts)
    np.save(split_dir / "user_id.npy", user_ids)
    np.save(split_dir / "cand_item_id.npy", cand_item_id)
    np.save(split_dir / "cand_cat_id.npy", cand_cat_id)
    np.save(split_dir / "cand_f1_f5.npy", cand_f1_f5)
    np.save(split_dir / "cand_emb_idx.npy", cand_emb_idx)
    np.save(split_dir / "hist_item_id.npy", hist_item_id)
    np.save(split_dir / "hist_cat_id.npy", hist_cat_id)
    np.save(split_dir / "hist_event_type.npy", hist_event_type)
    np.save(split_dir / "hist_source.npy", hist_source)
    np.save(split_dir / "hist_emb_idx.npy", hist_emb_idx)
    np.save(split_dir / "item_emb_fp16.npy", item_emb_fp16)
    np.save(split_dir / "item_emb_valid.npy", item_emb_valid)
    np.save(split_dir / "user_emb_fp16.npy", user_emb_fp16)

    out: Dict[str, np.ndarray] = {
        "feed_indptr": feed_indptr,
        "hist_indptr": hist_indptr,
        "feed_ts": feed_ts,
        "user_id": user_ids,
        "cand_item_id": cand_item_id,
    }

    if is_train:
        cand_pos = np.empty(n_cand, dtype=np.int16)
        cand_target = np.zeros(n_cand, dtype=np.int8)
        for f in range(n_feeds):
            s, e = int(feed_indptr[f]), int(feed_indptr[f + 1])
            m = e - s
            cand_pos[s:e] = np.arange(m, dtype=np.int16)
            # Signal correlated with f1 + f4 and decaying with pos
            logits = 0.8 * cand_f1_f5[s:e, 0] + 0.5 * cand_f1_f5[s:e, 3] - 0.15 * np.arange(m)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -10.0, 10.0)))
            y = (rng.random(m) < probs * 0.35).astype(np.int8)
            if m > 1 and y.sum() == 0:
                y[int(np.argmax(logits))] = 1
            cand_target[s:e] = y
        np.save(split_dir / "cand_pos.npy", cand_pos)
        np.save(split_dir / "cand_target.npy", cand_target)
        out["cand_pos"] = cand_pos
        out["cand_target"] = cand_target

    if is_val:
        if early_mask is None:
            early_mask = np.ones(n_feeds, dtype=np.bool_)
        cand_target = np.zeros(n_cand, dtype=np.int8)
        for f in range(n_feeds):
            if not early_mask[f]:
                continue  # Late feeds MUST strictly stay 0!
            s, e = int(feed_indptr[f]), int(feed_indptr[f + 1])
            m = e - s
            logits = 0.8 * cand_f1_f5[s:e, 0] + 0.5 * cand_f1_f5[s:e, 3]
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -10.0, 10.0)))
            y = (rng.random(m) < probs * 0.35).astype(np.int8)
            if m > 1 and y.sum() == 0:
                y[int(np.argmax(logits))] = 1
            cand_target[s:e] = y
        # STRICTLY only write cand_target_early_only.npy (never locked_full!)
        np.save(split_dir / "cand_target_early_only.npy", cand_target)
        out["cand_target_early_only"] = cand_target

    return out


def _create_synthetic_dataset(root: Path, seed: int = 1234) -> Dict[str, object]:
    """Creates full synthetic train/val/test memmap directory + val_meta.npz."""
    rng = np.random.default_rng(seed)
    item_pool = np.arange(1000, 1120, dtype=np.int64)
    user_pool = np.arange(1, 35, dtype=np.int64)
    cat_pool = np.arange(2, 16, dtype=np.int16)

    # Base UTC timestamp aligned to midnight MSK (2026-09-01 00:00:00 MSK)
    base_ts = 1788210000

    # Train: 80 feeds across 4 MSK days (0, 1, 2, 3), SHUFFLED out of chronological order!
    n_tr = 80
    tr_days = np.repeat(np.array([0, 1, 2, 3], dtype=np.int64), n_tr // 4)
    rng.shuffle(tr_days)
    tr_info = _write_synthetic_split(
        root / "train",
        rng=rng,
        n_feeds=n_tr,
        day_offsets=tr_days,
        base_ts_utc=base_ts,
        item_pool=item_pool,
        user_pool=user_pool,
        cat_pool=cat_pool,
        is_train=True,
    )

    # Val: 40 feeds (25 early, 15 late, interleaved!) strictly after train days
    n_val = 40
    early_mask = np.zeros(n_val, dtype=np.bool_)
    early_mask[:25] = True
    rng.shuffle(early_mask)
    val_days = np.where(early_mask, 5, 7).astype(np.int64)
    val_info = _write_synthetic_split(
        root / "val",
        rng=rng,
        n_feeds=n_val,
        day_offsets=val_days,
        base_ts_utc=base_ts,
        item_pool=np.concatenate([item_pool, np.arange(5000, 5030, dtype=np.int64)]),
        user_pool=np.concatenate([user_pool, np.arange(500, 515, dtype=np.int64)]),
        cat_pool=cat_pool,
        is_val=True,
        early_mask=early_mask,
    )

    # Build val_meta.npz matching data_prep.py keys
    val_fl = np.diff(val_info["feed_indptr"]).astype(np.int32)
    val_hl = np.diff(val_info["hist_indptr"]).astype(np.int32)
    is_w4 = (np.arange(n_val) % 3 == 0).astype(np.bool_)
    user_cold = (val_info["user_id"] == 0) | (val_info["user_id"] >= 500)
    is_w4_clean = (is_w4 & user_cold).astype(np.bool_)
    d36_fold = (np.arange(n_val) % 5).astype(np.int8)
    cold_share = np.where(is_w4, 0.7, 0.1).astype(np.float32)

    np.savez(
        root / "val_meta.npz",
        early_mask=early_mask,
        late_mask=~early_mask,
        is_w4=is_w4,
        is_w4_clean=is_w4_clean,
        feed_len=val_fl,
        hist_len=val_hl,
        cold_share=cold_share,
        cold_share_all=cold_share,
        user_cold=user_cold,
        d36_fold=d36_fold,
    )

    # Test: 20 feeds strictly after val
    n_te = 20
    te_days = np.full(n_te, 10, dtype=np.int64)
    te_info = _write_synthetic_split(
        root / "test",
        rng=rng,
        n_feeds=n_te,
        day_offsets=te_days,
        base_ts_utc=base_ts,
        item_pool=np.concatenate([item_pool, np.arange(9000, 9020, dtype=np.int64)]),
        user_pool=np.concatenate([user_pool, np.arange(900, 910, dtype=np.int64)]),
        cat_pool=cat_pool,
        is_train=False,
        is_val=False,
    )

    return {"train": tr_info, "val": val_info, "test": te_info, "early_mask": early_mask}


class TestTrackDGBDTFull(unittest.TestCase):
    def test_feature_schema_count_and_uniqueness(self) -> None:
        self.assertEqual(len(GROUP_A_NAMES), 45)
        self.assertEqual(len(GROUP_B_NAMES), 29)
        self.assertEqual(len(GROUP_C_NAMES), 15)
        self.assertEqual(N_FEATURES, 89)
        self.assertEqual(len(FEATURE_NAMES), N_FEATURES)
        self.assertEqual(len(set(FEATURE_NAMES)), N_FEATURES)

    def test_a_exposure_monotonicity_and_normalization(self) -> None:
        """(a) ExposureModel monotonicity, e_hat(0, M) == 1.0, clipping, D-Init, save/load."""
        rng = np.random.default_rng(951)
        n_feeds = 300
        # Populate several M buckets while leaving some buckets empty to test fallback
        lens = rng.choice([12, 35, 75, 180], size=n_feeds)
        indptr = np.zeros(n_feeds + 1, dtype=np.int64)
        indptr[1:] = np.cumsum(lens)
        n_rows = int(indptr[-1])
        pos = np.empty(n_rows, dtype=np.int16)
        tgt = np.zeros(n_rows, dtype=np.int8)
        for f in range(n_feeds):
            s, e = int(indptr[f]), int(indptr[f + 1])
            m = e - s
            p = np.arange(m, dtype=np.int16)
            pos[s:e] = p
            # Deliberately noisy non-monotonic click probability to test PAV smoothing
            ctr = 0.25 / (1.0 + 0.08 * p) + 0.03 * np.sin(p)
            ctr = np.clip(ctr, 0.001, 0.5)
            tgt[s:e] = (rng.random(m) < ctr).astype(np.int8)

        model = ExposureModel.fit(indptr, pos, tgt, m_bin_edges=DEFAULT_M_BIN_EDGES, min_e=1e-4)

        # Invariant 1: e_hat(0, M) == 1.0 for every M bin and global curve
        self.assertTrue(np.all(model.e_table[:, 0] == np.float32(1.0)))
        self.assertEqual(float(model.global_e[0]), 1.0)

        # Invariant 2: monotonically non-increasing in pos for every M bin
        for b in range(model.n_bins):
            diffs = np.diff(model.e_table[b])
            self.assertTrue(np.all(diffs <= 0.0), f"Non-monotonic e_table in M bin {b}")
        self.assertTrue(np.all(np.diff(model.global_e) <= 0.0))

        # Invariant 3: clipped strictly within [min_e, 1.0]
        self.assertTrue(np.all(model.e_table >= np.float32(1e-4)))
        self.assertTrue(np.all(model.e_table <= np.float32(1.0)))

        # Invariant 4: D-Init = log(e_hat) finite float32, == 0.0 at pos == 0, <= 0.0 everywhere
        init_score = model.compute_init_score(indptr, pos)
        self.assertEqual(init_score.dtype, np.float32)
        self.assertEqual(init_score.shape, (n_rows,))
        self.assertTrue(np.all(np.isfinite(init_score)))
        self.assertTrue(np.all(init_score <= 0.0))
        self.assertTrue(np.all(init_score[pos == 0] == np.float32(0.0)))

        # Save / load roundtrip
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p_npz = Path(td) / "exp.npz"
            model.save(p_npz)
            loaded = ExposureModel.load(p_npz)
            self.assertTrue(np.array_equal(model.e_table, loaded.e_table))
            self.assertTrue(np.array_equal(model.global_e, loaded.global_e))

    def test_b_strict_day_lt_d_causality_bitwise_identical(self) -> None:
        """(b) Mutating day >= d targets leaves ALL features on days <= d bitwise identical."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            mm_orig = root / "memmap_orig"
            mm_mut = root / "memmap_mut"
            out_orig = root / "out_orig"
            out_mut = root / "out_mut"

            _create_synthetic_dataset(mm_orig, seed=2026)
            _create_synthetic_dataset(mm_mut, seed=2026)

            tr_ts = np.load(mm_orig / "train" / "feed_ts.npy")
            tr_indptr = np.load(mm_orig / "train" / "feed_indptr.npy")
            days = msk_day_from_ts(tr_ts)
            uniq_days = np.unique(days)
            self.assertGreaterEqual(len(uniq_days), 4)

            # Pick day d = uniq_days[2]; mutate ALL targets on days >= d (d2 and d3)!
            pivot_day = int(uniq_days[2])
            tgt_mut = np.load(mm_mut / "train" / "cand_target.npy").copy()
            for f in range(len(days)):
                if days[f] >= pivot_day:
                    s, e = int(tr_indptr[f]), int(tr_indptr[f + 1])
                    tgt_mut[s:e] = (1 - tgt_mut[s:e]).astype(np.int8)
            np.save(mm_mut / "train" / "cand_target.npy", tgt_mut)

            build_all_features(mm_orig, out_orig, chunk_feeds=16, verbose=False)
            build_all_features(mm_mut, out_mut, chunk_feeds=16, verbose=False)

            X_orig = np.array(np.load(out_orig / "X_train.npy"), copy=True)
            X_mut = np.array(np.load(out_mut / "X_train.npy"), copy=True)

            # ALL rows on days <= pivot_day (including day == pivot_day!) MUST be bitwise identical!
            n_checked_le = 0
            n_changed_gt = 0
            for f in range(len(days)):
                s, e = int(tr_indptr[f]), int(tr_indptr[f + 1])
                if days[f] <= pivot_day:
                    self.assertTrue(
                        np.array_equal(X_orig[s:e], X_mut[s:e]),
                        f"CAUSALITY LEAK on feed {f} (day={days[f]} <= pivot_day={pivot_day})!",
                    )
                    n_checked_le += e - s
                else:
                    if not np.array_equal(X_orig[s:e], X_mut[s:e]):
                        n_changed_gt += 1

            self.assertGreater(n_checked_le, 0)
            self.assertGreater(n_changed_gt, 0, "Expected future day > pivot_day features to reflect mutated day d targets!")

    def test_c_anon_user_zero_guard(self) -> None:
        """(c) user_id == 0 NEVER aggregates user stats; all 6 user features strictly 0.0."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            mm_dir = root / "memmap"
            out_dir = root / "out"
            _create_synthetic_dataset(mm_dir, seed=77)
            build_all_features(mm_dir, out_dir, chunk_feeds=16, verbose=False)

            is_anon_col = FEATURE_NAMES.index("is_anon_user")
            user_cols = [
                FEATURE_NAMES.index("user_prev_feeds_train"),
                FEATURE_NAMES.index("user_prev_imp_train"),
                FEATURE_NAMES.index("user_ctr_exp_adj"),
                FEATURE_NAMES.index("user_prev_item_imp_train"),
                FEATURE_NAMES.index("user_prev_cat_ctr_train"),
                FEATURE_NAMES.index("user_has_train_hist"),
            ]
            has_hist_col = FEATURE_NAMES.index("user_has_train_hist")

            saw_positive_user_with_hist = False
            for split in ("train", "val", "test"):
                X = np.array(np.load(out_dir / f"X_{split}.npy"), copy=True)
                uids = np.load(mm_dir / split / "user_id.npy")
                indptr = np.load(mm_dir / split / "feed_indptr.npy")
                for f in range(len(uids)):
                    s, e = int(indptr[f]), int(indptr[f + 1])
                    if uids[f] == 0:
                        self.assertTrue(np.all(X[s:e, is_anon_col] == np.float32(1.0)))
                        for uc in user_cols:
                            self.assertTrue(
                                np.all(X[s:e, uc] == np.float32(0.0)),
                                f"Anon user_id==0 leaked non-zero {FEATURE_NAMES[uc]} in {split} feed {f}!",
                            )
                    else:
                        self.assertTrue(np.all(X[s:e, is_anon_col] == np.float32(0.0)))
                        if np.any(X[s:e, has_hist_col] == np.float32(1.0)):
                            saw_positive_user_with_hist = True

            self.assertTrue(saw_positive_user_with_hist, "Expected positive users with prior train history to be tracked.")

    def test_d_empty_history_missing_emb_edge_safety(self) -> None:
        """(d) H == 0, emb_idx == -1, M == 1, zero-norm emb, f5 == -1e-3 produce 0 NaN/Inf."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            mm_dir = root / "memmap"
            out_dir = root / "out"
            _create_synthetic_dataset(mm_dir, seed=99)
            build_all_features(mm_dir, out_dir, chunk_feeds=16, verbose=False)

            idx_cand_valid = FEATURE_NAMES.index("cand_emb_valid")
            idx_hist_share = FEATURE_NAMES.index("hist_valid_share")
            idx_best_age = FEATURE_NAMES.index("best_sim_age_pos")
            idx_exact_age = FEATURE_NAMES.index("hist_exact_item_min_age")
            idx_sim_all_max = FEATURE_NAMES.index("sim_all_max")
            idx_log1p_h = FEATURE_NAMES.index("log1p_H")

            for split in ("train", "val", "test"):
                X = np.array(np.load(out_dir / f"X_{split}.npy"), copy=True)
                self.assertEqual(X.dtype, np.float32)
                self.assertEqual(X.shape[1], N_FEATURES)
                self.assertTrue(np.all(np.isfinite(X)), f"NaN/Inf detected in X_{split}!")

                indptr = np.load(mm_dir / split / "feed_indptr.npy")
                hindptr = np.load(mm_dir / split / "hist_indptr.npy")
                ceidx = np.load(mm_dir / split / "cand_emb_idx.npy")

                # Feed 0 and 1 have H == 0
                for f in (0, 1):
                    self.assertEqual(int(hindptr[f + 1] - hindptr[f]), 0)
                    s, e = int(indptr[f]), int(indptr[f + 1])
                    self.assertTrue(np.all(X[s:e, idx_log1p_h] == np.float32(0.0)))
                    self.assertTrue(np.all(X[s:e, idx_hist_share] == np.float32(0.0)))
                    self.assertTrue(np.all(X[s:e, idx_sim_all_max] == np.float32(0.0)))
                    self.assertTrue(np.all(X[s:e, idx_best_age] == np.float32(NO_MATCH_AGE)))
                    self.assertTrue(np.all(X[s:e, idx_exact_age] == np.float32(NO_MATCH_AGE)))

                # Feed 2 has ALL cand_emb_idx == -1
                s2, e2 = int(indptr[2]), int(indptr[3])
                self.assertTrue(np.all(ceidx[s2:e2] == -1))
                self.assertTrue(np.all(X[s2:e2, idx_cand_valid] == np.float32(0.0)))
                self.assertTrue(np.all(X[s2:e2, idx_sim_all_max] == np.float32(0.0)))
                self.assertTrue(np.all(X[s2:e2, idx_best_age] == np.float32(NO_MATCH_AGE)))

    def test_fast_ndcg_matches_official_eval_ndcg(self) -> None:
        """Fast Numba tie-broken NDCG matches src/eval_ndcg.py bit-for-bit including ties."""
        indptr = np.array([0, 4, 9, 12], dtype=np.int64)
        items = np.array([30, 10, 20, 40, 9, 3, 7, 1, 5, 100, 200, 300], dtype=np.int64)
        targets = np.array([0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0], dtype=np.int8)
        # Deliberate exact float32 ties in feed 0 and mixed scores in feed 1
        scores = np.array([1.0, 1.0, 1.0, 2.0, 0.5, 0.5, -0.2, 0.9, 0.5, 0.1, 0.2, 0.3], dtype=np.float32)

        ref = compute_feed_ndcg(scores, targets, items, indptr)
        discounts = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))
        fast = _fast_feed_ndcg_nb(scores, targets, items, indptr, np.arange(3, dtype=np.int64), discounts)
        np.testing.assert_allclose(fast, ref, rtol=0.0, atol=1e-12)

    def test_e_end_to_end_mini_gbdt_pipeline(self) -> None:
        """(e) End-to-end mini smoke test of features + installed GBDTs + blend + eval_ndcg.py."""
        available: List[str] = []
        for mod_name, pkg in (("lightgbm", "lightgbm"), ("xgboost", "xgboost"), ("catboost", "catboost")):
            if importlib.util.find_spec(pkg) is not None:
                available.append(mod_name)

        if not available:
            self.skipTest("None of lightgbm/xgboost/catboost are installed in this environment.")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            mm_dir = root / "memmap"
            out_dir = root / "out_tD"
            log_path = root / "tD_log.md"
            ds = _create_synthetic_dataset(mm_dir, seed=951)

            n_val_rows = int(ds["val"]["feed_indptr"][-1])
            n_test_rows = int(ds["test"]["feed_indptr"][-1])

            parser = build_arg_parser()
            args = parser.parse_args(
                [
                    "--memmap-dir", str(mm_dir),
                    "--out-dir", str(out_dir),
                    "--log-path", str(log_path),
                    "--models", ",".join(available),
                    "--seed", "951",
                    "--feature-chunk-feeds", "16",
                    "--cb-iterations", "20",
                    "--cb-depth", "4",
                    "--cb-task-type", "CPU",
                    "--cb-early-stopping", "10",
                    "--cb-metric-period", "5",
                    "--lgb-num-boost-round", "20",
                    "--lgb-num-leaves", "15",
                    "--lgb-min-data-in-leaf", "5",
                    "--lgb-early-stopping", "10",
                    "--lgb-chunk-rows", "500",
                    "--xgb-num-boost-round", "20",
                    "--xgb-max-depth", "4",
                    "--xgb-device", "cpu",
                    "--xgb-chunk-rows", "500",
                    "--xgb-early-stopping", "10",
                ]
            )
            report = run_pipeline(args)

            # Verify strict early-val lock invariant
            self.assertFalse(report["late_labels_used"])
            self.assertEqual(report["n_features"], N_FEATURES)
            self.assertTrue((out_dir / "feature_names.json").exists())
            self.assertTrue((out_dir / "eval_report.json").exists())
            self.assertTrue(log_path.exists())

            blend_rep = report["blend"]
            self.assertFalse(blend_rep["blend_oof_d36_report"]["late_labels_used"])
            self.assertFalse(blend_rep["blend_final_report"]["late_labels_used"])

            # Verify saved predictions for every trained model + blend
            short_map = {"catboost": "cb", "lightgbm": "lgb", "xgboost": "xgb"}
            for m in available:
                s = short_map[m]
                vp = np.load(out_dir / f"val_pred_{s}_s951.npy")
                tp = np.load(out_dir / f"test_pred_{s}_s951.npy")
                self.assertEqual(vp.dtype, np.float32)
                self.assertEqual(tp.dtype, np.float32)
                self.assertEqual(vp.shape, (n_val_rows,))
                self.assertEqual(tp.shape, (n_test_rows,))
                self.assertTrue(np.all(np.isfinite(vp)))
                self.assertTrue(np.all(np.isfinite(tp)))

            vp_b = np.load(out_dir / "val_pred_blend_s951.npy")
            tp_b = np.load(out_dir / "test_pred_blend_s951.npy")
            self.assertEqual(vp_b.shape, (n_val_rows,))
            self.assertEqual(tp_b.shape, (n_test_rows,))
            self.assertTrue(np.all(np.isfinite(vp_b)))
            self.assertTrue(np.all(np.isfinite(tp_b)))

            # Verify --reuse-features path works cleanly
            args_reuse = parser.parse_args(
                [
                    "--memmap-dir", str(mm_dir),
                    "--out-dir", str(out_dir),
                    "--log-path", str(log_path),
                    "--models", available[0],
                    "--reuse-features",
                    "--seed", "951",
                    "--cb-iterations", "10",
                    "--cb-depth", "4",
                    "--cb-task-type", "CPU",
                    "--cb-early-stopping", "5",
                    "--cb-metric-period", "5",
                    "--lgb-num-boost-round", "10",
                    "--lgb-num-leaves", "15",
                    "--lgb-min-data-in-leaf", "5",
                    "--lgb-early-stopping", "5",
                    "--xgb-num-boost-round", "10",
                    "--xgb-max-depth", "4",
                    "--xgb-device", "cpu",
                    "--xgb-early-stopping", "5",
                ]
            )
            report_reuse = run_pipeline(args_reuse)
            self.assertTrue(report_reuse["features"].get("reused", False))
            self.assertFalse(report_reuse["late_labels_used"])


if __name__ == "__main__":
    unittest.main()
