"""Fast strictly-causal 89-feature float32 extractor for Wave 1 Track D (tD_gbdt_full).

Streams full train (246.7M rows), val (1.39M rows), and test (2.90M rows) directly into
contiguous float32 memmaps (`data/tD/X_{train,val,test}.npy`, Variant A).

Feature groups (89 float32 features total, zero NaN/Inf):
- Group A (45 features): Context, raw f1..f5, per-feed z-score & percentile rank,
  gaps from feed max/median, in-feed category stats (cat_id, count, share, f1/f4/f5
  gaps from cat max/median), explicit f4/f5 interactions, binary flags & feed meta.
- Group B (29 features): Content similarity from L2-normalized user_emb_fp16 &
  item_emb_fp16 (strict -1/invalid masking; zero-copy uint16->LUT decode inside
  multi-core Numba + L2-cache-resident BLAS SGEMM C @ H.T), windowed L=3/10/32,
  event_type split (et==1 vs et>=2), recency & centroid cosines, history category
  and exact item match features.
- Group C (15 features): Strictly causal train day < d (MSK = (feed_ts + 10800) // 86400)
  exposure-adjusted item, category, and user stats. `feed_ts` is unsorted in raw memmaps,
  so train feeds are sorted by MSK day: query cumulative stats from days < d FIRST,
  THEN update exposure counts and stats with day d. For `user_id == 0` (~4% anonymous),
  user stats are NEVER aggregated and all 6 user features are strictly 0.0.
  `val` and `test` query final full-train cumulative stats (strictly < val/test).
"""

from __future__ import annotations

import json
import math
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("BLIS_NUM_THREADS", "1")

import numpy as np

try:
    from threadpoolctl import threadpool_limits as _threadpool_limits
except ImportError:  # pragma: no cover
    _threadpool_limits = None

try:
    from numba import njit, prange

    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def _wrap(fn):
            return fn

        return _wrap

    prange = range

try:
    from src.tD_gbdt_full.exposure import (
        DEFAULT_M_BIN_EDGES,
        DEFAULT_MAX_POS,
        DEFAULT_MIN_E,
        DEFAULT_PRIOR_STRENGTH,
        ExposureModel,
        accumulate_exposure_counts_for_feeds,
    )
except ImportError:
    from exposure import (
        DEFAULT_M_BIN_EDGES,
        DEFAULT_MAX_POS,
        DEFAULT_MIN_E,
        DEFAULT_PRIOR_STRENGTH,
        ExposureModel,
        accumulate_exposure_counts_for_feeds,
    )


# Exact ordered 89 feature names
GROUP_A_NAMES: Tuple[str, ...] = (
    # Raw f1..f5 (5)
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    # Per-feed z-score (5)
    "f1_feed_z",
    "f2_feed_z",
    "f3_feed_z",
    "f4_feed_z",
    "f5_feed_z",
    # Per-feed percentile rank (5)
    "f1_feed_pct",
    "f2_feed_pct",
    "f3_feed_pct",
    "f4_feed_pct",
    "f5_feed_pct",
    # Gap from feed max (5)
    "f1_minus_feed_max",
    "f2_minus_feed_max",
    "f3_minus_feed_max",
    "f4_minus_feed_max",
    "f5_minus_feed_max",
    # Gap from feed median (5)
    "f1_minus_feed_med",
    "f2_minus_feed_med",
    "f3_minus_feed_med",
    "f4_minus_feed_med",
    "f5_minus_feed_med",
    # In-feed category stats (8)
    "cat_id",
    "cat_cnt_in_feed",
    "cat_share_in_feed",
    "f1_minus_cat_max",
    "f1_minus_cat_med",
    "f4_minus_cat_max",
    "f4_minus_cat_med",
    "f5_minus_cat_max",
    # Explicit f4/f5 interactions (7)
    "f4_mul_f5",
    "f1_mul_f4",
    "f1_mul_f5",
    "f3_mul_f4",
    "f4_div_f5",
    "f1_minus_f5",
    "f2_mul_f4",
    # Flags & feed meta (5)
    "f2_is_zero",
    "is_anon_user",
    "log1p_M",
    "log1p_H",
    "M_gt_150_flag",
)

GROUP_B_NAMES: Tuple[str, ...] = (
    # User emb & validity (5)
    "cand_emb_valid",
    "cos_cand_user",
    "cos_cand_user_feed_z",
    "cos_cand_user_feed_pct",
    "hist_valid_share",
    # Full history cosine (4)
    "sim_all_max",
    "sim_all_top3_mean",
    "sim_all_mean",
    "sim_all_std",
    # Windowed history cosines (6)
    "sim_L3_max",
    "sim_L3_mean",
    "sim_L10_max",
    "sim_L10_mean",
    "sim_L32_max",
    "sim_L32_mean",
    # Split by event_type (4)
    "sim_et1_max",
    "sim_et1_mean",
    "sim_et2p_max",
    "sim_et2p_mean",
    # Recency & centroid (4)
    "best_sim_age_pos",
    "log1p_best_sim_age",
    "cos_hist_centroid",
    "cos_hist_strong_centroid",
    # History categorical & exact match (6)
    "hist_cat_match_cnt",
    "hist_cat_match_share",
    "hist_cat_match_L10",
    "hist_cat_match_strong",
    "hist_exact_item_match",
    "hist_exact_item_min_age",
)

GROUP_C_NAMES: Tuple[str, ...] = (
    # Exposure-adjusted item stats (6)
    "item_imp_prev",
    "item_eff_imp_prev",
    "item_ctr_raw",
    "item_ctr_exp_adj",
    "item_is_cold",
    "item_days_seen_prev",
    # Exposure-adjusted category stats (3)
    "cat_imp_prev",
    "cat_ctr_exp_adj",
    "item_ctr_minus_cat_ctr",
    # Strictly user_id > 0 causal stats (6)
    "user_prev_feeds_train",
    "user_prev_imp_train",
    "user_ctr_exp_adj",
    "user_prev_item_imp_train",
    "user_prev_cat_ctr_train",
    "user_has_train_hist",
)

FEATURE_NAMES: Tuple[str, ...] = GROUP_A_NAMES + GROUP_B_NAMES + GROUP_C_NAMES
N_GROUP_A: int = len(GROUP_A_NAMES)  # 45
N_GROUP_B: int = len(GROUP_B_NAMES)  # 29
N_GROUP_C: int = len(GROUP_C_NAMES)  # 15
N_FEATURES: int = len(FEATURE_NAMES)  # 89
GROUP_B_OFFSET: int = N_GROUP_A       # 45
GROUP_C_OFFSET: int = N_GROUP_A + N_GROUP_B  # 74

# Bayesian smoothing constants for strictly causal Group C CTRs
DEFAULT_PRIOR_RAW: float = 0.02
DEFAULT_PRIOR_EXP: float = 0.05
ALPHA_ITEM_RAW: float = 20.0
ALPHA_ITEM_EXP: float = 10.0
ALPHA_CAT_EXP: float = 50.0
ALPHA_USER_EXP: float = 10.0
ALPHA_UCAT_EXP: float = 5.0

NO_MATCH_AGE: float = 256.0
EMB_DIM: int = 128


def build_fp16_lut() -> np.ndarray:
    """Builds 65536-entry float32 lookup table for exact IEEE-754 float16 -> float32 decode."""
    lut = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)
    lut[~np.isfinite(lut)] = np.float32(0.0)
    return np.ascontiguousarray(lut, dtype=np.float32)


_FP16_LUT: Optional[np.ndarray] = None


def get_fp16_lut() -> np.ndarray:
    global _FP16_LUT
    if _FP16_LUT is None:
        _FP16_LUT = build_fp16_lut()
    return _FP16_LUT


@contextmanager
def _single_thread_blas():
    if _threadpool_limits is not None:
        with _threadpool_limits(limits=1, user_api="blas"):
            yield
    else:
        yield


def _as_ndarray_view(arr: np.ndarray) -> np.ndarray:
    """Zero-copy view of a memmap or ndarray as a plain np.ndarray for clean Numba typing."""
    return arr.view(np.ndarray) if isinstance(arr, np.memmap) else arr


def _close_memmap(arr: Optional[np.ndarray]) -> None:
    """Flushes and closes an underlying memmap handle if present (safe on Windows & Linux)."""
    if arr is None:
        return
    if isinstance(arr, np.memmap):
        try:
            arr.flush()
        except Exception:
            pass
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass


def msk_day_from_ts(feed_ts: np.ndarray) -> np.ndarray:
    """Computes integer MSK day = (feed_ts + 3 * 3600) // 86400."""
    return (np.asarray(feed_ts, dtype=np.int64) + np.int64(3 * 3600)) // np.int64(86400)


# ---------------------------------------------------------------------------
# Numba kernels: indexing, deduplication, Group A + Group B, Group C
# ---------------------------------------------------------------------------


@njit(cache=True)
def _bsearch_int64(arr: np.ndarray, lo: int, hi: int, target: int) -> int:
    """Binary search for `target` in sorted int64 slice `arr[lo:hi]`. Returns index or -1."""
    left = lo
    right = hi
    while left < right:
        mid = (left + right) >> 1
        val = arr[mid]
        if val < target:
            left = mid + 1
        elif val > target:
            right = mid
        else:
            return mid
    return -1


@njit(cache=True)
def _dedup_sorted_int64_inplace_nb(arr: np.ndarray) -> int:
    """Compacts sorted int64 array in-place to unique values and returns unique count."""
    n = arr.shape[0]
    if n == 0:
        return 0
    w = 1
    prev = arr[0]
    for i in range(1, n):
        v = arr[i]
        if v != prev:
            arr[w] = v
            prev = v
            w += 1
    return w


@njit(parallel=True, cache=True)
def _map_int64_to_dense_nb(ids: np.ndarray, uniq_sorted: np.ndarray, out_dense: np.ndarray) -> None:
    """Maps int64 IDs to dense indices in `uniq_sorted` (-1 if absent) in parallel."""
    n = ids.shape[0]
    u_len = uniq_sorted.shape[0]
    for i in prange(n):
        out_dense[i] = np.int32(_bsearch_int64(uniq_sorted, 0, u_len, int(ids[i])))


@njit(parallel=True, cache=True)
def _map_cat_to_dense_nb(cats: np.ndarray, uniq_sorted: np.ndarray, out_dense: np.ndarray) -> None:
    """Maps int16 category IDs to dense indices in `uniq_sorted` (-1 if absent) in parallel."""
    n = cats.shape[0]
    u_len = uniq_sorted.shape[0]
    for i in prange(n):
        out_dense[i] = np.int16(_bsearch_int64(uniq_sorted, 0, u_len, int(cats[i])))


@njit(cache=True)
def _fill_pair_keys_nb(
    n_feeds: int,
    feed_indptr: np.ndarray,
    user_dense: np.ndarray,
    second_dense: np.ndarray,
    stride: int,
    out_keys: np.ndarray,
) -> int:
    """Packs `(u_dense * stride + second_dense)` for all feeds with `u_dense >= 0`."""
    ptr = 0
    for f in range(n_feeds):
        u = int(user_dense[f])
        if u < 0:
            continue
        base = np.int64(u) * np.int64(stride)
        s = int(feed_indptr[f])
        e = int(feed_indptr[f + 1])
        for r in range(s, e):
            sec = int(second_dense[r])
            if sec >= 0:
                out_keys[ptr] = base + np.int64(sec)
                ptr += 1
    return ptr


@njit(cache=True)
def _feed_rank_z_max_med_nb(
    vals: np.ndarray,
    out_z: np.ndarray,
    out_pct: np.ndarray,
) -> Tuple[float, float]:
    """Computes per-feed z-score, tie-averaged percentile rank [0,1], max, and median."""
    m = vals.shape[0]
    if m == 0:
        return 0.0, 0.0
    if m == 1:
        out_z[0] = np.float32(0.0)
        out_pct[0] = np.float32(0.5)
        v0 = float(vals[0])
        return v0, v0

    # Mean and std in float64 for numerical stability
    s1 = 0.0
    for i in range(m):
        s1 += float(vals[i])
    mu = s1 / float(m)
    s2 = 0.0
    for i in range(m):
        d = float(vals[i]) - mu
        s2 += d * d
    sd = math.sqrt(s2 / float(m))
    if sd > 1e-6:
        inv_sd = 1.0 / sd
        for i in range(m):
            out_z[i] = np.float32((float(vals[i]) - mu) * inv_sd)
    else:
        for i in range(m):
            out_z[i] = np.float32(0.0)

    order = np.argsort(vals)
    denom = float(m - 1)
    i = 0
    while i < m:
        j = i + 1
        vi = vals[order[i]]
        while j < m and vals[order[j]] == vi:
            j += 1
        avg_pct = np.float32(0.5 * float(i + j - 1) / denom)
        for k in range(i, j):
            out_pct[order[k]] = avg_pct
        i = j

    f_max = float(vals[order[m - 1]])
    f_med = 0.5 * (float(vals[order[(m - 1) // 2]]) + float(vals[order[m // 2]]))
    return f_max, f_med


@njit(parallel=True, cache=True)
def _compute_group_ab_chunk_nb(
    f_start: int,
    f_end: int,
    feed_indptr: np.ndarray,
    hist_indptr: np.ndarray,
    user_id: np.ndarray,
    cand_item_id: np.ndarray,
    cand_cat_id: np.ndarray,
    cand_f1_f5: np.ndarray,
    cand_emb_idx: np.ndarray,
    hist_item_id: np.ndarray,
    hist_cat_id: np.ndarray,
    hist_event_type: np.ndarray,
    hist_emb_idx: np.ndarray,
    item_emb_u16: np.ndarray,
    item_emb_valid: np.ndarray,
    has_item_emb_valid: bool,
    user_emb_u16: np.ndarray,
    fp16_lut: np.ndarray,
    out_chunk: np.ndarray,
) -> None:
    """Computes all 45 Group A + 29 Group B features for feeds [f_start, f_end) in parallel.

    Each parallel iteration owns a disjoint feed row slice `[c_start - r0 : c_end - r0]`.
    Uses zero-copy uint16->float32 LUT decoding and L2-cache-resident BLAS SGEMM (`np.dot`).
    """
    r0 = int(feed_indptr[f_start])
    n_chunk_feeds = f_end - f_start
    n_item_emb = item_emb_u16.shape[0]
    dim = item_emb_u16.shape[1]  # 128

    for fi in prange(n_chunk_feeds):
        f = f_start + fi
        c_start = int(feed_indptr[f])
        c_end = int(feed_indptr[f + 1])
        m = c_end - c_start
        if m <= 0:
            continue

        h_start = int(hist_indptr[f])
        h_end = int(hist_indptr[f + 1])
        h = h_end - h_start

        loc0 = c_start - r0
        uid = int(user_id[f])
        is_anon = np.float32(1.0 if uid == 0 else 0.0)
        log1p_m = np.float32(math.log1p(float(m)))
        log1p_h = np.float32(math.log1p(float(h)))
        m_gt_150 = np.float32(1.0 if m > 150 else 0.0)

        # ------------------------------------------------------------------
        # GROUP A (cols 0..44)
        # ------------------------------------------------------------------
        f_vals = np.empty((5, m), dtype=np.float32)
        for i in range(m):
            r = c_start + i
            for k in range(5):
                v = float(cand_f1_f5[r, k])
                if not math.isfinite(v):
                    v = 0.0
                vf = np.float32(v)
                f_vals[k, i] = vf
                out_chunk[loc0 + i, k] = vf

        z_buf = np.empty(m, dtype=np.float32)
        pct_buf = np.empty(m, dtype=np.float32)
        for k in range(5):
            f_max, f_med = _feed_rank_z_max_med_nb(f_vals[k], z_buf, pct_buf)
            for i in range(m):
                v = float(f_vals[k, i])
                out_chunk[loc0 + i, 5 + k] = z_buf[i]
                out_chunk[loc0 + i, 10 + k] = pct_buf[i]
                out_chunk[loc0 + i, 15 + k] = np.float32(v - f_max)
                out_chunk[loc0 + i, 20 + k] = np.float32(v - f_med)

        # In-feed category stats (cols 25..32) via argsort on cand_cat_id
        cats_local = np.empty(m, dtype=np.int32)
        for i in range(m):
            cats_local[i] = int(cand_cat_id[c_start + i])
            out_chunk[loc0 + i, 25] = np.float32(cats_local[i])

        cat_order = np.argsort(cats_local)
        inv_m = 1.0 / float(m)
        ci = 0
        while ci < m:
            cj = ci + 1
            cur_cat = cats_local[cat_order[ci]]
            while cj < m and cats_local[cat_order[cj]] == cur_cat:
                cj += 1
            cnt = cj - ci
            cnt_f = np.float32(cnt)
            share_f = np.float32(float(cnt) * inv_m)

            if cnt == 1:
                idx0 = cat_order[ci]
                out_chunk[loc0 + idx0, 26] = cnt_f
                out_chunk[loc0 + idx0, 27] = share_f
                out_chunk[loc0 + idx0, 28] = np.float32(0.0)
                out_chunk[loc0 + idx0, 29] = np.float32(0.0)
                out_chunk[loc0 + idx0, 30] = np.float32(0.0)
                out_chunk[loc0 + idx0, 31] = np.float32(0.0)
                out_chunk[loc0 + idx0, 32] = np.float32(0.0)
            else:
                b_f1 = np.empty(cnt, dtype=np.float32)
                b_f4 = np.empty(cnt, dtype=np.float32)
                max_f5 = -1e38
                for t in range(cnt):
                    idx_t = cat_order[ci + t]
                    b_f1[t] = f_vals[0, idx_t]
                    b_f4[t] = f_vals[3, idx_t]
                    v5 = float(f_vals[4, idx_t])
                    if v5 > max_f5:
                        max_f5 = v5
                s_f1 = np.sort(b_f1)
                s_f4 = np.sort(b_f4)
                max_f1 = float(s_f1[cnt - 1])
                med_f1 = 0.5 * (float(s_f1[(cnt - 1) // 2]) + float(s_f1[cnt // 2]))
                max_f4 = float(s_f4[cnt - 1])
                med_f4 = 0.5 * (float(s_f4[(cnt - 1) // 2]) + float(s_f4[cnt // 2]))
                for t in range(cnt):
                    idx_t = cat_order[ci + t]
                    out_chunk[loc0 + idx_t, 26] = cnt_f
                    out_chunk[loc0 + idx_t, 27] = share_f
                    out_chunk[loc0 + idx_t, 28] = np.float32(float(f_vals[0, idx_t]) - max_f1)
                    out_chunk[loc0 + idx_t, 29] = np.float32(float(f_vals[0, idx_t]) - med_f1)
                    out_chunk[loc0 + idx_t, 30] = np.float32(float(f_vals[3, idx_t]) - max_f4)
                    out_chunk[loc0 + idx_t, 31] = np.float32(float(f_vals[3, idx_t]) - med_f4)
                    out_chunk[loc0 + idx_t, 32] = np.float32(float(f_vals[4, idx_t]) - max_f5)
            ci = cj

        # Explicit f4/f5 interactions (cols 33..39) + flags & feed meta (cols 40..44)
        for i in range(m):
            v1 = float(f_vals[0, i])
            v2 = float(f_vals[1, i])
            v3 = float(f_vals[2, i])
            v4 = float(f_vals[3, i])
            v5 = float(f_vals[4, i])

            denom = v5 + 1e-3
            if denom >= 0.0 and denom < 1e-4:
                denom = 1e-4
            elif denom < 0.0 and denom > -1e-4:
                denom = -1e-4
            ratio = v4 / denom
            if ratio > 1e6:
                ratio = 1e6
            elif ratio < -1e6:
                ratio = -1e6

            out_chunk[loc0 + i, 33] = np.float32(v4 * v5)
            out_chunk[loc0 + i, 34] = np.float32(v1 * v4)
            out_chunk[loc0 + i, 35] = np.float32(v1 * v5)
            out_chunk[loc0 + i, 36] = np.float32(v3 * v4)
            out_chunk[loc0 + i, 37] = np.float32(ratio)
            out_chunk[loc0 + i, 38] = np.float32(v1 - v5)
            out_chunk[loc0 + i, 39] = np.float32(v2 * v4)

            out_chunk[loc0 + i, 40] = np.float32(1.0 if v2 == 0.0 else 0.0)
            out_chunk[loc0 + i, 41] = is_anon
            out_chunk[loc0 + i, 42] = log1p_m
            out_chunk[loc0 + i, 43] = log1p_h
            out_chunk[loc0 + i, 44] = m_gt_150

        # ------------------------------------------------------------------
        # GROUP B (cols 45..73)
        # ------------------------------------------------------------------
        # Decode and normalize user embedding
        u_vec = np.empty(dim, dtype=np.float32)
        u_norm_sq = 0.0
        for d in range(dim):
            uv = fp16_lut[int(user_emb_u16[f, d])]
            u_vec[d] = uv
            u_norm_sq += float(uv) * float(uv)
        u_valid = u_norm_sq > 1e-6
        if u_valid:
            inv_un = np.float32(1.0 / math.sqrt(u_norm_sq))
            for d in range(dim):
                u_vec[d] *= inv_un

        # Identify valid candidate embeddings & gather normalized float32 rows
        cand_map = np.empty(m, dtype=np.int32)
        m_valid = 0
        for i in range(m):
            eidx = int(cand_emb_idx[c_start + i])
            ok = (eidx >= 0) and (eidx < n_item_emb)
            if ok and has_item_emb_valid:
                ok = bool(item_emb_valid[eidx])
            if ok:
                cand_map[i] = m_valid
                m_valid += 1
            else:
                cand_map[i] = -1

        cos_u_arr = np.zeros(m, dtype=np.float32)
        c_buf = np.empty((m_valid, dim), dtype=np.float32) if m_valid > 0 else np.empty((0, dim), dtype=np.float32)
        c_actually_valid = np.zeros(m, dtype=np.int8)

        if m_valid > 0:
            for i in range(m):
                cm = cand_map[i]
                if cm < 0:
                    continue
                eidx = int(cand_emb_idx[c_start + i])
                nsq = 0.0
                for d in range(dim):
                    ev = fp16_lut[int(item_emb_u16[eidx, d])]
                    c_buf[cm, d] = ev
                    nsq += float(ev) * float(ev)
                if nsq > 1e-6:
                    inv_n = np.float32(1.0 / math.sqrt(nsq))
                    dot_u = 0.0
                    for d in range(dim):
                        nv = c_buf[cm, d] * inv_n
                        c_buf[cm, d] = nv
                        if u_valid:
                            dot_u += float(nv) * float(u_vec[d])
                    if dot_u > 1.0:
                        dot_u = 1.0
                    elif dot_u < -1.0:
                        dot_u = -1.0
                    cos_u_arr[i] = np.float32(dot_u)
                    c_actually_valid[i] = 1
                else:
                    for d in range(dim):
                        c_buf[cm, d] = np.float32(0.0)
                    c_actually_valid[i] = 0

        # Per-feed z-score and percentile rank of cos_cand_user
        _feed_rank_z_max_med_nb(cos_u_arr, z_buf, pct_buf)
        for i in range(m):
            out_chunk[loc0 + i, 45] = np.float32(1.0 if c_actually_valid[i] == 1 else 0.0)
            out_chunk[loc0 + i, 46] = cos_u_arr[i]
            out_chunk[loc0 + i, 47] = z_buf[i]
            out_chunk[loc0 + i, 48] = pct_buf[i]

        # Initialize history similarity outputs to safe defaults
        for i in range(m):
            for col in range(49, 64):
                out_chunk[loc0 + i, col] = np.float32(0.0)
            out_chunk[loc0 + i, 64] = np.float32(NO_MATCH_AGE)
            out_chunk[loc0 + i, 65] = np.float32(math.log1p(NO_MATCH_AGE))
            out_chunk[loc0 + i, 66] = np.float32(0.0)
            out_chunk[loc0 + i, 67] = np.float32(0.0)

        # History embeddings + centroids + BLAS SGEMM (if H > 0)
        if h > 0:
            # Count valid history embeddings (checking index bounds & item_emb_valid)
            h_valid_idx = np.empty(h, dtype=np.int32)
            h_orig_pos = np.empty(h, dtype=np.int32)
            h_et_valid = np.empty(h, dtype=np.int8)
            h_valid = 0
            for j in range(h):
                eidx = int(hist_emb_idx[h_start + j])
                ok = (eidx >= 0) and (eidx < n_item_emb)
                if ok and has_item_emb_valid:
                    ok = bool(item_emb_valid[eidx])
                if ok:
                    h_valid_idx[h_valid] = eidx
                    h_orig_pos[h_valid] = j
                    h_et_valid[h_valid] = hist_event_type[h_start + j]
                    h_valid += 1

            # Decode & L2-normalize valid history vectors into contiguous (128, h_valid_actual)
            cent_all = np.zeros(dim, dtype=np.float64)
            cent_str = np.zeros(dim, dtype=np.float64)
            h_buf_t = (
                np.empty((dim, h_valid), dtype=np.float32)
                if h_valid > 0
                else np.empty((dim, 0), dtype=np.float32)
            )
            h_pos_actual = np.empty(h_valid, dtype=np.int32)
            h_et_actual = np.empty(h_valid, dtype=np.int8)
            h_act = 0
            h_str_cnt = 0

            vec_tmp = np.empty(dim, dtype=np.float32)
            for k in range(h_valid):
                eidx = h_valid_idx[k]
                nsq = 0.0
                for d in range(dim):
                    ev = fp16_lut[int(item_emb_u16[eidx, d])]
                    vec_tmp[d] = ev
                    nsq += float(ev) * float(ev)
                if nsq > 1e-6:
                    inv_n = np.float32(1.0 / math.sqrt(nsq))
                    et = h_et_valid[k]
                    is_strong = et >= 2
                    for d in range(dim):
                        nv = vec_tmp[d] * inv_n
                        h_buf_t[d, h_act] = nv
                        cent_all[d] += float(nv)
                        if is_strong:
                            cent_str[d] += float(nv)
                    h_pos_actual[h_act] = h_orig_pos[k]
                    h_et_actual[h_act] = et
                    h_act += 1
                    if is_strong:
                        h_str_cnt += 1

            hv_share = np.float32(float(h_act) / float(h))
            for i in range(m):
                out_chunk[loc0 + i, 49] = hv_share

            if m_valid > 0 and h_act > 0:
                # Normalize centroids
                cent_all_f = np.zeros(dim, dtype=np.float32)
                ca_nsq = 0.0
                for d in range(dim):
                    ca_nsq += cent_all[d] * cent_all[d]
                ca_valid = ca_nsq > 1e-10
                if ca_valid:
                    inv_ca = 1.0 / math.sqrt(ca_nsq)
                    for d in range(dim):
                        cent_all_f[d] = np.float32(cent_all[d] * inv_ca)

                cent_str_f = np.zeros(dim, dtype=np.float32)
                cs_valid = False
                if h_str_cnt > 0:
                    cs_nsq = 0.0
                    for d in range(dim):
                        cs_nsq += cent_str[d] * cent_str[d]
                    if cs_nsq > 1e-10:
                        cs_valid = True
                        inv_cs = 1.0 / math.sqrt(cs_nsq)
                        for d in range(dim):
                            cent_str_f[d] = np.float32(cent_str[d] * inv_cs)

                # Ensure contiguous right operand for cblas_sgemm
                if h_act == h_valid:
                    h_rhs = h_buf_t
                else:
                    h_rhs = np.empty((dim, h_act), dtype=np.float32)
                    for d in range(dim):
                        for hj in range(h_act):
                            h_rhs[d, hj] = h_buf_t[d, hj]

                sim_mat = np.dot(c_buf, h_rhs)  # (m_valid, h_act) float32 via BLAS SGEMM

                for i in range(m):
                    if c_actually_valid[i] == 0:
                        continue
                    cm = cand_map[i]

                    # Single linear pass over h_act similarities in L1 cache
                    top1 = -2.0
                    top2 = -2.0
                    top3 = -2.0
                    sum_all = 0.0
                    sum_sq_all = 0.0
                    best_age = NO_MATCH_AGE

                    max_l3 = -2.0
                    sum_l3 = 0.0
                    cnt_l3 = 0
                    max_l10 = -2.0
                    sum_l10 = 0.0
                    cnt_l10 = 0
                    max_l32 = -2.0
                    sum_l32 = 0.0
                    cnt_l32 = 0

                    max_et1 = -2.0
                    sum_et1 = 0.0
                    cnt_et1 = 0
                    max_et2p = -2.0
                    sum_et2p = 0.0
                    cnt_et2p = 0

                    for hj in range(h_act):
                        s = float(sim_mat[cm, hj])
                        if s > 1.0:
                            s = 1.0
                        elif s < -1.0:
                            s = -1.0

                        orig_j = h_pos_actual[hj]
                        if s > top1:
                            top3 = top2
                            top2 = top1
                            top1 = s
                            best_age = float(orig_j)
                        elif s > top2:
                            top3 = top2
                            top2 = s
                        elif s > top3:
                            top3 = s

                        sum_all += s
                        sum_sq_all += s * s

                        if orig_j < 32:
                            if s > max_l32:
                                max_l32 = s
                            sum_l32 += s
                            cnt_l32 += 1
                            if orig_j < 10:
                                if s > max_l10:
                                    max_l10 = s
                                sum_l10 += s
                                cnt_l10 += 1
                                if orig_j < 3:
                                    if s > max_l3:
                                        max_l3 = s
                                    sum_l3 += s
                                    cnt_l3 += 1

                        et = h_et_actual[hj]
                        if et == 1:
                            if s > max_et1:
                                max_et1 = s
                            sum_et1 += s
                            cnt_et1 += 1
                        elif et >= 2:
                            if s > max_et2p:
                                max_et2p = s
                            sum_et2p += s
                            cnt_et2p += 1

                    mean_all = sum_all / float(h_act)
                    if h_act >= 2:
                        var_all = sum_sq_all / float(h_act) - mean_all * mean_all
                        std_all = math.sqrt(var_all) if var_all > 0.0 else 0.0
                    else:
                        std_all = 0.0

                    if h_act == 1:
                        top3_mean = top1
                    elif h_act == 2:
                        top3_mean = 0.5 * (top1 + top2)
                    else:
                        top3_mean = (top1 + top2 + top3) / 3.0

                    out_chunk[loc0 + i, 50] = np.float32(top1)
                    out_chunk[loc0 + i, 51] = np.float32(top3_mean)
                    out_chunk[loc0 + i, 52] = np.float32(mean_all)
                    out_chunk[loc0 + i, 53] = np.float32(std_all)

                    if cnt_l3 > 0:
                        out_chunk[loc0 + i, 54] = np.float32(max_l3)
                        out_chunk[loc0 + i, 55] = np.float32(sum_l3 / float(cnt_l3))
                    if cnt_l10 > 0:
                        out_chunk[loc0 + i, 56] = np.float32(max_l10)
                        out_chunk[loc0 + i, 57] = np.float32(sum_l10 / float(cnt_l10))
                    if cnt_l32 > 0:
                        out_chunk[loc0 + i, 58] = np.float32(max_l32)
                        out_chunk[loc0 + i, 59] = np.float32(sum_l32 / float(cnt_l32))

                    if cnt_et1 > 0:
                        out_chunk[loc0 + i, 60] = np.float32(max_et1)
                        out_chunk[loc0 + i, 61] = np.float32(sum_et1 / float(cnt_et1))
                    if cnt_et2p > 0:
                        out_chunk[loc0 + i, 62] = np.float32(max_et2p)
                        out_chunk[loc0 + i, 63] = np.float32(sum_et2p / float(cnt_et2p))

                    out_chunk[loc0 + i, 64] = np.float32(best_age)
                    out_chunk[loc0 + i, 65] = np.float32(math.log1p(best_age))

                    if ca_valid:
                        dot_ca = 0.0
                        for d in range(dim):
                            dot_ca += float(c_buf[cm, d]) * float(cent_all_f[d])
                        if dot_ca > 1.0:
                            dot_ca = 1.0
                        elif dot_ca < -1.0:
                            dot_ca = -1.0
                        out_chunk[loc0 + i, 66] = np.float32(dot_ca)

                    if cs_valid:
                        dot_cs = 0.0
                        for d in range(dim):
                            dot_cs += float(c_buf[cm, d]) * float(cent_str_f[d])
                        if dot_cs > 1.0:
                            dot_cs = 1.0
                        elif dot_cs < -1.0:
                            dot_cs = -1.0
                        out_chunk[loc0 + i, 67] = np.float32(dot_cs)

            # History categorical & exact item match (cols 68..73)
            # Fast O(H + M) category histograms for cat_id in [0, 255], fallback scan otherwise
            cat_all = np.zeros(256, dtype=np.int32)
            cat_l10 = np.zeros(256, dtype=np.int32)
            cat_str = np.zeros(256, dtype=np.int32)
            for j in range(h):
                hc = int(hist_cat_id[h_start + j])
                if 0 <= hc < 256:
                    cat_all[hc] += 1
                    if j < 10:
                        cat_l10[hc] += 1
                    if hist_event_type[h_start + j] >= 2:
                        cat_str[hc] += 1

            inv_h = 1.0 / float(h)
            for i in range(m):
                cc = cats_local[i]
                if 0 <= cc < 256:
                    c_cnt = cat_all[cc]
                    c_l10 = cat_l10[cc]
                    c_str = cat_str[cc]
                else:
                    c_cnt = 0
                    c_l10 = 0
                    c_str = 0
                    for j in range(h):
                        if int(hist_cat_id[h_start + j]) == cc:
                            c_cnt += 1
                            if j < 10:
                                c_l10 += 1
                            if hist_event_type[h_start + j] >= 2:
                                c_str += 1

                out_chunk[loc0 + i, 68] = np.float32(c_cnt)
                out_chunk[loc0 + i, 69] = np.float32(float(c_cnt) * inv_h)
                out_chunk[loc0 + i, 70] = np.float32(c_l10)
                out_chunk[loc0 + i, 71] = np.float32(c_str)

                # Exact item match (earliest/newest index 0..H-1)
                it_id = int(cand_item_id[c_start + i])
                matched = np.float32(0.0)
                min_age = np.float32(NO_MATCH_AGE)
                for j in range(h):
                    if int(hist_item_id[h_start + j]) == it_id:
                        matched = np.float32(1.0)
                        min_age = np.float32(j)
                        break
                out_chunk[loc0 + i, 72] = matched
                out_chunk[loc0 + i, 73] = min_age
        else:
            # H == 0: zero out categorical/exact match features cleanly
            for i in range(m):
                out_chunk[loc0 + i, 68] = np.float32(0.0)
                out_chunk[loc0 + i, 69] = np.float32(0.0)
                out_chunk[loc0 + i, 70] = np.float32(0.0)
                out_chunk[loc0 + i, 71] = np.float32(0.0)
                out_chunk[loc0 + i, 72] = np.float32(0.0)
                out_chunk[loc0 + i, 73] = np.float32(NO_MATCH_AGE)


@njit(parallel=True, cache=True)
def _query_group_c_feeds_nb(
    feed_indices: np.ndarray,
    feed_indptr: np.ndarray,
    user_dense: np.ndarray,
    item_dense: np.ndarray,
    cat_dense: np.ndarray,
    u_item_stride: int,
    u_cat_stride: int,
    item_imp: np.ndarray,
    item_eff_imp: np.ndarray,
    item_clicks: np.ndarray,
    item_days_seen: np.ndarray,
    cat_imp: np.ndarray,
    cat_eff_imp: np.ndarray,
    cat_clicks: np.ndarray,
    user_feeds: np.ndarray,
    user_imp: np.ndarray,
    user_eff_imp: np.ndarray,
    user_clicks: np.ndarray,
    uniq_ui_keys: np.ndarray,
    user_ui_indptr: np.ndarray,
    ui_imp: np.ndarray,
    uniq_uc_keys: np.ndarray,
    user_uc_indptr: np.ndarray,
    uc_eff_imp: np.ndarray,
    uc_clicks: np.ndarray,
    prior_raw: float,
    prior_exp: float,
    out_c: np.ndarray,
) -> None:
    """Read-only parallel query of cumulative stats from days < d into `out_c` (N_rows, 15)."""
    n_f = feed_indices.shape[0]
    u_item_stride_i64 = np.int64(u_item_stride)
    u_cat_stride_i64 = np.int64(u_cat_stride)

    for fi in prange(n_f):
        f = int(feed_indices[fi])
        s = int(feed_indptr[f])
        e = int(feed_indptr[f + 1])
        if e <= s:
            continue

        u = int(user_dense[f])
        # Strict user_id > 0 guard: u == -1 means user_id == 0 (or unseen user in val/test,
        # which is distinguished via u == -2 for unseen positive user_id vs u == -1 for anon!)
        # Convention:
        #   u >= 0 : known train user (user_id > 0)
        #   u == -1: anonymous user (user_id == 0) -> ALL 6 user features strictly 0.0
        #   u == -2: unseen positive user (user_id > 0, not in train) -> 0 feeds/imp, prior CTR
        if u >= 0:
            uf = int(user_feeds[u])
            u_im = int(user_imp[u])
            u_eff = float(user_eff_imp[u])
            u_clk = float(user_clicks[u])
            f_u_feeds = np.float32(math.log1p(float(uf)))
            f_u_imp = np.float32(math.log1p(float(u_im)))
            f_u_ctr = np.float32((u_clk + ALPHA_USER_EXP * prior_exp) / (u_eff + ALPHA_USER_EXP))
            f_u_has = np.float32(1.0 if uf > 0 else 0.0)
            ui_lo = int(user_ui_indptr[u])
            ui_hi = int(user_ui_indptr[u + 1])
            uc_lo = int(user_uc_indptr[u])
            uc_hi = int(user_uc_indptr[u + 1])
            u_item_base = np.int64(u) * u_item_stride_i64
            u_cat_base = np.int64(u) * u_cat_stride_i64
        elif u == -2:
            # Cold positive user_id > 0 (not in train)
            f_u_feeds = np.float32(0.0)
            f_u_imp = np.float32(0.0)
            f_u_ctr = np.float32(prior_exp)
            f_u_has = np.float32(0.0)
            ui_lo = 0
            ui_hi = 0
            uc_lo = 0
            uc_hi = 0
            u_item_base = np.int64(0)
            u_cat_base = np.int64(0)
        else:
            # Anonymous user_id == 0: ALL 6 user features strictly 0.0
            f_u_feeds = np.float32(0.0)
            f_u_imp = np.float32(0.0)
            f_u_ctr = np.float32(0.0)
            f_u_has = np.float32(0.0)
            ui_lo = 0
            ui_hi = 0
            uc_lo = 0
            uc_hi = 0
            u_item_base = np.int64(0)
            u_cat_base = np.int64(0)

        for r in range(s, e):
            it = int(item_dense[r])
            if it >= 0:
                i_im = int(item_imp[it])
                i_eff = float(item_eff_imp[it])
                i_clk = float(item_clicks[it])
                i_days = int(item_days_seen[it])
            else:
                i_im = 0
                i_eff = 0.0
                i_clk = 0.0
                i_days = 0

            i_ctr_raw = (i_clk + ALPHA_ITEM_RAW * prior_raw) / (float(i_im) + ALPHA_ITEM_RAW)
            i_ctr_exp = (i_clk + ALPHA_ITEM_EXP * prior_exp) / (i_eff + ALPHA_ITEM_EXP)

            cd = int(cat_dense[r])
            if cd >= 0:
                c_im = int(cat_imp[cd])
                c_eff = float(cat_eff_imp[cd])
                c_clk = float(cat_clicks[cd])
            else:
                c_im = 0
                c_eff = 0.0
                c_clk = 0.0
            c_ctr_exp = (c_clk + ALPHA_CAT_EXP * prior_exp) / (c_eff + ALPHA_CAT_EXP)

            out_c[r, 0] = np.float32(math.log1p(float(i_im)))
            out_c[r, 1] = np.float32(i_eff)
            out_c[r, 2] = np.float32(i_ctr_raw)
            out_c[r, 3] = np.float32(i_ctr_exp)
            out_c[r, 4] = np.float32(1.0 if i_im == 0 else 0.0)
            out_c[r, 5] = np.float32(i_days)

            out_c[r, 6] = np.float32(math.log1p(float(c_im)))
            out_c[r, 7] = np.float32(c_ctr_exp)
            out_c[r, 8] = np.float32(i_ctr_exp - c_ctr_exp)

            out_c[r, 9] = f_u_feeds
            out_c[r, 10] = f_u_imp
            out_c[r, 11] = f_u_ctr

            if u >= 0:
                if it >= 0 and ui_lo < ui_hi:
                    pos_ui = _bsearch_int64(uniq_ui_keys, ui_lo, ui_hi, u_item_base + np.int64(it))
                    ui_c = int(ui_imp[pos_ui]) if pos_ui >= 0 else 0
                else:
                    ui_c = 0
                out_c[r, 12] = np.float32(math.log1p(float(ui_c)))

                if cd >= 0 and uc_lo < uc_hi:
                    pos_uc = _bsearch_int64(uniq_uc_keys, uc_lo, uc_hi, u_cat_base + np.int64(cd))
                    if pos_uc >= 0:
                        uc_eff = float(uc_eff_imp[pos_uc])
                        uc_clk = float(uc_clicks[pos_uc])
                    else:
                        uc_eff = 0.0
                        uc_clk = 0.0
                else:
                    uc_eff = 0.0
                    uc_clk = 0.0
                out_c[r, 13] = np.float32((uc_clk + ALPHA_UCAT_EXP * c_ctr_exp) / (uc_eff + ALPHA_UCAT_EXP))
            elif u == -2:
                out_c[r, 12] = np.float32(0.0)
                out_c[r, 13] = np.float32(c_ctr_exp)
            else:
                # user_id == 0 -> strictly 0.0
                out_c[r, 12] = np.float32(0.0)
                out_c[r, 13] = np.float32(0.0)

            out_c[r, 14] = f_u_has


@njit(cache=True)
def _update_group_c_day_nb(
    feed_indices: np.ndarray,
    day_seq_id: int,
    feed_indptr: np.ndarray,
    cand_pos: np.ndarray,
    cand_target: np.ndarray,
    user_dense: np.ndarray,
    item_dense: np.ndarray,
    cat_dense: np.ndarray,
    u_item_stride: int,
    u_cat_stride: int,
    m_bin_edges: np.ndarray,
    e_table: np.ndarray,
    item_imp: np.ndarray,
    item_eff_imp: np.ndarray,
    item_clicks: np.ndarray,
    item_days_seen: np.ndarray,
    item_last_day: np.ndarray,
    cat_imp: np.ndarray,
    cat_eff_imp: np.ndarray,
    cat_clicks: np.ndarray,
    user_feeds: np.ndarray,
    user_imp: np.ndarray,
    user_eff_imp: np.ndarray,
    user_clicks: np.ndarray,
    uniq_ui_keys: np.ndarray,
    user_ui_indptr: np.ndarray,
    ui_imp: np.ndarray,
    uniq_uc_keys: np.ndarray,
    user_uc_indptr: np.ndarray,
    uc_eff_imp: np.ndarray,
    uc_clicks: np.ndarray,
) -> Tuple[int, float, int]:
    """Deterministic single-threaded update of cumulative stats with all feeds of day `d`."""
    n_f = feed_indices.shape[0]
    max_pos_idx = e_table.shape[1] - 1
    n_edges = m_bin_edges.shape[0]
    u_item_stride_i64 = np.int64(u_item_stride)
    u_cat_stride_i64 = np.int64(u_cat_stride)

    add_imp = 0
    add_eff_imp = 0.0
    add_clicks = 0

    for fi in range(n_f):
        f = int(feed_indices[fi])
        s = int(feed_indptr[f])
        e = int(feed_indptr[f + 1])
        m = e - s
        if m <= 0:
            continue

        mb = 0
        while mb < n_edges and m > m_bin_edges[mb]:
            mb += 1

        u = int(user_dense[f])
        if u >= 0:
            user_feeds[u] += 1
            ui_lo = int(user_ui_indptr[u])
            ui_hi = int(user_ui_indptr[u + 1])
            uc_lo = int(user_uc_indptr[u])
            uc_hi = int(user_uc_indptr[u + 1])
            u_item_base = np.int64(u) * u_item_stride_i64
            u_cat_base = np.int64(u) * u_cat_stride_i64
        else:
            ui_lo = 0
            ui_hi = 0
            uc_lo = 0
            uc_hi = 0
            u_item_base = np.int64(0)
            u_cat_base = np.int64(0)

        for r in range(s, e):
            p = int(cand_pos[r])
            if p < 0:
                p = 0
            elif p > max_pos_idx:
                p = max_pos_idx
            eh = float(e_table[mb, p])
            y = 1 if cand_target[r] > 0 else 0

            add_imp += 1
            add_eff_imp += eh
            add_clicks += y

            it = int(item_dense[r])
            if it >= 0:
                item_imp[it] += 1
                item_eff_imp[it] += eh
                item_clicks[it] += y
                if item_last_day[it] != day_seq_id:
                    item_last_day[it] = day_seq_id
                    item_days_seen[it] += 1

            cd = int(cat_dense[r])
            if cd >= 0:
                cat_imp[cd] += 1
                cat_eff_imp[cd] += eh
                cat_clicks[cd] += y

            # Strictly user_id > 0 ONLY (u >= 0); anonymous user_id == 0 (u < 0) NEVER aggregated!
            if u >= 0:
                user_imp[u] += 1
                user_eff_imp[u] += eh
                user_clicks[u] += y

                if it >= 0 and ui_lo < ui_hi:
                    pos_ui = _bsearch_int64(uniq_ui_keys, ui_lo, ui_hi, u_item_base + np.int64(it))
                    if pos_ui >= 0:
                        ui_imp[pos_ui] += 1

                if cd >= 0 and uc_lo < uc_hi:
                    pos_uc = _bsearch_int64(uniq_uc_keys, uc_lo, uc_hi, u_cat_base + np.int64(cd))
                    if pos_uc >= 0:
                        uc_eff_imp[pos_uc] += eh
                        uc_clicks[pos_uc] += y

    return add_imp, add_eff_imp, add_clicks


# ---------------------------------------------------------------------------
# Causal Group C state container & builders
# ---------------------------------------------------------------------------


@dataclass
class CausalTrainState:
    """Final full-train cumulative statistics (used to query val and test strictly causally)."""

    uniq_items: np.ndarray
    uniq_cats: np.ndarray
    uniq_users: np.ndarray
    item_imp: np.ndarray
    item_eff_imp: np.ndarray
    item_clicks: np.ndarray
    item_days_seen: np.ndarray
    cat_imp: np.ndarray
    cat_eff_imp: np.ndarray
    cat_clicks: np.ndarray
    user_feeds: np.ndarray
    user_imp: np.ndarray
    user_eff_imp: np.ndarray
    user_clicks: np.ndarray
    uniq_ui_keys: np.ndarray
    user_ui_indptr: np.ndarray
    ui_imp: np.ndarray
    uniq_uc_keys: np.ndarray
    user_uc_indptr: np.ndarray
    uc_eff_imp: np.ndarray
    uc_clicks: np.ndarray
    prior_raw: float
    prior_exp: float
    n_train_days: int
    train_day_min: int
    train_day_max: int


def _sorted_unique_int64_lowmem(arr: np.ndarray) -> np.ndarray:
    """Returns sorted unique int64 values via in-place sort + linear compaction."""
    if len(arr) == 0:
        return np.empty(0, dtype=np.int64)
    buf = np.array(arr, dtype=np.int64, copy=True)
    buf.sort()
    n_u = int(_dedup_sorted_int64_inplace_nb(buf))
    return buf[:n_u].copy()


def _map_users_for_query(user_ids: np.ndarray, uniq_users: np.ndarray) -> np.ndarray:
    """Maps user_ids -> dense index (>= 0), -1 for user_id == 0 (anon), -2 for unseen user_id > 0."""
    n = len(user_ids)
    out = np.empty(n, dtype=np.int32)
    if len(uniq_users) > 0:
        _map_int64_to_dense_nb(np.ascontiguousarray(user_ids, dtype=np.int64), uniq_users, out)
    else:
        out.fill(-1)
    # Distinguish unseen positive users (-2) from anonymous user_id == 0 (-1)
    anon_mask = user_ids == 0
    unseen_pos_mask = (~anon_mask) & (out < 0)
    out[anon_mask] = -1
    out[unseen_pos_mask] = -2
    return out


def compute_train_group_c_causal(
    train_dir: Path,
    out_c_path: Optional[Path] = None,
    max_train_feeds: Optional[int] = None,
    m_bin_edges: Tuple[int, ...] = DEFAULT_M_BIN_EDGES,
    min_e: float = DEFAULT_MIN_E,
    prior_strength: float = DEFAULT_PRIOR_STRENGTH,
    verbose: bool = True,
) -> Tuple[np.ndarray, CausalTrainState]:
    """Computes strictly causal day < d Group C features for train + final CausalTrainState.

    For each sorted MSK day `d`:
    1. QUERY cumulative stats from days `< d` -> writes into `out_c` at original row indices.
    2. UPDATE cumulative exposure counts with day `d`, fit causal day exposure model on days `<= d`,
       and update item/category/user cumulative stats with day `d`.
    Therefore, mutating ANY target on day `>= d` leaves ALL features on days `<= d` bitwise identical.
    """
    t0 = time.time()
    feed_indptr = _as_ndarray_view(np.load(train_dir / "feed_indptr.npy", mmap_mode="r"))
    n_feeds = int(len(feed_indptr) - 1) if max_train_feeds is None else min(int(max_train_feeds), int(len(feed_indptr) - 1))
    n_rows = int(feed_indptr[n_feeds])

    feed_ts = np.asarray(np.load(train_dir / "feed_ts.npy", mmap_mode="r")[:n_feeds], dtype=np.int64)
    user_id = np.asarray(np.load(train_dir / "user_id.npy", mmap_mode="r")[:n_feeds], dtype=np.int64)
    cand_item = _as_ndarray_view(np.load(train_dir / "cand_item_id.npy", mmap_mode="r"))[:n_rows]
    cand_cat = _as_ndarray_view(np.load(train_dir / "cand_cat_id.npy", mmap_mode="r"))[:n_rows]
    cand_pos = _as_ndarray_view(np.load(train_dir / "cand_pos.npy", mmap_mode="r"))[:n_rows]
    cand_target = _as_ndarray_view(np.load(train_dir / "cand_target.npy", mmap_mode="r"))[:n_rows]

    if verbose:
        print(f"[GroupC] Indexing unique items/cats/users across {n_feeds:,} feeds ({n_rows:,} rows)...", flush=True)

    # 1. Build dense ID vocabularies
    uniq_items = _sorted_unique_int64_lowmem(cand_item)
    u_item = int(len(uniq_items))
    item_dense = np.empty(n_rows, dtype=np.int32)
    if n_rows > 0 and u_item > 0:
        _map_int64_to_dense_nb(cand_item, uniq_items, item_dense)

    uniq_cats = np.unique(np.asarray(cand_cat, dtype=np.int64))
    u_cat = int(len(uniq_cats))
    cat_dense = np.empty(n_rows, dtype=np.int16)
    if n_rows > 0 and u_cat > 0:
        _map_cat_to_dense_nb(cand_cat, uniq_cats, cat_dense)

    pos_users = user_id[user_id > 0]
    uniq_users = _sorted_unique_int64_lowmem(pos_users)
    u_user = int(len(uniq_users))
    user_dense = _map_users_for_query(user_id, uniq_users)
    # Note: for train feeds, every user_id > 0 is in uniq_users, so user_dense >= 0 iff user_id > 0, else -1

    if u_user > 0 and u_item > 0 and (u_user * u_item >= (1 << 62)):
        raise OverflowError(f"u_user * u_item overflow int64 packing: {u_user} * {u_item}")

    # 2. Build CSR-indexed sparse pair tables for (user_id > 0, item) and (user_id > 0, cat)
    feed_lens = np.diff(feed_indptr[: n_feeds + 1])
    n_nonanon_rows = int(np.sum(feed_lens[user_dense >= 0])) if n_feeds > 0 else 0

    if n_nonanon_rows > 0 and u_user > 0 and u_item > 0:
        ui_buf = np.empty(n_nonanon_rows, dtype=np.int64)
        filled = int(_fill_pair_keys_nb(n_feeds, feed_indptr, user_dense, item_dense, u_item, ui_buf))
        ui_buf = ui_buf[:filled]
        ui_buf.sort()
        n_uniq_ui = int(_dedup_sorted_int64_inplace_nb(ui_buf))
        uniq_ui_keys = ui_buf[:n_uniq_ui].copy()
        del ui_buf
        user_ui_indptr = np.searchsorted(
            uniq_ui_keys, np.arange(u_user + 1, dtype=np.int64) * np.int64(u_item)
        ).astype(np.int64)
    else:
        uniq_ui_keys = np.empty(0, dtype=np.int64)
        user_ui_indptr = np.zeros(u_user + 1, dtype=np.int64)

    if n_nonanon_rows > 0 and u_user > 0 and u_cat > 0:
        uc_buf = np.empty(n_nonanon_rows, dtype=np.int64)
        filled_uc = int(_fill_pair_keys_nb(n_feeds, feed_indptr, user_dense, cat_dense, u_cat, uc_buf))
        uc_buf = uc_buf[:filled_uc]
        uc_buf.sort()
        n_uniq_uc = int(_dedup_sorted_int64_inplace_nb(uc_buf))
        uniq_uc_keys = uc_buf[:n_uniq_uc].copy()
        del uc_buf
        user_uc_indptr = np.searchsorted(
            uniq_uc_keys, np.arange(u_user + 1, dtype=np.int64) * np.int64(u_cat)
        ).astype(np.int64)
    else:
        uniq_uc_keys = np.empty(0, dtype=np.int64)
        user_uc_indptr = np.zeros(u_user + 1, dtype=np.int64)

    if verbose:
        print(
            f"[GroupC] Vocab built in {time.time() - t0:.1f}s: "
            f"items={u_item:,}, cats={u_cat:,}, users={u_user:,}, "
            f"ui_pairs={len(uniq_ui_keys):,}, uc_pairs={len(uniq_uc_keys):,}",
            flush=True,
        )

    # 3. Allocate cumulative stat buffers
    item_imp = np.zeros(u_item, dtype=np.int32)
    item_eff_imp = np.zeros(u_item, dtype=np.float64)
    item_clicks = np.zeros(u_item, dtype=np.int32)
    item_days_seen = np.zeros(u_item, dtype=np.int16)
    item_last_day = np.full(u_item, -1, dtype=np.int32)

    cat_imp = np.zeros(u_cat, dtype=np.int64)
    cat_eff_imp = np.zeros(u_cat, dtype=np.float64)
    cat_clicks = np.zeros(u_cat, dtype=np.int64)

    user_feeds = np.zeros(u_user, dtype=np.int32)
    user_imp = np.zeros(u_user, dtype=np.int32)
    user_eff_imp = np.zeros(u_user, dtype=np.float64)
    user_clicks = np.zeros(u_user, dtype=np.int32)

    ui_imp = np.zeros(len(uniq_ui_keys), dtype=np.int32)
    uc_eff_imp = np.zeros(len(uniq_uc_keys), dtype=np.float64)
    uc_clicks = np.zeros(len(uniq_uc_keys), dtype=np.int32)

    # Allocate output buffer (memmap or RAM) for train Group C (N_rows, 15) float32
    if out_c_path is not None:
        out_c_path = Path(out_c_path)
        out_c_path.parent.mkdir(parents=True, exist_ok=True)
        out_c = np.lib.format.open_memmap(out_c_path, mode="w+", dtype=np.float32, shape=(n_rows, N_GROUP_C))
    else:
        out_c = np.empty((n_rows, N_GROUP_C), dtype=np.float32)
    out_c_view = _as_ndarray_view(out_c)

    # 4. Sort train feeds by MSK day (handling unsorted feed_ts!)
    days = msk_day_from_ts(feed_ts)
    day_order = np.argsort(days, kind="mergesort")
    sorted_days = days[day_order]
    uniq_days, day_starts = np.unique(sorted_days, return_index=True)
    day_ends = np.append(day_starts[1:], len(day_order))

    edges = np.asarray(m_bin_edges, dtype=np.int32)
    obs_max_pos = int(np.max(cand_pos)) if n_rows > 0 else 0
    eff_max_pos = max(DEFAULT_MAX_POS, obs_max_pos + 1)
    exp_imp_counts = np.zeros((len(edges) + 1, eff_max_pos), dtype=np.int64)
    exp_clk_counts = np.zeros((len(edges) + 1, eff_max_pos), dtype=np.int64)

    global_imp = 0
    global_eff_imp = 0.0
    global_clicks = 0

    for d_idx in range(len(uniq_days)):
        b0 = int(day_starts[d_idx])
        b1 = int(day_ends[d_idx])
        day_feeds = np.ascontiguousarray(day_order[b0:b1], dtype=np.int64)

        # Priors computed STRICTLY from days < d
        if global_imp > 0 and global_eff_imp > 1e-6:
            prior_raw = float(global_clicks) / float(global_imp)
            prior_exp = float(global_clicks) / float(global_eff_imp)
        else:
            prior_raw = DEFAULT_PRIOR_RAW
            prior_exp = DEFAULT_PRIOR_EXP

        # PHASE 1: QUERY strictly < d (read-only parallel kernel)
        _query_group_c_feeds_nb(
            day_feeds,
            feed_indptr,
            user_dense,
            item_dense,
            cat_dense,
            u_item,
            u_cat,
            item_imp,
            item_eff_imp,
            item_clicks,
            item_days_seen,
            cat_imp,
            cat_eff_imp,
            cat_clicks,
            user_feeds,
            user_imp,
            user_eff_imp,
            user_clicks,
            uniq_ui_keys,
            user_ui_indptr,
            ui_imp,
            uniq_uc_keys,
            user_uc_indptr,
            uc_eff_imp,
            uc_clicks,
            prior_raw,
            prior_exp,
            out_c_view,
        )

        # PHASE 2: UPDATE with day d (causal exposure counts <= d, then stats)
        accumulate_exposure_counts_for_feeds(
            day_feeds, feed_indptr, cand_pos, cand_target, edges, exp_imp_counts, exp_clk_counts
        )
        day_exp_model = ExposureModel.fit_from_counts(
            exp_imp_counts,
            exp_clk_counts,
            m_bin_edges=edges,
            min_e=min_e,
            prior_strength=prior_strength,
        )

        add_imp, add_eff, add_clk = _update_group_c_day_nb(
            day_feeds,
            d_idx,
            feed_indptr,
            cand_pos,
            cand_target,
            user_dense,
            item_dense,
            cat_dense,
            u_item,
            u_cat,
            edges,
            day_exp_model.e_table,
            item_imp,
            item_eff_imp,
            item_clicks,
            item_days_seen,
            item_last_day,
            cat_imp,
            cat_eff_imp,
            cat_clicks,
            user_feeds,
            user_imp,
            user_eff_imp,
            user_clicks,
            uniq_ui_keys,
            user_ui_indptr,
            ui_imp,
            uniq_uc_keys,
            user_uc_indptr,
            uc_eff_imp,
            uc_clicks,
        )
        global_imp += int(add_imp)
        global_eff_imp += float(add_eff)
        global_clicks += int(add_clk)

        if verbose:
            print(
                f"  [GroupC] MSK day {d_idx + 1}/{len(uniq_days)} ({int(uniq_days[d_idx])}) "
                f"| feeds={len(day_feeds):,} | cum_imp={global_imp:,} "
                f"| prior_exp={prior_exp:.5f} | elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    if out_c_path is not None:
        out_c.flush()

    final_prior_raw = float(global_clicks) / float(global_imp) if global_imp > 0 else DEFAULT_PRIOR_RAW
    final_prior_exp = float(global_clicks) / float(global_eff_imp) if global_eff_imp > 1e-6 else DEFAULT_PRIOR_EXP

    state = CausalTrainState(
        uniq_items=uniq_items,
        uniq_cats=uniq_cats,
        uniq_users=uniq_users,
        item_imp=item_imp,
        item_eff_imp=item_eff_imp,
        item_clicks=item_clicks,
        item_days_seen=item_days_seen,
        cat_imp=cat_imp,
        cat_eff_imp=cat_eff_imp,
        cat_clicks=cat_clicks,
        user_feeds=user_feeds,
        user_imp=user_imp,
        user_eff_imp=user_eff_imp,
        user_clicks=user_clicks,
        uniq_ui_keys=uniq_ui_keys,
        user_ui_indptr=user_ui_indptr,
        ui_imp=ui_imp,
        uniq_uc_keys=uniq_uc_keys,
        user_uc_indptr=user_uc_indptr,
        uc_eff_imp=uc_eff_imp,
        uc_clicks=uc_clicks,
        prior_raw=final_prior_raw,
        prior_exp=final_prior_exp,
        n_train_days=int(len(uniq_days)),
        train_day_min=int(uniq_days[0]) if len(uniq_days) > 0 else -1,
        train_day_max=int(uniq_days[-1]) if len(uniq_days) > 0 else -1,
    )
    return out_c, state


def query_split_group_c(
    split_dir: Path,
    state: CausalTrainState,
    max_feeds: Optional[int] = None,
) -> np.ndarray:
    """Queries final full-train cumulative stats for `val` or `test` (returns float32 [N_rows, 15])."""
    feed_indptr = _as_ndarray_view(np.load(split_dir / "feed_indptr.npy", mmap_mode="r"))
    n_feeds = int(len(feed_indptr) - 1) if max_feeds is None else min(int(max_feeds), int(len(feed_indptr) - 1))
    n_rows = int(feed_indptr[n_feeds])
    out_c = np.empty((n_rows, N_GROUP_C), dtype=np.float32)
    if n_rows == 0:
        return out_c

    user_id = np.asarray(np.load(split_dir / "user_id.npy", mmap_mode="r")[:n_feeds], dtype=np.int64)
    cand_item = _as_ndarray_view(np.load(split_dir / "cand_item_id.npy", mmap_mode="r"))[:n_rows]
    cand_cat = _as_ndarray_view(np.load(split_dir / "cand_cat_id.npy", mmap_mode="r"))[:n_rows]

    user_dense = _map_users_for_query(user_id, state.uniq_users)
    item_dense = np.full(n_rows, -1, dtype=np.int32)
    if len(state.uniq_items) > 0:
        _map_int64_to_dense_nb(cand_item, state.uniq_items, item_dense)

    cat_dense = np.full(n_rows, -1, dtype=np.int16)
    if len(state.uniq_cats) > 0:
        _map_cat_to_dense_nb(cand_cat, state.uniq_cats, cat_dense)

    all_feeds = np.arange(n_feeds, dtype=np.int64)
    _query_group_c_feeds_nb(
        all_feeds,
        feed_indptr,
        user_dense,
        item_dense,
        cat_dense,
        int(len(state.uniq_items)),
        int(len(state.uniq_cats)),
        state.item_imp,
        state.item_eff_imp,
        state.item_clicks,
        state.item_days_seen,
        state.cat_imp,
        state.cat_eff_imp,
        state.cat_clicks,
        state.user_feeds,
        state.user_imp,
        state.user_eff_imp,
        state.user_clicks,
        state.uniq_ui_keys,
        state.user_ui_indptr,
        state.ui_imp,
        state.uniq_uc_keys,
        state.user_uc_indptr,
        state.uc_eff_imp,
        state.uc_clicks,
        state.prior_raw,
        state.prior_exp,
        out_c,
    )
    return out_c


# ---------------------------------------------------------------------------
# Full split streaming builder into float32 memmap (Variant A)
# ---------------------------------------------------------------------------


def build_split_feature_memmap(
    split_dir: Path,
    out_path: Path,
    group_c_array: np.ndarray,
    max_feeds: Optional[int] = None,
    chunk_feeds: int = 8192,
    split_name: str = "split",
    verbose: bool = True,
) -> Dict[str, object]:
    """Streams Groups A (45) + B (29) + C (15) sequentially into `out_path` float32 memmap."""
    t0 = time.time()
    feed_indptr = _as_ndarray_view(np.load(split_dir / "feed_indptr.npy", mmap_mode="r"))
    hist_indptr = _as_ndarray_view(np.load(split_dir / "hist_indptr.npy", mmap_mode="r"))
    n_feeds = int(len(feed_indptr) - 1) if max_feeds is None else min(int(max_feeds), int(len(feed_indptr) - 1))
    n_rows = int(feed_indptr[n_feeds])

    if group_c_array.shape != (n_rows, N_GROUP_C):
        raise ValueError(
            f"[{split_name}] group_c_array shape {group_c_array.shape} != expected ({n_rows}, {N_GROUP_C})"
        )

    user_id = _as_ndarray_view(np.load(split_dir / "user_id.npy", mmap_mode="r"))
    cand_item_id = _as_ndarray_view(np.load(split_dir / "cand_item_id.npy", mmap_mode="r"))
    cand_cat_id = _as_ndarray_view(np.load(split_dir / "cand_cat_id.npy", mmap_mode="r"))
    cand_f1_f5 = _as_ndarray_view(np.load(split_dir / "cand_f1_f5.npy", mmap_mode="r"))
    cand_emb_idx = _as_ndarray_view(np.load(split_dir / "cand_emb_idx.npy", mmap_mode="r"))

    hist_item_id = _as_ndarray_view(np.load(split_dir / "hist_item_id.npy", mmap_mode="r"))
    hist_cat_id = _as_ndarray_view(np.load(split_dir / "hist_cat_id.npy", mmap_mode="r"))
    hist_event_type = _as_ndarray_view(np.load(split_dir / "hist_event_type.npy", mmap_mode="r"))
    hist_emb_idx = _as_ndarray_view(np.load(split_dir / "hist_emb_idx.npy", mmap_mode="r"))

    item_emb_fp16 = _as_ndarray_view(np.load(split_dir / "item_emb_fp16.npy", mmap_mode="r"))
    user_emb_fp16 = _as_ndarray_view(np.load(split_dir / "user_emb_fp16.npy", mmap_mode="r"))
    item_emb_u16 = item_emb_fp16.view(np.uint16)
    user_emb_u16 = user_emb_fp16.view(np.uint16)

    valid_path = split_dir / "item_emb_valid.npy"
    if valid_path.exists():
        item_emb_valid = _as_ndarray_view(np.load(valid_path, mmap_mode="r"))
        has_item_emb_valid = True
    else:
        item_emb_valid = np.empty(0, dtype=np.bool_)
        has_item_emb_valid = False

    fp16_lut = get_fp16_lut()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    X_mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(n_rows, N_FEATURES))

    nan_inf_total = 0
    with _single_thread_blas():
        for f0 in range(0, n_feeds, chunk_feeds):
            f1 = min(f0 + chunk_feeds, n_feeds)
            r0 = int(feed_indptr[f0])
            r1 = int(feed_indptr[f1])
            n_blk = r1 - r0
            if n_blk <= 0:
                continue

            blk = np.empty((n_blk, N_FEATURES), dtype=np.float32)
            _compute_group_ab_chunk_nb(
                f0,
                f1,
                feed_indptr,
                hist_indptr,
                user_id,
                cand_item_id,
                cand_cat_id,
                cand_f1_f5,
                cand_emb_idx,
                hist_item_id,
                hist_cat_id,
                hist_event_type,
                hist_emb_idx,
                item_emb_u16,
                item_emb_valid,
                has_item_emb_valid,
                user_emb_u16,
                fp16_lut,
                blk,
            )
            blk[:, GROUP_C_OFFSET:] = group_c_array[r0:r1]

            non_fin = int(np.count_nonzero(~np.isfinite(blk)))
            if non_fin > 0:
                nan_inf_total += non_fin
                raise RuntimeError(
                    f"[{split_name}] Detected {non_fin} NaN/Inf values in feeds [{f0}, {f1})!"
                )

            X_mm[r0:r1] = blk

            if verbose and (((f0 // chunk_feeds) + 1) % 32 == 0 or f1 == n_feeds):
                elapsed = time.time() - t0
                rate = r1 / max(elapsed, 1e-6)
                print(
                    f"  [{split_name}] feeds={f1:,}/{n_feeds:,} | rows={r1:,}/{n_rows:,} "
                    f"| {rate / 1e6:.2f}M rows/s | elapsed={elapsed:.1f}s",
                    flush=True,
                )

    _close_memmap(X_mm)
    del X_mm

    return {
        "split": split_name,
        "path": str(out_path),
        "n_feeds": n_feeds,
        "n_rows": n_rows,
        "n_features": N_FEATURES,
        "dtype": "float32",
        "nan_inf_count": nan_inf_total,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def save_feature_names(out_path: Path) -> Dict[str, object]:
    """Saves ordered feature schema metadata to `data/tD/feature_names.json`."""
    payload = {
        "n_features": N_FEATURES,
        "dtype": "float32",
        "precision_mode": "variant_a_float32_features",
        "counts": {
            "group_a": N_GROUP_A,
            "group_b": N_GROUP_B,
            "group_c": N_GROUP_C,
        },
        "group_a": list(GROUP_A_NAMES),
        "group_b": list(GROUP_B_NAMES),
        "group_c": list(GROUP_C_NAMES),
        "feature_names": list(FEATURE_NAMES),
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return payload


def build_all_features(
    memmap_dir: Path,
    out_dir: Path,
    max_train_feeds: Optional[int] = None,
    chunk_feeds: int = 8192,
    verbose: bool = True,
) -> Dict[str, object]:
    """End-to-end strictly causal feature build for train, val, and test + ExposureModel D-Init.

    Outputs in `out_dir`:
    - `exposure_model.npz`
    - `init_score_train.npy` (float32, log(e_hat), strictly for train only!)
    - `X_train.npy`, `X_val.npy`, `X_test.npy` (float32 memmaps, shape [N_rows, 89])
    - `feature_names.json`
    """
    t_all = time.time()
    memmap_dir = Path(memmap_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_dir = memmap_dir / "train"
    val_dir = memmap_dir / "val"
    te_dir = memmap_dir / "test"

    # 1. Fit full-train clean ExposureModel & compute train-only D-Init = log(e_hat)
    if verbose:
        print("[Exposure] Fitting clean monotonic ExposureModel e_hat(pos, M) on train...", flush=True)
    t_exp = time.time()
    tr_indptr = np.load(tr_dir / "feed_indptr.npy", mmap_mode="r")
    n_tr_feeds = int(len(tr_indptr) - 1) if max_train_feeds is None else min(int(max_train_feeds), int(len(tr_indptr) - 1))
    tr_pos = np.load(tr_dir / "cand_pos.npy", mmap_mode="r")
    tr_tgt = np.load(tr_dir / "cand_target.npy", mmap_mode="r")

    exp_model = ExposureModel.fit(
        feed_indptr=tr_indptr,
        cand_pos=tr_pos,
        cand_target=tr_tgt,
        n_feeds=n_tr_feeds,
    )
    exp_model.save(out_dir / "exposure_model.npz")
    init_score = exp_model.compute_init_score(
        feed_indptr=tr_indptr,
        cand_pos=tr_pos,
        n_feeds=n_tr_feeds,
        out_path=out_dir / "init_score_train.npy",
    )
    if not np.all(np.isfinite(init_score)):
        raise RuntimeError("init_score_train contains NaN/Inf!")
    _close_memmap(init_score)
    del init_score
    if verbose:
        print(
            f"[Exposure] Done in {time.time() - t_exp:.1f}s -> {exp_model.summary()['global_e_at_pos']}",
            flush=True,
        )

    # 2. Strictly causal Group C for train (day < d) + query val & test on final train state
    tmp_tr_c_path = out_dir / "_tmp_X_train_C.npy"
    tr_c_arr, causal_state = compute_train_group_c_causal(
        train_dir=tr_dir,
        out_c_path=tmp_tr_c_path,
        max_train_feeds=max_train_feeds,
        verbose=verbose,
    )

    if verbose:
        print("[GroupC] Querying final train stats for val and test...", flush=True)
    val_c_arr = query_split_group_c(val_dir, causal_state)
    te_c_arr = query_split_group_c(te_dir, causal_state)

    # Free heavy Group C hash/vocab tables before streaming A+B
    causal_meta = {
        "n_train_days": causal_state.n_train_days,
        "train_day_min": causal_state.train_day_min,
        "train_day_max": causal_state.train_day_max,
        "n_uniq_items": int(len(causal_state.uniq_items)),
        "n_uniq_cats": int(len(causal_state.uniq_cats)),
        "n_uniq_users": int(len(causal_state.uniq_users)),
        "n_uniq_ui_pairs": int(len(causal_state.uniq_ui_keys)),
        "n_uniq_uc_pairs": int(len(causal_state.uniq_uc_keys)),
        "final_prior_raw": causal_state.prior_raw,
        "final_prior_exp": causal_state.prior_exp,
    }
    del causal_state

    # 3. Sequentially stream full 89-feature matrices for train, val, test
    tr_info = build_split_feature_memmap(
        split_dir=tr_dir,
        out_path=out_dir / "X_train.npy",
        group_c_array=tr_c_arr,
        max_feeds=max_train_feeds,
        chunk_feeds=chunk_feeds,
        split_name="train",
        verbose=verbose,
    )
    # Release and remove temporary Group C buffer
    _close_memmap(tr_c_arr)
    del tr_c_arr
    if tmp_tr_c_path.exists():
        tmp_tr_c_path.unlink()

    val_info = build_split_feature_memmap(
        split_dir=val_dir,
        out_path=out_dir / "X_val.npy",
        group_c_array=val_c_arr,
        max_feeds=None,
        chunk_feeds=chunk_feeds,
        split_name="val",
        verbose=verbose,
    )
    del val_c_arr

    te_info = build_split_feature_memmap(
        split_dir=te_dir,
        out_path=out_dir / "X_test.npy",
        group_c_array=te_c_arr,
        max_feeds=None,
        chunk_feeds=chunk_feeds,
        split_name="test",
        verbose=verbose,
    )
    del te_c_arr

    save_feature_names(out_dir / "feature_names.json")

    return {
        "n_features": N_FEATURES,
        "has_numba": HAS_NUMBA,
        "exposure": exp_model.summary(),
        "causal_group_c": causal_meta,
        "splits": {
            "train": tr_info,
            "val": val_info,
            "test": te_info,
        },
        "total_elapsed_sec": round(time.time() - t_all, 2),
    }
