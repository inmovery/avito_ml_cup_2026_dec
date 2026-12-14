"""User-fold assignment (with strict `user_id == 0` isolation) and linear intra-feed normalizers.

Hard invariants:
- `user_id == 0` (~4% anonymous feeds) is NEVER grouped into one fold: anonymous feeds are
  deterministically assigned to folds by hashing `feed_id`, while `user_id > 0` feeds are
  grouped by hashing `user_id`.
- NO Rank-Gauss and NO `rank_pct` in pooling/blending (`--no-rank-gauss`): only strictly
  positive affine per-feed normalizers (`per_feed_zscore_fast` and `per_feed_iqr`) are allowed
  for blending/stacking. (`per_feed_pct` is used exclusively as an auxiliary feature column.)
"""

from __future__ import annotations

import math
import numpy as np

try:
    from numba import njit, prange
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def _wrap(fn):
            return fn
        return _wrap

    prange = range


@njit(cache=True)
def _splitmix64_u64(x: np.uint64) -> np.uint64:
    z = x + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(parallel=True, cache=True)
def _assign_user_folds_nb(
    user_id: np.ndarray,
    feed_id: np.ndarray,
    n_folds: int,
    seed: int,
    out_folds: np.ndarray,
) -> None:
    n = user_id.shape[0]
    u_salt = np.uint64(seed) * np.uint64(0xD1B54A32D192ED03)
    f_salt = (np.uint64(seed) ^ np.uint64(0x94D049BB133111EB)) * np.uint64(0x9E3779B97F4A7C15)
    nf_u64 = np.uint64(n_folds)
    for i in prange(n):
        uid = int(user_id[i])
        if uid == 0:
            # Strict anonymous isolation: hash feed_id, NEVER group user_id == 0 together!
            fid_u64 = np.uint64(np.int64(feed_id[i]))
            h = _splitmix64_u64(fid_u64 ^ f_salt)
        else:
            uid_u64 = np.uint64(np.int64(uid))
            h = _splitmix64_u64(uid_u64 ^ u_salt)
        out_folds[i] = np.int8(h % nf_u64)


def assign_user_folds(
    user_id: np.ndarray,
    feed_id: np.ndarray,
    n_folds: int = 5,
    seed: int = 951,
) -> np.ndarray:
    """Assigns feed-level folds [0, n_folds - 1] isolating `user_id == 0` via `feed_id` hash."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    u_arr = np.asarray(user_id, dtype=np.int64)
    f_arr = np.asarray(feed_id, dtype=np.int64)
    if u_arr.shape != f_arr.shape:
        raise ValueError(f"Shape mismatch: user_id {u_arr.shape} vs feed_id {f_arr.shape}")
    out = np.empty(u_arr.shape[0], dtype=np.int8)
    _assign_user_folds_nb(u_arr, f_arr, int(n_folds), int(seed), out)
    return out


@njit(parallel=True, cache=True)
def _per_feed_zscore_nb(scores: np.ndarray, feed_indptr: np.ndarray, eps: float, out: np.ndarray) -> None:
    n_feeds = len(feed_indptr) - 1
    for f in prange(n_feeds):
        s = int(feed_indptr[f])
        e = int(feed_indptr[f + 1])
        m = e - s
        if m <= 0:
            continue
        if m == 1:
            out[s] = np.float32(0.0)
            continue
        acc = 0.0
        for i in range(s, e):
            acc += float(scores[i])
        mu = acc / float(m)
        var = 0.0
        for i in range(s, e):
            d = float(scores[i]) - mu
            var += d * d
        sd = math.sqrt(var / float(m))
        if sd < eps:
            for i in range(s, e):
                out[i] = np.float32(0.0)
        else:
            inv = 1.0 / sd
            for i in range(s, e):
                out[i] = np.float32((float(scores[i]) - mu) * inv)


def per_feed_zscore_fast(scores: np.ndarray, feed_indptr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Parallel Numba intra-feed z-score (strictly linear per feed, 0 NaN/Inf)."""
    sc = np.asarray(scores, dtype=np.float32)
    indptr = np.asarray(feed_indptr, dtype=np.int64)
    out = np.empty(sc.shape[0], dtype=np.float32)
    _per_feed_zscore_nb(sc, indptr, float(eps), out)
    return out


@njit(parallel=True, cache=True)
def _per_feed_iqr_nb(scores: np.ndarray, feed_indptr: np.ndarray, eps: float, out: np.ndarray) -> None:
    n_feeds = len(feed_indptr) - 1
    for f in prange(n_feeds):
        s = int(feed_indptr[f])
        e = int(feed_indptr[f + 1])
        m = e - s
        if m <= 0:
            continue
        if m == 1:
            out[s] = np.float32(0.0)
            continue
        seg = np.empty(m, dtype=np.float64)
        acc = 0.0
        for i in range(m):
            v = float(scores[s + i])
            seg[i] = v
            acc += v
        mu = acc / float(m)
        var = 0.0
        for i in range(m):
            d = seg[i] - mu
            var += d * d
        sd = math.sqrt(var / float(m))

        s_seg = np.sort(seg)
        med = 0.5 * (s_seg[(m - 1) // 2] + s_seg[m // 2])
        q25_pos = 0.25 * float(m - 1)
        q75_pos = 0.75 * float(m - 1)
        lo25 = int(math.floor(q25_pos))
        hi25 = min(m - 1, lo25 + 1)
        w25 = q25_pos - float(lo25)
        q25 = s_seg[lo25] * (1.0 - w25) + s_seg[hi25] * w25

        lo75 = int(math.floor(q75_pos))
        hi75 = min(m - 1, lo75 + 1)
        w75 = q75_pos - float(lo75)
        q75 = s_seg[lo75] * (1.0 - w75) + s_seg[hi75] * w75

        iqr_std = (q75 - q25) / 1.3489795
        scale = iqr_std
        if scale < 0.25 * sd:
            scale = 0.25 * sd
        if scale < eps:
            for i in range(m):
                out[s + i] = np.float32(0.0)
        else:
            inv = 1.0 / scale
            for i in range(m):
                out[s + i] = np.float32((float(scores[s + i]) - med) * inv)


def per_feed_iqr(scores: np.ndarray, feed_indptr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Robust strictly-affine intra-feed `(x - median) / scale_iqr` normalization (NO Rank-Gauss)."""
    sc = np.asarray(scores, dtype=np.float32)
    indptr = np.asarray(feed_indptr, dtype=np.int64)
    out = np.empty(sc.shape[0], dtype=np.float32)
    _per_feed_iqr_nb(sc, indptr, float(eps), out)
    return out


@njit(parallel=True, cache=True)
def _per_feed_pct_nb(scores: np.ndarray, feed_indptr: np.ndarray, out: np.ndarray) -> None:
    n_feeds = len(feed_indptr) - 1
    for f in prange(n_feeds):
        s = int(feed_indptr[f])
        e = int(feed_indptr[f + 1])
        m = e - s
        if m <= 0:
            continue
        if m == 1:
            out[s] = np.float32(0.5)
            continue
        seg = scores[s:e]
        order = np.argsort(seg)
        denom = float(m - 1)
        i = 0
        while i < m:
            j = i + 1
            vi = seg[order[i]]
            while j < m and seg[order[j]] == vi:
                j += 1
            avg_pct = np.float32(0.5 * float(i + j - 1) / denom)
            for k in range(i, j):
                out[s + order[k]] = avg_pct
            i = j


def per_feed_pct(scores: np.ndarray, feed_indptr: np.ndarray) -> np.ndarray:
    """Tie-averaged intra-feed percentile feature in [0, 1] (ONLY for feature engineering, NEVER for blending)."""
    sc = np.asarray(scores, dtype=np.float32)
    indptr = np.asarray(feed_indptr, dtype=np.int64)
    out = np.empty(sc.shape[0], dtype=np.float32)
    _per_feed_pct_nb(sc, indptr, out)
    return out
