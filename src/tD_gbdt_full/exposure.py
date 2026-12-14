"""Clean exposure model e_hat(pos, M) and D-Init (log(e_hat)) for Track D (tD_gbdt_full).

Estimates smooth, monotonically non-increasing examination probability e_hat(pos, M)
strictly from train (`cand_pos`, `cand_target`, `M = feed_len`) across `(pos, M_bin)` buckets:
- Normalized so e_hat(0, M) == 1.0 for every M bucket.
- Monotonically non-increasing in `pos` via weighted Pool Adjacent Violators (PAV)
  isotonic regression + final cumulative minimum guard.
- Clipped to [min_e, 1.0] (default min_e = 1e-4).
- Provides D-Init `init_score = log(e_hat)` (float32) strictly for train GBDT training
  (`val` and `test` NEVER receive `init_score`).
- Also supports incremental day-by-day `fit_from_counts` for strictly causal
  exposure-adjusted CTR computation on train days < d.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import numpy as np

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


DEFAULT_M_BIN_EDGES: Tuple[int, ...] = (20, 40, 60, 80, 100, 130, 160, 200, 250)
DEFAULT_MIN_E: float = 1e-4
DEFAULT_PRIOR_STRENGTH: float = 50.0
DEFAULT_MAX_POS: int = 300


def _as_ndarray_view(arr: np.ndarray) -> np.ndarray:
    return arr.view(np.ndarray) if isinstance(arr, np.memmap) else arr


def m_to_bin_scalar(m: int, edges: np.ndarray) -> int:
    """Maps feed length M to bucket index in [0, len(edges)]."""
    b = 0
    n_edges = len(edges)
    while b < n_edges and m > edges[b]:
        b += 1
    return b


@njit(cache=True)
def _m_to_bin_nb(m: int, edges: np.ndarray) -> int:
    b = 0
    n_edges = edges.shape[0]
    while b < n_edges and m > edges[b]:
        b += 1
    return b


@njit(cache=True)
def _accumulate_counts_feeds_nb(
    feed_indices: np.ndarray,
    feed_indptr: np.ndarray,
    cand_pos: np.ndarray,
    cand_target: np.ndarray,
    m_bin_edges: np.ndarray,
    imp_counts: np.ndarray,
    clk_counts: np.ndarray,
) -> None:
    """Accumulates (M_bin, pos) impression and click counts for a list of feed indices."""
    max_pos_idx = imp_counts.shape[1] - 1
    n_f = feed_indices.shape[0]
    for i in range(n_f):
        f = feed_indices[i]
        s = feed_indptr[f]
        e = feed_indptr[f + 1]
        m = e - s
        if m <= 0:
            continue
        mb = _m_to_bin_nb(m, m_bin_edges)
        for r in range(s, e):
            p = int(cand_pos[r])
            if p < 0:
                p = 0
            elif p > max_pos_idx:
                p = max_pos_idx
            imp_counts[mb, p] += 1
            if cand_target[r] > 0:
                clk_counts[mb, p] += 1


@njit(parallel=True, cache=True)
def _accumulate_counts_all_nb(
    n_feeds: int,
    feed_indptr: np.ndarray,
    cand_pos: np.ndarray,
    cand_target: np.ndarray,
    m_bin_edges: np.ndarray,
    max_pos: int,
    n_chunks: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Parallel chunked accumulation over feeds [0, n_feeds) without race conditions."""
    n_bins = m_bin_edges.shape[0] + 1
    imp_partials = np.zeros((n_chunks, n_bins, max_pos), dtype=np.int64)
    clk_partials = np.zeros((n_chunks, n_bins, max_pos), dtype=np.int64)
    max_pos_idx = max_pos - 1

    for c in prange(n_chunks):
        f0 = (n_feeds * c) // n_chunks
        f1 = (n_feeds * (c + 1)) // n_chunks
        for f in range(f0, f1):
            s = feed_indptr[f]
            e = feed_indptr[f + 1]
            m = e - s
            if m <= 0:
                continue
            mb = _m_to_bin_nb(m, m_bin_edges)
            for r in range(s, e):
                p = int(cand_pos[r])
                if p < 0:
                    p = 0
                elif p > max_pos_idx:
                    p = max_pos_idx
                imp_partials[c, mb, p] += 1
                if cand_target[r] > 0:
                    clk_partials[c, mb, p] += 1

    imp = np.zeros((n_bins, max_pos), dtype=np.int64)
    clk = np.zeros((n_bins, max_pos), dtype=np.int64)
    for c in range(n_chunks):
        for b in range(n_bins):
            for p in range(max_pos):
                imp[b, p] += imp_partials[c, b, p]
                clk[b, p] += clk_partials[c, b, p]
    return imp, clk


@njit(parallel=True, cache=True)
def _predict_e_hat_nb(
    n_feeds: int,
    feed_indptr: np.ndarray,
    cand_pos: np.ndarray,
    m_bin_edges: np.ndarray,
    e_table: np.ndarray,
    out: np.ndarray,
    take_log: bool,
) -> None:
    """Writes e_hat or log(e_hat) in float32 for all candidate rows of feeds [0, n_feeds)."""
    max_pos_idx = e_table.shape[1] - 1
    for f in prange(n_feeds):
        s = feed_indptr[f]
        e = feed_indptr[f + 1]
        m = e - s
        if m <= 0:
            continue
        mb = _m_to_bin_nb(m, m_bin_edges)
        for r in range(s, e):
            p = int(cand_pos[r])
            if p < 0:
                p = 0
            elif p > max_pos_idx:
                p = max_pos_idx
            val = e_table[mb, p]
            if take_log:
                out[r] = np.float32(np.log(np.float64(val)))
            else:
                out[r] = val


def pav_non_increasing(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted Pool Adjacent Violators (PAV) for monotonically non-increasing regression.

    Finds the exact weighted least-squares projection onto y[0] >= y[1] >= ... >= y[n-1].
    Positions with zero weight are interpolated/forward-filled monotonically.
    """
    y = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    n = len(y)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    obs = np.flatnonzero(w > 0.0)
    if len(obs) == 0:
        return np.zeros(n, dtype=np.float64)

    # Stack entries: [sum_wy, sum_w, count]
    n_obs = len(obs)
    stk_wy = np.empty(n_obs, dtype=np.float64)
    stk_w = np.empty(n_obs, dtype=np.float64)
    stk_cnt = np.empty(n_obs, dtype=np.int64)
    top = 0

    for idx in obs:
        wy = y[idx] * w[idx]
        wi = w[idx]
        cnt = 1
        while top > 0 and (stk_wy[top - 1] / stk_w[top - 1]) < (wy / wi):
            top -= 1
            wy += stk_wy[top]
            wi += stk_w[top]
            cnt += stk_cnt[top]
        stk_wy[top] = wy
        stk_w[top] = wi
        stk_cnt[top] = cnt
        top += 1

    obs_fit = np.empty(n_obs, dtype=np.float64)
    pos = 0
    for k in range(top):
        mean_val = stk_wy[k] / stk_w[k]
        c = int(stk_cnt[k])
        obs_fit[pos : pos + c] = mean_val
        pos += c

    # Expand back to full length [0..n-1] preserving monotonicity
    out = np.empty(n, dtype=np.float64)
    first_obs = int(obs[0])
    out[:first_obs] = obs_fit[0]
    for k in range(n_obs - 1):
        p0 = int(obs[k])
        p1 = int(obs[k + 1])
        out[p0:p1] = obs_fit[k]
    out[int(obs[-1]) :] = obs_fit[-1]
    return np.minimum.accumulate(out)


def accumulate_exposure_counts_for_feeds(
    feed_indices: np.ndarray,
    feed_indptr: np.ndarray,
    cand_pos: np.ndarray,
    cand_target: np.ndarray,
    m_bin_edges: np.ndarray,
    imp_counts: np.ndarray,
    clk_counts: np.ndarray,
) -> None:
    """In-place accumulation of (M_bin, pos) impressions & clicks for given feed indices."""
    f_idx = np.ascontiguousarray(feed_indices, dtype=np.int64)
    if len(f_idx) == 0:
        return
    if HAS_NUMBA:
        _accumulate_counts_feeds_nb(
            f_idx,
            _as_ndarray_view(feed_indptr),
            _as_ndarray_view(cand_pos),
            _as_ndarray_view(cand_target),
            m_bin_edges,
            imp_counts,
            clk_counts,
        )
    else:
        max_pos_idx = imp_counts.shape[1] - 1
        for f in f_idx:
            s, e = int(feed_indptr[f]), int(feed_indptr[f + 1])
            m = e - s
            if m <= 0:
                continue
            mb = m_to_bin_scalar(m, m_bin_edges)
            pos_seg = np.clip(np.asarray(cand_pos[s:e], dtype=np.int64), 0, max_pos_idx)
            tgt_seg = (np.asarray(cand_target[s:e]) > 0).astype(np.int64)
            np.add.at(imp_counts[mb], pos_seg, 1)
            np.add.at(clk_counts[mb], pos_seg, tgt_seg)


@dataclass(frozen=True)
class ExposureModel:
    """Smooth monotonic examination probability model e_hat(pos, M)."""

    m_bin_edges: np.ndarray       # int32 [n_bins - 1]
    e_table: np.ndarray           # float32 [n_bins, max_pos], in [min_e, 1.0], e_table[:, 0] == 1.0
    global_e: np.ndarray          # float32 [max_pos], in [min_e, 1.0], global_e[0] == 1.0
    min_e: float = DEFAULT_MIN_E
    prior_strength: float = DEFAULT_PRIOR_STRENGTH
    total_impressions: int = 0
    total_clicks: int = 0

    @property
    def n_bins(self) -> int:
        return int(self.e_table.shape[0])

    @property
    def max_pos(self) -> int:
        return int(self.e_table.shape[1])

    @classmethod
    def fit_from_counts(
        cls,
        imp_counts: np.ndarray,
        clk_counts: np.ndarray,
        m_bin_edges: Sequence[int] = DEFAULT_M_BIN_EDGES,
        min_e: float = DEFAULT_MIN_E,
        prior_strength: float = DEFAULT_PRIOR_STRENGTH,
    ) -> "ExposureModel":
        """Fits smooth monotonic e_hat(pos, M) from (M_bin, pos) impression/click tables."""
        edges = np.asarray(m_bin_edges, dtype=np.int32)
        imp = np.asarray(imp_counts, dtype=np.float64)
        clk = np.asarray(clk_counts, dtype=np.float64)
        n_bins, max_pos = imp.shape
        if n_bins != len(edges) + 1:
            raise ValueError(f"imp_counts rows ({n_bins}) != len(m_bin_edges) + 1 ({len(edges) + 1})")

        tot_imp = int(np.sum(imp))
        tot_clk = int(np.sum(clk))

        # Degenerate empty/zero-click guard -> uniform examination 1.0
        if tot_imp == 0 or tot_clk == 0:
            ones_tbl = np.ones((n_bins, max_pos), dtype=np.float32)
            ones_glob = np.ones(max_pos, dtype=np.float32)
            return cls(
                m_bin_edges=edges,
                e_table=ones_tbl,
                global_e=ones_glob,
                min_e=float(min_e),
                prior_strength=float(prior_strength),
                total_impressions=tot_imp,
                total_clicks=tot_clk,
            )

        # 1. Global monotonic CTR curve across all M bins via weighted PAV
        g_imp = np.sum(imp, axis=0)
        g_clk = np.sum(clk, axis=0)
        g_raw = np.divide(g_clk, np.maximum(g_imp, 1.0))
        g_iso = pav_non_increasing(g_raw, g_imp)

        ref_g = max(float(g_iso[0]), 1e-12)
        g_e = np.clip(g_iso / ref_g, min_e, 1.0)
        g_e[0] = 1.0
        g_e = np.minimum.accumulate(g_e)
        g_e = np.clip(g_e, min_e, 1.0)
        g_e[0] = 1.0

        # 2. Per-M-bin monotonic curve with empirical-Bayes shrinkage toward global CTR curve
        e_table = np.empty((n_bins, max_pos), dtype=np.float64)
        prior_w = max(float(prior_strength), 1e-6)
        for b in range(n_bins):
            if np.sum(imp[b]) <= 0.0:
                e_table[b] = g_e
                continue
            w_b = imp[b] + prior_w
            c_b = clk[b] + prior_w * g_iso
            raw_b = c_b / w_b
            iso_b = pav_non_increasing(raw_b, w_b)
            ref_b = max(float(iso_b[0]), 1e-12)
            eb = iso_b / ref_b
            eb[0] = 1.0
            eb = np.minimum.accumulate(eb)
            eb = np.clip(eb, min_e, 1.0)
            eb[0] = 1.0
            e_table[b] = eb

        e_table_f32 = e_table.astype(np.float32)
        # Re-enforce monotonicity after float64 -> float32 rounding
        for b in range(n_bins):
            e_table_f32[b, 0] = np.float32(1.0)
            e_table_f32[b] = np.minimum.accumulate(e_table_f32[b])
            e_table_f32[b] = np.clip(e_table_f32[b], np.float32(min_e), np.float32(1.0))
            e_table_f32[b, 0] = np.float32(1.0)

        g_e_f32 = np.minimum.accumulate(g_e.astype(np.float32))
        g_e_f32 = np.clip(g_e_f32, np.float32(min_e), np.float32(1.0))
        g_e_f32[0] = np.float32(1.0)

        return cls(
            m_bin_edges=edges,
            e_table=e_table_f32,
            global_e=g_e_f32,
            min_e=float(min_e),
            prior_strength=float(prior_strength),
            total_impressions=tot_imp,
            total_clicks=tot_clk,
        )

    @classmethod
    def fit(
        cls,
        feed_indptr: np.ndarray,
        cand_pos: np.ndarray,
        cand_target: np.ndarray,
        n_feeds: Optional[int] = None,
        m_bin_edges: Sequence[int] = DEFAULT_M_BIN_EDGES,
        min_e: float = DEFAULT_MIN_E,
        prior_strength: float = DEFAULT_PRIOR_STRENGTH,
        max_pos: int = DEFAULT_MAX_POS,
    ) -> "ExposureModel":
        """Fits ExposureModel from scratch on train memmap arrays."""
        total_feeds = int(len(feed_indptr) - 1) if n_feeds is None else int(n_feeds)
        if total_feeds <= 0:
            raise ValueError("n_feeds must be > 0")
        n_rows = int(feed_indptr[total_feeds])
        edges = np.asarray(m_bin_edges, dtype=np.int32)

        # Ensure max_pos covers observed positions
        obs_max = int(np.max(cand_pos[:n_rows])) if n_rows > 0 else 0
        eff_max_pos = max(int(max_pos), obs_max + 1)

        if HAS_NUMBA:
            n_chunks = min(max(1, os.cpu_count() or 8), max(1, total_feeds))
            imp, clk = _accumulate_counts_all_nb(
                total_feeds,
                _as_ndarray_view(feed_indptr),
                _as_ndarray_view(cand_pos),
                _as_ndarray_view(cand_target),
                edges,
                eff_max_pos,
                n_chunks,
            )
        else:
            n_bins = len(edges) + 1
            imp = np.zeros((n_bins, eff_max_pos), dtype=np.int64)
            clk = np.zeros((n_bins, eff_max_pos), dtype=np.int64)
            feed_ids = np.arange(total_feeds, dtype=np.int64)
            accumulate_exposure_counts_for_feeds(
                feed_ids, feed_indptr, cand_pos, cand_target, edges, imp, clk
            )

        return cls.fit_from_counts(
            imp_counts=imp,
            clk_counts=clk,
            m_bin_edges=edges,
            min_e=min_e,
            prior_strength=prior_strength,
        )

    def lookup(self, pos: int, feed_len: int) -> float:
        """Scalar lookup of e_hat(pos, M)."""
        mb = m_to_bin_scalar(int(feed_len), self.m_bin_edges)
        p = max(0, min(int(pos), self.max_pos - 1))
        return float(self.e_table[mb, p])

    def predict_e_hat(
        self,
        feed_indptr: np.ndarray,
        cand_pos: np.ndarray,
        n_feeds: Optional[int] = None,
        out_path: Optional[Path] = None,
    ) -> np.ndarray:
        """Computes e_hat(pos, M) float32 for all candidate rows of feeds [0, n_feeds)."""
        return self._predict_array(feed_indptr, cand_pos, n_feeds=n_feeds, out_path=out_path, take_log=False)

    def compute_init_score(
        self,
        feed_indptr: np.ndarray,
        cand_pos: np.ndarray,
        n_feeds: Optional[int] = None,
        out_path: Optional[Path] = None,
    ) -> np.ndarray:
        """Computes D-Init `init_score = log(e_hat)` (float32) strictly for train."""
        return self._predict_array(feed_indptr, cand_pos, n_feeds=n_feeds, out_path=out_path, take_log=True)

    def _predict_array(
        self,
        feed_indptr: np.ndarray,
        cand_pos: np.ndarray,
        n_feeds: Optional[int],
        out_path: Optional[Path],
        take_log: bool,
    ) -> np.ndarray:
        total_feeds = int(len(feed_indptr) - 1) if n_feeds is None else int(n_feeds)
        n_rows = int(feed_indptr[total_feeds])
        if out_path is not None:
            out_path = Path(out_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(n_rows,))
        else:
            out = np.empty(n_rows, dtype=np.float32)

        if n_rows == 0:
            if out_path is not None:
                out.flush()
            return out

        if HAS_NUMBA:
            _predict_e_hat_nb(
                total_feeds,
                _as_ndarray_view(feed_indptr),
                _as_ndarray_view(cand_pos),
                self.m_bin_edges,
                self.e_table,
                _as_ndarray_view(out),
                take_log,
            )
        else:
            max_pos_idx = self.max_pos - 1
            for f in range(total_feeds):
                s, e = int(feed_indptr[f]), int(feed_indptr[f + 1])
                m = e - s
                if m <= 0:
                    continue
                mb = m_to_bin_scalar(m, self.m_bin_edges)
                pos_seg = np.clip(np.asarray(cand_pos[s:e], dtype=np.int64), 0, max_pos_idx)
                vals = self.e_table[mb, pos_seg]
                if take_log:
                    out[s:e] = np.log(vals.astype(np.float64)).astype(np.float32)
                else:
                    out[s:e] = vals

        if out_path is not None:
            out.flush()
        return out

    def summary(self) -> Dict[str, object]:
        """Compact diagnostic summary for logs and reports."""
        probe_positions = [p for p in (0, 1, 2, 5, 10, 20, 50, 100, 150, 200, 250) if p < self.max_pos]
        return {
            "n_m_bins": self.n_bins,
            "max_pos": self.max_pos,
            "m_bin_edges": [int(x) for x in self.m_bin_edges],
            "min_e": self.min_e,
            "prior_strength": self.prior_strength,
            "total_impressions": self.total_impressions,
            "total_clicks": self.total_clicks,
            "global_ctr": float(self.total_clicks / max(1, self.total_impressions)),
            "global_e_at_pos": {str(p): round(float(self.global_e[p]), 6) for p in probe_positions},
            "log_global_e_at_pos": {str(p): round(float(np.log(self.global_e[p])), 6) for p in probe_positions},
        }

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            m_bin_edges=self.m_bin_edges,
            e_table=self.e_table,
            global_e=self.global_e,
            min_e=np.array(self.min_e, dtype=np.float64),
            prior_strength=np.array(self.prior_strength, dtype=np.float64),
            total_impressions=np.array(self.total_impressions, dtype=np.int64),
            total_clicks=np.array(self.total_clicks, dtype=np.int64),
        )

    @classmethod
    def load(cls, path: Path) -> "ExposureModel":
        d = np.load(path)
        return cls(
            m_bin_edges=np.asarray(d["m_bin_edges"], dtype=np.int32),
            e_table=np.asarray(d["e_table"], dtype=np.float32),
            global_e=np.asarray(d["global_e"], dtype=np.float32),
            min_e=float(d["min_e"]),
            prior_strength=float(d["prior_strength"]),
            total_impressions=int(d["total_impressions"]),
            total_clicks=int(d["total_clicks"]),
        )
