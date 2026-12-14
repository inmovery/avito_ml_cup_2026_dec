"""Волна 0: полный 5-блочный скрипт Data Forensics для поиска скрытой структуры в data/memmap/.

Покрывает все 5 направлений docs/tracks/w0_data_forensics.md:
1.1. Расшифровка динамики f1-f5 (корреляции, внутри-товарная динамика df/dt, квантование, дрейф, retrieval NDCG).
1.2. Монотонность item_id, user_id, feed_id во времени (по сплитам и по дням МСК) + retrieval NDCG item_id / rank / minus_day_max.
1.3. Пересечения и мостики train <-> val (early/late) <-> test по кандидатам И историям (включая каузальный тест холодных товаров).
1.4. Кросс-ленточная структура сессий (user_id с >= 2 лентами, интервалы dt, повторные показы exact item_id и cos > 0.95).
1.5. Аномалии временных меток (квантование ts, отсутствие hist_ts), распределение M, H, event_type, event_source по train/val_early/val_late/test.

Инварианты:
- Метки поздних 6 880 лент val НЕ открываются (только cand_target_early_only.npy).
- Все проверки на пересечения и структуру train/val/test строго без меток (label-free).
- Оценка retrieval NDCG выполняется только на ранних 7 543 лентах val через eval_ndcg.py.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    from src.eval_ndcg import ValMeta, assert_early_only, compute_feed_ndcg
except ImportError:
    from eval_ndcg import ValMeta, assert_early_only, compute_feed_ndcg


MSK = timezone(timedelta(hours=3))


def _safe_corr(x: np.ndarray, y: np.ndarray, max_n: int = 2_000_000) -> float:
    n = len(x)
    if n == 0:
        return float("nan")
    if n > max_n:
        step = max(1, n // max_n)
        x = x[::step]
        y = y[::step]
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xf) & np.isfinite(yf)
    if mask.sum() < 10:
        return float("nan")
    xf = xf[mask]
    yf = yf[mask]
    sx = xf.std()
    sy = yf.std()
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(np.corrcoef(xf, yf)[0, 1])


def _msk_day_int(ts: np.ndarray) -> np.ndarray:
    """Номер дня по МСК (UTC+3), integer YYYYMMDD или (ts + 10800) // 86400."""
    return (np.asarray(ts, dtype=np.int64) + 10800) // 86400


def _day_num_to_str(day_num: int) -> str:
    dt = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(days=int(day_num))
    return dt.strftime("%Y-%m-%d")


def _quantiles_summary(x: np.ndarray, max_n: int = 2_000_000) -> Dict[str, float]:
    n = len(x)
    if n == 0:
        return {}
    if n > max_n:
        x = x[:: max(1, n // max_n)]
    xf = np.asarray(x, dtype=np.float64)
    fin = xf[np.isfinite(xf)]
    qs = np.quantile(fin, [0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99])
    return {
        "mean": float(np.mean(fin)),
        "std": float(np.std(fin)),
        "min": float(np.min(fin)),
        "p01": float(qs[0]),
        "p10": float(qs[1]),
        "p25": float(qs[2]),
        "p50": float(qs[3]),
        "p75": float(qs[4]),
        "p90": float(qs[5]),
        "p99": float(qs[6]),
        "max": float(np.max(fin)),
        "zero_frac": float(np.mean(fin == 0.0)),
        "neg1_frac": float(np.mean(np.abs(fin + 1.0) < 1e-3)),
        "nan_inf_frac": float(1.0 - len(fin) / len(xf)),
        "sample_n_unique": int(len(np.unique(fin[:200_000]))),
    }


def _load_early_val_meta(memmap_dir: Path) -> ValMeta:
    val_dir = memmap_dir / "val"
    meta_npz = np.load(memmap_dir / "val_meta.npz")
    meta = ValMeta(
        feed_indptr=np.load(val_dir / "feed_indptr.npy", mmap_mode="r"),
        item_id=np.load(val_dir / "cand_item_id.npy", mmap_mode="r"),
        target=np.load(val_dir / "cand_target_early_only.npy", mmap_mode="r"),
        early_mask=meta_npz["early_mask"],
        is_w4=meta_npz["is_w4"],
        is_w4_clean=meta_npz["is_w4_clean"],
        d36_fold=meta_npz["d36_fold"],
    )
    assert_early_only(meta)
    return meta


def analyze_f1_f5(memmap_dir: Path) -> Dict[str, object]:
    """Блок 1.1: динамика f1-f5 (корреляции, дрейф по сплитам, df/dt внутри item_id, retrieval NDCG)."""
    out: Dict[str, object] = {}
    tr_dir = memmap_dir / "train"
    f15 = np.load(tr_dir / "cand_f1_f5.npy", mmap_mode="r")
    pos = np.load(tr_dir / "cand_pos.npy", mmap_mode="r")
    feed_ts = np.load(tr_dir / "feed_ts.npy", mmap_mode="r")
    feed_indptr = np.load(tr_dir / "feed_indptr.npy", mmap_mode="r")
    hist_indptr = np.load(tr_dir / "hist_indptr.npy", mmap_mode="r")
    cand_item = np.load(tr_dir / "cand_item_id.npy", mmap_mode="r")

    feed_len = np.diff(feed_indptr)
    hist_len = np.diff(hist_indptr)

    # Sample evenly across feeds to avoid loading 246M repeats into RAM
    stride = max(1, len(feed_ts) // 40_000)
    sampled_feeds = np.arange(0, len(feed_ts), stride)
    s_ts_list, s_fl_list, s_hl_list, s_pos_list, s_f_list = [], [], [], [], []
    for f in sampled_feeds:
        s, e = int(feed_indptr[f]), int(feed_indptr[f + 1])
        m = e - s
        s_ts_list.append(np.full(m, feed_ts[f], dtype=np.int64))
        s_fl_list.append(np.full(m, feed_len[f], dtype=np.int32))
        s_hl_list.append(np.full(m, hist_len[f], dtype=np.int32))
        s_pos_list.append(np.asarray(pos[s:e]))
        s_f_list.append(np.asarray(f15[s:e], dtype=np.float32))

    row_ts = np.concatenate(s_ts_list)
    row_fl = np.concatenate(s_fl_list)
    row_hl = np.concatenate(s_hl_list)
    row_pos = np.concatenate(s_pos_list)
    row_f = np.concatenate(s_f_list, axis=0)

    tr_corr = {}
    for j in range(5):
        col = row_f[:, j]
        tr_corr[f"f{j + 1}"] = {
            "corr_ts": _safe_corr(col, row_ts),
            "corr_pos": _safe_corr(col, row_pos),
            "corr_feed_len": _safe_corr(col, row_fl),
            "corr_hist_len": _safe_corr(col, row_hl),
        }
    out["train_correlations"] = tr_corr

    # Per-split distributions (train, val_early, val_late, test)
    dist_by_split: Dict[str, object] = {}
    dist_by_split["train"] = {f"f{j + 1}": _quantiles_summary(row_f[:, j]) for j in range(5)}

    meta_npz = np.load(memmap_dir / "val_meta.npz")
    val_indptr = np.load(memmap_dir / "val" / "feed_indptr.npy", mmap_mode="r")
    val_f15 = np.load(memmap_dir / "val" / "cand_f1_f5.npy", mmap_mode="r")
    val_early_rows = np.repeat(meta_npz["early_mask"], np.diff(val_indptr))
    dist_by_split["val_early"] = {f"f{j + 1}": _quantiles_summary(val_f15[val_early_rows, j]) for j in range(5)}
    dist_by_split["val_late"] = {f"f{j + 1}": _quantiles_summary(val_f15[~val_early_rows, j]) for j in range(5)}

    te_f15 = np.load(memmap_dir / "test" / "cand_f1_f5.npy", mmap_mode="r")
    dist_by_split["test"] = {f"f{j + 1}": _quantiles_summary(te_f15[:, j]) for j in range(5)}
    out["distributions_by_split"] = dist_by_split

    # Within-item temporal dynamics (df/dt and median_std) on a deterministic 4M-row contiguous prefix of train
    # Wait: parts are random-sharded across days, so taking first 50,000 feeds spans all 14 days!
    n_sample_feeds = min(60_000, len(feed_ts))
    c_end = int(feed_indptr[n_sample_feeds])
    sub_items = np.asarray(cand_item[:c_end])
    sub_ts = np.repeat(np.asarray(feed_ts[:n_sample_feeds]), np.diff(feed_indptr[: n_sample_feeds + 1]))
    sub_f = np.asarray(f15[:c_end], dtype=np.float32)

    order = np.lexsort((sub_ts, sub_items))
    sub_items = sub_items[order]
    sub_ts = sub_ts[order]
    sub_f = sub_f[order]

    # Adjacent pairs of same item_id with strictly positive dt
    same_item = sub_items[1:] == sub_items[:-1]
    dt = sub_ts[1:] - sub_ts[:-1]
    valid_pair = same_item & (dt > 0)
    dt_hours = dt[valid_pair].astype(np.float64) / 3600.0

    # Per-item std for items appearing >= 3 times
    uniq_it, idx_start, counts = np.unique(sub_items, return_index=True, return_counts=True)
    multi_mask = counts >= 3
    multi_starts = idx_start[multi_mask][:50_000]
    multi_counts = counts[multi_mask][:50_000]

    within_item = {"n_temporal_pairs": int(valid_pair.sum()), "n_multi_items_sampled": int(len(multi_starts))}
    for j in range(5):
        df = sub_f[1:, j][valid_pair] - sub_f[:-1, j][valid_pair]
        stds = np.array(
            [np.std(sub_f[s : s + c, j]) for s, c in zip(multi_starts, multi_counts)],
            dtype=np.float64,
        )
        within_item[f"f{j + 1}"] = {
            "median_within_item_std": float(np.median(stds)) if len(stds) > 0 else float("nan"),
            "mean_within_item_std": float(np.mean(stds)) if len(stds) > 0 else float("nan"),
            "frac_changed_on_repeat": float(np.mean(np.abs(df) > 1e-4)) if len(df) > 0 else float("nan"),
            "frac_increased_when_dt_gt_0": float(np.mean(df > 1e-4)) if len(df) > 0 else float("nan"),
            "frac_decreased_when_dt_gt_0": float(np.mean(df < -1e-4)) if len(df) > 0 else float("nan"),
            "mean_df": float(np.mean(df)) if len(df) > 0 else float("nan"),
            "median_df": float(np.median(df)) if len(df) > 0 else float("nan"),
            "corr_df_dt_hours": _safe_corr(df, dt_hours),
        }
    out["within_item_dynamics"] = within_item

    # Retrieval NDCG of raw f1..f5 (+ and -) on early val
    meta = _load_early_val_meta(memmap_dir)
    early = meta.early_mask
    w4c = early & meta.is_w4_clean
    f_ret = {}
    for j in range(5):
        sc = np.asarray(val_f15[:, j], dtype=np.float32)
        nd_pos = compute_feed_ndcg(sc, meta.target, meta.item_id, meta.feed_indptr, early)
        nd_neg = compute_feed_ndcg(-sc, meta.target, meta.item_id, meta.feed_indptr, early)
        f_ret[f"f{j + 1}"] = {
            "desc_W1": float(np.mean(nd_pos[early])),
            "asc_W1": float(np.mean(nd_neg[early])),
            "desc_W4_clean": float(np.mean(nd_pos[w4c])),
            "asc_W4_clean": float(np.mean(nd_neg[w4c])),
        }
    out["early_val_retrieval_ndcg"] = f_ret
    return out


def analyze_id_monotonicity(memmap_dir: Path) -> Dict[str, object]:
    """Блок 1.2: монотонность item_id, user_id, feed_id по сплитам и дням МСК + retrieval NDCG."""
    out: Dict[str, object] = {"by_split": {}, "daily_item_id_msk": []}

    for split in ("train", "val", "test"):
        sp_dir = memmap_dir / split
        feed_ts = np.asarray(np.load(sp_dir / "feed_ts.npy", mmap_mode="r"))
        feed_id = np.asarray(np.load(sp_dir / "feed_id.npy", mmap_mode="r"))
        user_id = np.asarray(np.load(sp_dir / "user_id.npy", mmap_mode="r"))
        feed_indptr = np.load(sp_dir / "feed_indptr.npy", mmap_mode="r")
        cand_item = np.load(sp_dir / "cand_item_id.npy", mmap_mode="r")

        # Subsample rows for fast correlation on train
        stride = max(1, len(feed_ts) // 50_000)
        f_idx = np.arange(0, len(feed_ts), stride)
        it_sample = np.concatenate([np.asarray(cand_item[feed_indptr[f] : feed_indptr[f + 1]]) for f in f_idx])
        ts_sample = np.concatenate(
            [np.full(int(feed_indptr[f + 1] - feed_indptr[f]), feed_ts[f], dtype=np.int64) for f in f_idx]
        )

        out["by_split"][split] = {
            "n_feeds": int(len(feed_ts)),
            "n_rows": int(len(cand_item)),
            "feed_id_min": int(feed_id.min()),
            "feed_id_max": int(feed_id.max()),
            "corr_feed_id_ts": _safe_corr(feed_id, feed_ts),
            "user_id_min": int(user_id.min()),
            "user_id_max": int(user_id.max()),
            "corr_user_id_ts": _safe_corr(user_id, feed_ts),
            "item_id_min": int(np.min(cand_item)),
            "item_id_median": float(np.median(it_sample)),
            "item_id_p95": float(np.quantile(it_sample, 0.95)),
            "item_id_max": int(np.max(cand_item)),
            "corr_item_id_ts": _safe_corr(it_sample, ts_sample),
        }

        # Daily MSK progression of item_id
        days = _msk_day_int(ts_sample)
        for d in np.unique(days):
            m = days == d
            if int(m.sum()) < 50:
                continue
            vals = it_sample[m]
            out["daily_item_id_msk"].append(
                {
                    "split": split,
                    "day_msk": _day_num_to_str(int(d)),
                    "sample_rows": int(m.sum()),
                    "item_id_median": float(np.median(vals)),
                    "item_id_p95": float(np.quantile(vals, 0.95)),
                    "item_id_max": int(np.max(vals)),
                }
            )

    # Retrieval NDCG on early val: raw item_id, item_id_rank_in_feed, item_id_minus_day_max
    meta = _load_early_val_meta(memmap_dir)
    val_dir = memmap_dir / "val"
    val_ts = np.asarray(np.load(val_dir / "feed_ts.npy", mmap_mode="r"))
    val_indptr = meta.feed_indptr
    val_items = np.asarray(meta.item_id, dtype=np.float64)
    early = meta.early_mask
    w4c = early & meta.is_w4_clean

    # item_id_rank_in_feed (percentile 0..1 within feed)
    rank_in_feed = np.zeros(len(val_items), dtype=np.float32)
    for f in np.flatnonzero(early):
        s, e = int(val_indptr[f]), int(val_indptr[f + 1])
        seg = val_items[s:e]
        order = np.argsort(seg)
        ranks = np.empty(len(seg), dtype=np.float32)
        ranks[order] = np.arange(len(seg), dtype=np.float32) / max(1, len(seg) - 1)
        rank_in_feed[s:e] = ranks

    # item_id_minus_day_max (computed per MSK day on early val, label-free)
    val_days = _msk_day_int(val_ts)
    row_days = np.repeat(val_days, np.diff(val_indptr))
    day_max_map = {}
    for d in np.unique(val_days[early]):
        m = row_days == d
        day_max_map[int(d)] = float(np.max(val_items[m]))
    minus_day_max = np.zeros(len(val_items), dtype=np.float32)
    for d, dmax in day_max_map.items():
        m = row_days == d
        minus_day_max[m] = (val_items[m] - dmax).astype(np.float32)

    raw_sc = val_items.astype(np.float32)
    ret: Dict[str, object] = {}
    for name, sc in (
        ("item_id_desc", raw_sc),
        ("item_id_asc", -raw_sc),
        ("item_id_rank_in_feed_desc", rank_in_feed),
        ("item_id_rank_in_feed_asc", -rank_in_feed),
        ("item_id_minus_day_max_desc", minus_day_max),
        ("item_id_minus_day_max_asc", -minus_day_max),
    ):
        nd = compute_feed_ndcg(sc, meta.target, meta.item_id, meta.feed_indptr, early)
        ret[name] = {
            "W1": float(np.mean(nd[early])),
            "W4": float(np.mean(nd[early & meta.is_w4])),
            "W4_clean": float(np.mean(nd[w4c])),
        }
    out["early_val_retrieval_ndcg"] = ret
    return out


def analyze_overlaps_and_bridges(memmap_dir: Path) -> Dict[str, object]:
    """Блок 1.3: label-free пересечения train <-> val (early/late) <-> test по кандидатам и историям."""
    tr_dir = memmap_dir / "train"
    val_dir = memmap_dir / "val"
    te_dir = memmap_dir / "test"
    meta_npz = np.load(memmap_dir / "val_meta.npz")
    val_early_mask = meta_npz["early_mask"]

    # Unique train sets (chunked for hist to stay low-RAM; exclude user_id == 0 anonymous placeholder)
    tr_u_raw = np.unique(np.load(tr_dir / "user_id.npy", mmap_mode="r"))
    tr_u = tr_u_raw[tr_u_raw > 0]
    tr_cand_i = np.unique(np.load(tr_dir / "cand_item_id.npy", mmap_mode="r"))
    tr_hist = np.load(tr_dir / "hist_item_id.npy", mmap_mode="r")
    h_chunks = [np.unique(tr_hist[s : s + 60_000_000]) for s in range(0, len(tr_hist), 60_000_000)]
    tr_hist_i = np.unique(np.concatenate(h_chunks))
    del h_chunks
    tr_all_i = np.union1d(tr_cand_i, tr_hist_i)

    # Val sets (early, late, all; cands and hist; real users user_id > 0)
    val_u = np.asarray(np.load(val_dir / "user_id.npy", mmap_mode="r"))
    val_u_early = np.unique(val_u[val_early_mask & (val_u > 0)])
    val_u_late = np.unique(val_u[(~val_early_mask) & (val_u > 0)])
    val_u_all = np.unique(val_u[val_u > 0])

    val_c_indptr = np.load(val_dir / "feed_indptr.npy", mmap_mode="r")
    val_h_indptr = np.load(val_dir / "hist_indptr.npy", mmap_mode="r")
    val_cand_i_arr = np.asarray(np.load(val_dir / "cand_item_id.npy", mmap_mode="r"))
    val_hist_i_arr = np.asarray(np.load(val_dir / "hist_item_id.npy", mmap_mode="r"))
    val_c_early_rows = np.repeat(val_early_mask, np.diff(val_c_indptr))
    val_h_early_rows = np.repeat(val_early_mask, np.diff(val_h_indptr))

    val_cand_u = np.unique(val_cand_i_arr)
    val_hist_u = np.unique(val_hist_i_arr)
    val_all_u = np.union1d(val_cand_u, val_hist_u)
    val_early_all_u = np.union1d(np.unique(val_cand_i_arr[val_c_early_rows]), np.unique(val_hist_i_arr[val_h_early_rows]))

    # Test sets (real users user_id > 0)
    te_u_arr = np.asarray(np.load(te_dir / "user_id.npy", mmap_mode="r"))
    te_u = np.unique(te_u_arr[te_u_arr > 0])
    te_ts = np.asarray(np.load(te_dir / "feed_ts.npy", mmap_mode="r"))
    te_c_indptr = np.load(te_dir / "feed_indptr.npy", mmap_mode="r")
    te_h_indptr = np.load(te_dir / "hist_indptr.npy", mmap_mode="r")
    te_cand_i_arr = np.asarray(np.load(te_dir / "cand_item_id.npy", mmap_mode="r"))
    te_hist_i_arr = np.asarray(np.load(te_dir / "hist_item_id.npy", mmap_mode="r"))
    te_cand_u = np.unique(te_cand_i_arr)
    te_hist_u = np.unique(te_hist_i_arr)

    # Row-level cold shares on test & val_early
    te_row_in_tr_cands = np.isin(te_cand_i_arr, tr_cand_i)
    te_row_in_tr_all = np.isin(te_cand_i_arr, tr_all_i)
    te_cold_rows_mask = ~te_row_in_tr_cands
    te_cold_all_rows_mask = ~te_row_in_tr_all

    # Strictly causal earlier-test bridge for cold test candidate rows (t_source < t_feed)
    te_row_ts = np.repeat(te_ts, np.diff(te_c_indptr))
    te_hist_ts = np.repeat(te_ts, np.diff(te_h_indptr))

    # Earliest timestamp each item appears in test cands / test hist
    def _first_seen_map(items: np.ndarray, ts_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        order = np.lexsort((ts_arr, items))
        it_s = items[order]
        ts_s = ts_arr[order]
        first_idx = np.r_[0, np.flatnonzero(it_s[1:] != it_s[:-1]) + 1]
        return it_s[first_idx], ts_s[first_idx]

    te_c_first_it, te_c_first_ts = _first_seen_map(te_cand_i_arr, te_row_ts)
    te_h_first_it, te_h_first_ts = _first_seen_map(te_hist_i_arr, te_hist_ts)

    def _seen_strictly_earlier(query_it: np.ndarray, query_ts: np.ndarray, f_it: np.ndarray, f_ts: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(f_it, query_it)
        in_bounds = idx < len(f_it)
        safe_idx = np.where(in_bounds, idx, 0)
        matched = in_bounds & (f_it[safe_idx] == query_it)
        return matched & (f_ts[safe_idx] < query_ts)

    cold_te_it = te_cand_i_arr[te_cold_rows_mask]
    cold_te_ts = te_row_ts[te_cold_rows_mask]
    cold_te_in_val_cands = np.isin(cold_te_it, val_cand_u)
    cold_te_in_val_hist = np.isin(cold_te_it, val_hist_u)
    cold_te_in_earlier_te_cands = _seen_strictly_earlier(cold_te_it, cold_te_ts, te_c_first_it, te_c_first_ts)
    cold_te_in_earlier_te_hist = _seen_strictly_earlier(cold_te_it, cold_te_ts, te_h_first_it, te_h_first_ts)
    cold_te_in_any_fresh_causal = (
        cold_te_in_val_cands | cold_te_in_val_hist | cold_te_in_earlier_te_cands | cold_te_in_earlier_te_hist
    )

    # Same causal bridge check for early val cold candidates (t_source < t_feed inside val_early)
    val_ts = np.asarray(np.load(val_dir / "feed_ts.npy", mmap_mode="r"))
    ve_cand_it = val_cand_i_arr[val_c_early_rows]
    ve_cand_ts = np.repeat(val_ts, np.diff(val_c_indptr))[val_c_early_rows]
    ve_hist_it = val_hist_i_arr[val_h_early_rows]
    ve_hist_ts = np.repeat(val_ts, np.diff(val_h_indptr))[val_h_early_rows]
    ve_cold_mask = ~np.isin(ve_cand_it, tr_cand_i)
    ve_c_first_it, ve_c_first_ts = _first_seen_map(ve_cand_it, ve_cand_ts)
    ve_h_first_it, ve_h_first_ts = _first_seen_map(ve_hist_it, ve_hist_ts)
    ve_cold_it = ve_cand_it[ve_cold_mask]
    ve_cold_ts = ve_cand_ts[ve_cold_mask]
    ve_cold_in_earlier_c = _seen_strictly_earlier(ve_cold_it, ve_cold_ts, ve_c_first_it, ve_c_first_ts)
    ve_cold_in_earlier_h = _seen_strictly_earlier(ve_cold_it, ve_cold_ts, ve_h_first_it, ve_h_first_ts)

    # Unique-level cold test stats
    te_cold_u = te_cand_u[~np.isin(te_cand_u, tr_cand_i)]

    return {
        "counts": {
            "train_unique_users": int(len(tr_u)),
            "train_unique_cand_items": int(len(tr_cand_i)),
            "train_unique_hist_items": int(len(tr_hist_i)),
            "train_unique_all_items": int(len(tr_all_i)),
            "val_unique_users": int(len(val_u_all)),
            "val_unique_cand_items": int(len(val_cand_u)),
            "val_unique_hist_items": int(len(val_hist_u)),
            "test_unique_users": int(len(te_u)),
            "test_unique_cand_items": int(len(te_cand_u)),
            "test_unique_hist_items": int(len(te_hist_u)),
        },
        "user_overlaps": {
            "val_early_users_in_train": float(np.isin(val_u_early, tr_u).mean()),
            "val_late_users_in_train": float(np.isin(val_u_late, tr_u).mean()),
            "val_all_users_in_train": float(np.isin(val_u_all, tr_u).mean()),
            "test_users_in_train": float(np.isin(te_u, tr_u).mean()),
            "test_users_in_val_early": float(np.isin(te_u, val_u_early).mean()),
            "test_users_in_val_late": float(np.isin(te_u, val_u_late).mean()),
            "test_users_in_val_all": float(np.isin(te_u, val_u_all).mean()),
        },
        "item_overlaps_unique": {
            "val_cands_in_train_cands": float(np.isin(val_cand_u, tr_cand_i).mean()),
            "val_cands_in_train_all": float(np.isin(val_cand_u, tr_all_i).mean()),
            "test_cands_in_train_cands": float(np.isin(te_cand_u, tr_cand_i).mean()),
            "test_cands_in_train_all": float(np.isin(te_cand_u, tr_all_i).mean()),
            "test_cold_unique_in_val_cands": float(np.isin(te_cold_u, val_cand_u).mean()),
            "test_cold_unique_in_val_hist": float(np.isin(te_cold_u, val_hist_u).mean()),
            "test_cold_unique_in_val_all": float(np.isin(te_cold_u, val_all_u).mean()),
            "test_cold_unique_in_val_early_all": float(np.isin(te_cold_u, val_early_all_u).mean()),
        },
        "cold_bridges_row_level_causal": {
            "test_cold_row_share_vs_train_cands": float(te_cold_rows_mask.mean()),
            "test_cold_row_share_vs_train_all": float(te_cold_all_rows_mask.mean()),
            "test_cold_rows_in_val_cands": float(cold_te_in_val_cands.mean()),
            "test_cold_rows_in_val_hist": float(cold_te_in_val_hist.mean()),
            "test_cold_rows_in_earlier_test_cands": float(cold_te_in_earlier_te_cands.mean()),
            "test_cold_rows_in_earlier_test_hist": float(cold_te_in_earlier_te_hist.mean()),
            "test_cold_rows_in_any_fresh_causal_source": float(cold_te_in_any_fresh_causal.mean()),
            "val_early_cold_row_share_vs_train_cands": float(ve_cold_mask.mean()),
            "val_early_cold_rows_in_earlier_val_cands": float(ve_cold_in_earlier_c.mean()),
            "val_early_cold_rows_in_earlier_val_hist": float(ve_cold_in_earlier_h.mean()),
            "val_early_cold_rows_in_any_earlier_val": float((ve_cold_in_earlier_c | ve_cold_in_earlier_h).mean()),
        },
    }


def analyze_cross_feed_sessions(memmap_dir: Path) -> Dict[str, object]:
    """Блок 1.4: кросс-ленточная структура сессий строго для user_id > 0 (user_id == 0 учитывается отдельно)."""
    out: Dict[str, object] = {}

    for split in ("train", "val", "test"):
        sp_dir = memmap_dir / split
        uid = np.asarray(np.load(sp_dir / "user_id.npy", mmap_mode="r"))
        ts = np.asarray(np.load(sp_dir / "feed_ts.npy", mmap_mode="r"))
        indptr = np.load(sp_dir / "feed_indptr.npy", mmap_mode="r")
        cand_item = np.load(sp_dir / "cand_item_id.npy", mmap_mode="r")
        cand_eidx = np.load(sp_dir / "cand_emb_idx.npy", mmap_mode="r")

        n_feeds = len(uid)
        anon_mask = uid == 0
        n_anon_feeds = int(anon_mask.sum())
        nz_idx = np.flatnonzero(~anon_mask)
        uid_nz = uid[nz_idx]
        ts_nz = ts[nz_idx]

        uniq_u, counts_u = np.unique(uid_nz, return_counts=True)

        # Sort real-user feeds (user_id > 0) by (user_id, feed_ts)
        order_rel = np.lexsort((ts_nz, uid_nz))
        order = nz_idx[order_rel]
        u_s = uid[order]
        ts_s = ts[order]
        same_u = u_s[1:] == u_s[:-1]
        dts = ts_s[1:][same_u] - ts_s[:-1][same_u]

        dt_stats = {}
        if len(dts) > 0:
            qs = np.quantile(dts, [0.10, 0.25, 0.50, 0.75, 0.90])
            dt_stats = {
                "n_consecutive_pairs": int(len(dts)),
                "frac_dt_eq_0": float(np.mean(dts == 0)),
                "frac_dt_le_10m": float(np.mean(dts <= 600)),
                "frac_dt_le_1h": float(np.mean(dts <= 3600)),
                "frac_dt_le_6h": float(np.mean(dts <= 21600)),
                "frac_dt_le_24h": float(np.mean(dts <= 86400)),
                "frac_dt_le_72h": float(np.mean(dts <= 259200)),
                "p10_sec": float(qs[0]),
                "p25_sec": float(qs[1]),
                "median_sec": float(qs[2]),
                "p75_sec": float(qs[3]),
                "p90_sec": float(qs[4]),
            }

        # Exact item_id repeat and near-duplicate (cos > 0.95) in strictly previous feed (t_prev < t_feed, user_id > 0)
        pair_indices = np.flatnonzero(same_u & ((ts_s[1:] - ts_s[:-1]) > 0))
        max_pairs = len(pair_indices) if split in ("val", "test") else min(10_000, len(pair_indices))
        if len(pair_indices) > max_pairs:
            step = max(1, len(pair_indices) // max_pairs)
            pair_indices = pair_indices[::step][:max_pairs]

        item_emb = np.load(sp_dir / "item_emb_fp16.npy", mmap_mode="r") if split in ("val", "test") else None

        tot_cands = 0
        exact_rep = 0
        exact_rep_24h = 0
        tot_cands_24h = 0
        neardup_rep = 0
        neardup_tot = 0
        feeds_with_any_exact_rep = 0

        for pidx in pair_indices:
            f_prev = int(order[pidx])
            f_curr = int(order[pidx + 1])
            dt_pair = int(ts[f_curr] - ts[f_prev])

            p_s, p_e = int(indptr[f_prev]), int(indptr[f_prev + 1])
            c_s, c_e = int(indptr[f_curr]), int(indptr[f_curr + 1])
            prev_it = np.asarray(cand_item[p_s:p_e])
            curr_it = np.asarray(cand_item[c_s:c_e])

            in_prev = np.isin(curr_it, prev_it)
            n_cur = len(curr_it)
            n_ex = int(in_prev.sum())
            tot_cands += n_cur
            exact_rep += n_ex
            if n_ex > 0:
                feeds_with_any_exact_rep += 1
            if dt_pair <= 86400:
                tot_cands_24h += n_cur
                exact_rep_24h += n_ex

            if item_emb is not None:
                p_ei = np.asarray(cand_eidx[p_s:p_e])
                c_ei = np.asarray(cand_eidx[c_s:c_e])
                p_valid = p_ei >= 0
                c_valid = c_ei >= 0
                if p_valid.any() and c_valid.any():
                    pv = np.asarray(item_emb[p_ei[p_valid]], dtype=np.float32)
                    cv = np.asarray(item_emb[c_ei[c_valid]], dtype=np.float32)
                    sims = cv @ pv.T
                    max_sim = sims.max(axis=1)
                    neardup_rep += int((max_sim > 0.95).sum())
                    neardup_tot += int(c_valid.sum())

        out[split] = {
            "n_feeds": int(n_feeds),
            "anon_user_id_0_feeds": n_anon_feeds,
            "anon_user_id_0_share": float(n_anon_feeds / max(1, n_feeds)),
            "n_unique_nonzero_users": int(len(uniq_u)),
            "feeds_per_nonzero_user_dist": {
                "eq_1": int(np.sum(counts_u == 1)),
                "eq_2": int(np.sum(counts_u == 2)),
                "3_to_5": int(np.sum((counts_u >= 3) & (counts_u <= 5))),
                "ge_6": int(np.sum(counts_u >= 6)),
                "max_feeds_per_user": int(np.max(counts_u)) if len(counts_u) > 0 else 0,
            },
            "share_nonzero_users_ge2_feeds": float(np.mean(counts_u >= 2)) if len(counts_u) > 0 else 0.0,
            "share_all_feeds_from_repeat_nonzero_users": float(np.sum(counts_u[counts_u >= 2]) / max(1, n_feeds)),
            "inter_feed_dt_nonzero_users": dt_stats,
            "prev_feed_repetition_nonzero_users": {
                "pairs_checked": int(len(pair_indices)),
                "share_repeat_feeds_with_any_exact_item": float(feeds_with_any_exact_rep / max(1, len(pair_indices))),
                "cand_exact_repeat_share_all_dt": float(exact_rep / max(1, tot_cands)),
                "cand_exact_repeat_share_24h": float(exact_rep_24h / max(1, tot_cands_24h)),
                "cand_cos_gt_095_share_incl_exact": (
                    float(neardup_rep / max(1, neardup_tot)) if item_emb is not None else None
                ),
            },
        }
    return out


def analyze_timestamps_and_lengths(memmap_dir: Path) -> Dict[str, object]:
    """Блок 1.5: аномалии временных меток, распределения M и H, коды событий по train/val_early/val_late/test."""
    meta_npz = np.load(memmap_dir / "val_meta.npz")
    val_early = meta_npz["early_mask"]

    def _mh_summary(m: np.ndarray, h: np.ndarray, ts: np.ndarray) -> Dict[str, object]:
        mq = np.quantile(m, [0.10, 0.25, 0.50, 0.75, 0.90, 0.99])
        hq = np.quantile(h, [0.10, 0.25, 0.50, 0.75, 0.90, 0.99])
        return {
            "n_feeds": int(len(m)),
            "ts_mod_128_zero_share": float(np.mean((ts % 128) == 0)),
            "M": {
                "mean": float(np.mean(m)),
                "std": float(np.std(m)),
                "min": int(np.min(m)),
                "p10": float(mq[0]),
                "p25": float(mq[1]),
                "p50": float(mq[2]),
                "p75": float(mq[3]),
                "p90": float(mq[4]),
                "p99": float(mq[5]),
                "max": int(np.max(m)),
                "share_gt_150": float(np.mean(m > 150)),
            },
            "H": {
                "mean": float(np.mean(h)),
                "std": float(np.std(h)),
                "min": int(np.min(h)),
                "p10": float(hq[0]),
                "p25": float(hq[1]),
                "p50": float(hq[2]),
                "p75": float(hq[3]),
                "p90": float(hq[4]),
                "p99": float(hq[5]),
                "max": int(np.max(h)),
                "share_eq_0": float(np.mean(h == 0)),
                "share_eq_256": float(np.mean(h == 256)),
            },
        }

    out: Dict[str, object] = {
        "history_timestamp_present_in_raw": False,
        "note": "Raw competition parquet has no history__timestamp column; history arrays are ordered newest-to-oldest (0..H-1).",
        "distributions": {},
        "history_codes": {},
    }

    for split in ("train", "val", "test"):
        sp_dir = memmap_dir / split
        ts = np.asarray(np.load(sp_dir / "feed_ts.npy", mmap_mode="r"))
        m = np.diff(np.load(sp_dir / "feed_indptr.npy", mmap_mode="r"))
        h = np.diff(np.load(sp_dir / "hist_indptr.npy", mmap_mode="r"))
        if split == "val":
            out["distributions"]["val_early"] = _mh_summary(m[val_early], h[val_early], ts[val_early])
            out["distributions"]["val_late"] = _mh_summary(m[~val_early], h[~val_early], ts[~val_early])
        else:
            out["distributions"][split] = _mh_summary(m, h, ts)

        # History event_type and source distributions (sampled on train)
        et = np.load(sp_dir / "hist_event_type.npy", mmap_mode="r")
        src = np.load(sp_dir / "hist_source.npy", mmap_mode="r")
        step = max(1, len(et) // 5_000_000)
        et_s = np.asarray(et[::step])
        src_s = np.asarray(src[::step])
        u_et, c_et = np.unique(et_s, return_counts=True)
        u_src, c_src = np.unique(src_s, return_counts=True)
        out["history_codes"][split] = {
            "event_type_shares": {str(int(k)): round(float(v / len(et_s)), 5) for k, v in zip(u_et, c_et)},
            "event_source_shares": {str(int(k)): round(float(v / len(src_s)), 5) for k, v in zip(u_src, c_src)},
        }

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 0 Data Forensics for avito_v2.")
    parser.add_argument("--memmap-dir", type=Path, default=Path("data/memmap"))
    parser.add_argument("--out-json", type=Path, default=Path("data/memmap/forensics_report.json"))
    args = parser.parse_args()

    os.environ["NUMPY_MADVISE_HUGEPAGE"] = "0"
    t0 = time.time()

    print("[Forensics 1/5] f1-f5 dynamics & early val retrieval...", flush=True)
    b1 = analyze_f1_f5(args.memmap_dir)
    print(f"  done ({time.time() - t0:.1f}s)", flush=True)

    t1 = time.time()
    print("[Forensics 2/5] ID monotonicity & item_id retrieval...", flush=True)
    b2 = analyze_id_monotonicity(args.memmap_dir)
    print(f"  done ({time.time() - t1:.1f}s)", flush=True)

    t2 = time.time()
    print("[Forensics 3/5] Overlaps & causal cold bridges...", flush=True)
    b3 = analyze_overlaps_and_bridges(args.memmap_dir)
    print(f"  done ({time.time() - t2:.1f}s)", flush=True)

    t3 = time.time()
    print("[Forensics 4/5] Cross-feed user sessions & repetitions...", flush=True)
    b4 = analyze_cross_feed_sessions(args.memmap_dir)
    print(f"  done ({time.time() - t3:.1f}s)", flush=True)

    t4 = time.time()
    print("[Forensics 5/5] Timestamps, M/H distributions & history codes...", flush=True)
    b5 = analyze_timestamps_and_lengths(args.memmap_dir)
    print(f"  done ({time.time() - t4:.1f}s)", flush=True)

    report = {
        "objective": "maximize_ndcg_unbounded",
        "late_labels_used": False,
        "elapsed_sec": round(time.time() - t0, 2),
        "block_1_1_f1_f5_dynamics": b1,
        "block_1_2_id_monotonicity": b2,
        "block_1_3_overlaps_and_bridges": b3,
        "block_1_4_cross_feed_sessions": b4,
        "block_1_5_timestamps_and_lengths": b5,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Data Forensics complete in {report['elapsed_sec']}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
