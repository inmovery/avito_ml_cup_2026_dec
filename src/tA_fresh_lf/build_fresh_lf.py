"""Главный CLI-пайплайн Волны 1 · Трека A (`tA_fresh_lf`).

Собирает все 5 блоков строго безметочных (label-free) свежих признаков в float32:
- Блок 1: Каузальный аудит покрытия холодных кандидатов и сквозных повторов пользователей (`causal_audit.json`).
- Блок 2: Свежий граф историй X_hist_fresh + SVD-128 по дневным каузальным снимкам < d МСК (`fresh_graph.py`).
- Блок 3: Скользящие внутридневные окна 24ч / 72ч строго при t_source < t_feed + взаимодействия с f4/f5 (`intraday.py`).
- Блок 4: Кросс-ленточная усталость пользователя train -> val -> test строго при user_id > 0 и t_prev < t_feed (`fatigue.py`).
- Блок 5: Флаги is_anon_user, f2_is_zero и внутриленточные tie-safe feed_z / feed_pct.

Выходы:
- `<out-dir>/fresh_lf_{train,val,test}.npy` (float32, shape `[N_rows, 45]`, 0 NaN/Inf)
- `<out-dir>/causal_audit.json`
- `<out-dir>/manifest.json`
- `<out-dir>/eval_report.json` (только ранние 7 543 ленты val через `src/eval_ndcg.py`)
- `<log-path>` (Markdown-отчёт `docs/logs/tA_log.md`)

Инварианты:
- `cand_target` НИКОГДА не открывается при построении признаков.
- На этапе финальной оценки открывается ТОЛЬКО `val/cand_target_early_only.npy` с проверкой `assert_early_only`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import numpy as np
from numba import njit, prange

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    from src.tA_fresh_lf import (
        BLOCK5_SLICE,
        COVERAGE_FLAGS,
        F2_IS_ZERO_IDX,
        FEATURE_BLOCKS,
        FEATURE_INDEX,
        FEATURE_NAMES,
        FEED_NORM_SOURCE_FEATURES,
        FEED_NORM_SOURCE_INDICES,
        IS_ANON_USER_IDX,
        N_FEATURES,
        SPLIT_NAMES,
        SplitMemmap,
        as_raw_ndarray,
        load_split_memmap,
    )
    from src.tA_fresh_lf.fatigue import compute_cross_feed_fatigue
    from src.tA_fresh_lf.fresh_graph import compute_fresh_graph_svd
    from src.tA_fresh_lf.intraday import compute_intraday_and_audit
else:
    from . import (
        BLOCK5_SLICE,
        COVERAGE_FLAGS,
        F2_IS_ZERO_IDX,
        FEATURE_BLOCKS,
        FEATURE_INDEX,
        FEATURE_NAMES,
        FEED_NORM_SOURCE_FEATURES,
        FEED_NORM_SOURCE_INDICES,
        IS_ANON_USER_IDX,
        N_FEATURES,
        SPLIT_NAMES,
        SplitMemmap,
        as_raw_ndarray,
        load_split_memmap,
    )
    from .fatigue import compute_cross_feed_fatigue
    from .fresh_graph import compute_fresh_graph_svd
    from .intraday import compute_intraday_and_audit


def _import_eval_ndcg():
    """Импортирует src/eval_ndcg.py независимо от способа запуска (python -m или script)."""
    try:
        from src.eval_ndcg import (
            ValMeta,
            assert_early_only,
            evaluate_predictions,
        )

        return ValMeta, assert_early_only, evaluate_predictions
    except ImportError:
        src_root = str(Path(__file__).resolve().parent.parent)
        if src_root not in sys.path:
            sys.path.insert(0, src_root)
        from eval_ndcg import (
            ValMeta,
            assert_early_only,
            evaluate_predictions,
        )

        return ValMeta, assert_early_only, evaluate_predictions


@njit(parallel=True)
def _compute_block5_chunk_nb(
    f_start: np.int64,
    f_end: np.int64,
    feed_indptr: np.ndarray,
    user_id: np.ndarray,
    cand_f1_f5: np.ndarray,
    out_arr: np.ndarray,
    src_cols: np.ndarray,
    anon_col: np.int64,
    f2z_col: np.int64,
    norm_start_col: np.int64,
) -> None:
    """Блок 5: is_anon_user, f2_is_zero и tie-safe внутриленточные feed_z / feed_pct."""
    nf = f_end - f_start
    n_norm = src_cols.shape[0]
    for k in prange(nf):
        f = f_start + k
        s = feed_indptr[f]
        e = feed_indptr[f + 1]
        m = e - s
        if m <= 0:
            continue

        is_anon = np.float32(1.0) if user_id[f] == 0 else np.float32(0.0)
        for i in range(m):
            row = s + i
            out_arr[row, anon_col] = is_anon
            out_arr[row, f2z_col] = (
                np.float32(1.0) if cand_f1_f5[row, 1] == np.float32(0.0) else np.float32(0.0)
            )

        vals = np.empty(m, dtype=np.float32)
        for c_i in range(n_norm):
            scol = src_cols[c_i]
            zcol = norm_start_col + 2 * c_i
            pcol = norm_start_col + 2 * c_i + 1

            if m == 1:
                out_arr[s, zcol] = np.float32(0.0)
                out_arr[s, pcol] = np.float32(0.0)
                continue

            acc = np.float64(0.0)
            vmin = out_arr[s, scol]
            vmax = vmin
            for i in range(m):
                v = out_arr[s + i, scol]
                vals[i] = v
                acc += np.float64(v)
                if v < vmin:
                    vmin = v
                if v > vmax:
                    vmax = v

            if vmin == vmax:
                for i in range(m):
                    out_arr[s + i, zcol] = np.float32(0.0)
                    out_arr[s + i, pcol] = np.float32(0.0)
                continue

            mu = acc / float(m)
            var_acc = np.float64(0.0)
            for i in range(m):
                diff = np.float64(vals[i]) - mu
                var_acc += diff * diff
            sd = math.sqrt(var_acc / float(m))

            if sd < 1e-8:
                for i in range(m):
                    out_arr[s + i, zcol] = np.float32(0.0)
            else:
                inv_sd = 1.0 / sd
                for i in range(m):
                    out_arr[s + i, zcol] = np.float32((np.float64(vals[i]) - mu) * inv_sd)

            # Tie-safe midrank percentile in [0, 1] (позиционно инвариантно для ничьих!)
            order = np.argsort(vals)
            denom = float(m - 1)
            i0 = 0
            while i0 < m:
                v0 = vals[order[i0]]
                i1 = i0 + 1
                while i1 < m and vals[order[i1]] == v0:
                    i1 += 1
                avg_rank = 0.5 * float(i0 + i1 - 1)
                pct = np.float32(avg_rank / denom)
                for j in range(i0, i1):
                    out_arr[s + order[j], pcol] = pct
                i0 = i1


@njit
def _accum_stats_chunk_nb(
    arr: np.ndarray,
    r0: np.int64,
    r1: np.int64,
    sum_f64: np.ndarray,
    sum2_f64: np.ndarray,
    nz_cnt: np.ndarray,
    col_min: np.ndarray,
    col_max: np.ndarray,
) -> np.int64:
    """Потоковый подсчёт статистик и проверка 0 NaN/Inf на чанке строк."""
    d = arr.shape[1]
    bad = np.int64(0)
    for r in range(r0, r1):
        for c in range(d):
            v = arr[r, c]
            if not np.isfinite(v):
                bad += 1
            else:
                vf = np.float64(v)
                sum_f64[c] += vf
                sum2_f64[c] += vf * vf
                if v != np.float32(0.0):
                    nz_cnt[c] += 1
                if vf < col_min[c]:
                    col_min[c] = vf
                if vf > col_max[c]:
                    col_max[c] = vf
    return bad


def compute_block5_and_verify(
    splits: Tuple[SplitMemmap, SplitMemmap, SplitMemmap],
    outputs: Tuple[np.ndarray, np.ndarray, np.ndarray],
    feed_chunk_size: int = 50_000,
    stats_row_chunk: int = 1_000_000,
    verbose: bool = True,
) -> Dict[str, Dict[str, object]]:
    """Считает Блок 5 (флаги + feed_z/feed_pct), проверяет 0 NaN/Inf и собирает статистики."""
    t0 = time.time()
    src_cols = np.array(FEED_NORM_SOURCE_INDICES, dtype=np.int64)
    anon_col = np.int64(IS_ANON_USER_IDX)
    f2z_col = np.int64(F2_IS_ZERO_IDX)
    norm_start_col = np.int64(BLOCK5_SLICE[0] + 2)

    split_summaries: Dict[str, Dict[str, object]] = {}

    for sp, out_arr in zip(splits, outputs):
        t_sp = time.time()
        out_raw = as_raw_ndarray(out_arr)
        indptr_raw = as_raw_ndarray(sp.feed_indptr)
        uid_raw = as_raw_ndarray(sp.user_id)
        f15_raw = as_raw_ndarray(sp.cand_f1_f5)

        for f0 in range(0, sp.n_feeds, feed_chunk_size):
            f1 = min(f0 + feed_chunk_size, sp.n_feeds)
            _compute_block5_chunk_nb(
                np.int64(f0),
                np.int64(f1),
                indptr_raw,
                uid_raw,
                f15_raw,
                out_raw,
                src_cols,
                anon_col,
                f2z_col,
                norm_start_col,
            )

        if isinstance(out_arr, np.memmap):
            out_arr.flush()

        # Потоковая проверка 0 NaN/Inf и сбор статистик по всем 45 признакам
        sum_f64 = np.zeros(N_FEATURES, dtype=np.float64)
        sum2_f64 = np.zeros(N_FEATURES, dtype=np.float64)
        nz_cnt = np.zeros(N_FEATURES, dtype=np.int64)
        col_min = np.full(N_FEATURES, np.inf, dtype=np.float64)
        col_max = np.full(N_FEATURES, -np.inf, dtype=np.float64)
        nan_inf_count = 0

        for r0 in range(0, sp.n_cands, stats_row_chunk):
            r1 = min(r0 + stats_row_chunk, sp.n_cands)
            nan_inf_count += int(
                _accum_stats_chunk_nb(
                    out_raw,
                    np.int64(r0),
                    np.int64(r1),
                    sum_f64,
                    sum2_f64,
                    nz_cnt,
                    col_min,
                    col_max,
                )
            )

        if nan_inf_count != 0:
            raise RuntimeError(
                f"VIOLATION: Found {nan_inf_count} NaN/Inf values in fresh_lf_{sp.name}.npy!"
            )

        n_rows = sp.n_cands
        feat_stats: Dict[str, Dict[str, float]] = {}
        flag_rates: Dict[str, float] = {}
        for j, fname in enumerate(FEATURE_NAMES):
            if n_rows > 0:
                mu = float(sum_f64[j] / n_rows)
                var = max(0.0, float(sum2_f64[j] / n_rows) - mu * mu)
                sd = math.sqrt(var)
                nz_sh = float(nz_cnt[j] / n_rows)
                mn = float(col_min[j])
                mx = float(col_max[j])
            else:
                mu = sd = nz_sh = mn = mx = 0.0
            feat_stats[fname] = {
                "mean": round(mu, 6),
                "std": round(sd, 6),
                "nonzero_share": round(nz_sh, 6),
                "min": round(mn, 6),
                "max": round(mx, 6),
            }
            if fname in COVERAGE_FLAGS:
                flag_rates[fname] = round(mu, 6)

        split_summaries[sp.name] = {
            "n_feeds": int(sp.n_feeds),
            "n_rows": int(n_rows),
            "shape": [int(n_rows), int(N_FEATURES)],
            "dtype": "float32",
            "nan_inf_count": int(nan_inf_count),
            "flag_rates": flag_rates,
            "feature_stats": feat_stats,
            "elapsed_sec": round(time.time() - t_sp, 2),
        }
        if verbose:
            print(
                f"  [Block 5] {sp.name}: rows={n_rows:,} | NaN/Inf=0 | "
                f"has_24h={flag_rates.get('fresh_has_24h', 0.0):.4f} | "
                f"has_svd={flag_rates.get('fresh_has_svd', 0.0):.4f} | "
                f"has_prev_feed={flag_rates.get('user_has_prev_feed', 0.0):.4f} | "
                f"anon={flag_rates.get('is_anon_user', 0.0):.4f} | "
                f"{split_summaries[sp.name]['elapsed_sec']}s",
                flush=True,
            )

    if verbose:
        print(f"[Block 5] Complete in {time.time() - t0:.1f}s", flush=True)
    return split_summaries


def _d36_oof_ridge_scores(
    X: np.ndarray,
    target: np.ndarray,
    feed_indptr: np.ndarray,
    early_mask: np.ndarray,
    d36_fold: np.ndarray,
    alpha_scale: float = 0.01,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """5-фолдовая OOF Ridge-регрессия по D36 строго на ранних лентах val (без утечки)."""
    n_rows = X.shape[0]
    n_feats = X.shape[1]
    feed_lens = np.diff(feed_indptr)
    early_rows = np.repeat(np.asarray(early_mask, dtype=np.bool_), feed_lens)
    row_folds = np.repeat(np.asarray(d36_fold, dtype=np.int8), feed_lens)

    y_all = np.asarray(target, dtype=np.float64)
    oof = np.zeros(n_rows, dtype=np.float32)
    fold_weights: List[List[float]] = []

    for fold in range(5):
        tr_m = early_rows & (row_folds != fold)
        va_m = early_rows & (row_folds == fold)
        n_tr = int(np.sum(tr_m))
        n_va = int(np.sum(va_m))
        if n_tr < 2 or n_va == 0:
            fold_weights.append([0.0] * n_feats)
            continue

        X_tr = np.asarray(X[tr_m], dtype=np.float64)
        y_tr = y_all[tr_m]

        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0)
        safe_sd = np.where(sd > 1e-8, sd, 1.0)
        X_tr_n = (X_tr - mu) / safe_sd
        const_mask = sd <= 1e-8
        if np.any(const_mask):
            X_tr_n[:, const_mask] = 0.0

        y_mean = float(y_tr.mean())
        y_c = y_tr - y_mean

        alpha = max(10.0, alpha_scale * float(n_tr))
        A = X_tr_n.T @ X_tr_n
        A[np.diag_indices_from(A)] += alpha
        b = X_tr_n.T @ y_c
        w = np.linalg.solve(A, b)
        if np.any(const_mask):
            w[const_mask] = 0.0

        X_va = np.asarray(X[va_m], dtype=np.float64)
        X_va_n = (X_va - mu) / safe_sd
        if np.any(const_mask):
            X_va_n[:, const_mask] = 0.0

        pred = (X_va_n @ w + y_mean).astype(np.float32)
        if not np.all(np.isfinite(pred)):
            pred = np.where(np.isfinite(pred), pred, np.float32(0.0))
        oof[va_m] = pred
        fold_weights.append([round(float(v), 6) for v in w])

    return oof, {
        "alpha_scale": alpha_scale,
        "n_features": int(n_feats),
        "mean_weights": [
            round(float(np.mean([fw[j] for fw in fold_weights])), 6) for j in range(n_feats)
        ],
    }


def evaluate_early_val(
    data_dir: Path,
    val_feats_path: Path,
    verbose: bool = True,
) -> Dict[str, object]:
    """Оценка retrieval NDCG каждого из 45 признаков + 5-fold D36 Ridge на ранних лентах val.

    СТРОГО открывает только `val/cand_target_early_only.npy` и вызывает `assert_early_only`.
    """
    t0 = time.time()
    ValMeta, assert_early_only, evaluate_predictions = _import_eval_ndcg()

    val_dir = Path(data_dir) / "val"
    meta_npz = np.load(Path(data_dir) / "val_meta.npz")
    meta = ValMeta(
        feed_indptr=np.load(val_dir / "feed_indptr.npy", mmap_mode="r"),
        item_id=np.load(val_dir / "cand_item_id.npy", mmap_mode="r"),
        target=np.load(val_dir / "cand_target_early_only.npy", mmap_mode="r"),
        early_mask=np.asarray(meta_npz["early_mask"], dtype=np.bool_),
        is_w4=np.asarray(meta_npz["is_w4"], dtype=np.bool_),
        is_w4_clean=np.asarray(meta_npz["is_w4_clean"], dtype=np.bool_),
        d36_fold=np.asarray(meta_npz["d36_fold"], dtype=np.int8),
    )
    assert_early_only(meta)

    val_feats = np.asarray(np.load(val_feats_path, mmap_mode="r"), dtype=np.float32)
    val_f15 = np.asarray(np.load(val_dir / "cand_f1_f5.npy", mmap_mode="r"), dtype=np.float32)

    if val_feats.shape != (len(meta.item_id), N_FEATURES):
        raise ValueError(
            f"Expected val_feats shape {(len(meta.item_id), N_FEATURES)}, got {val_feats.shape}"
        )

    if verbose:
        print(
            f"[Eval] Evaluating {N_FEATURES} fresh_lf features + D36 OOF Ridge on "
            f"{int(meta.early_mask.sum()):,} early val feeds (late_labels_used=False)...",
            flush=True,
        )

    # 1) Retrieval NDCG каждого признака (+ и -)
    per_feature: Dict[str, Dict[str, object]] = {}
    for j, fname in enumerate(FEATURE_NAMES):
        col = np.ascontiguousarray(val_feats[:, j], dtype=np.float32)
        rep_pos = evaluate_predictions(col, meta)
        rep_neg = evaluate_predictions(-col, meta)

        w1_pos = float(rep_pos["slices"]["W1"]["mean"])
        w1_neg = float(rep_neg["slices"]["W1"]["mean"])
        if w1_pos >= w1_neg:
            best_dir = "desc"
            best_rep = rep_pos
        else:
            best_dir = "asc"
            best_rep = rep_neg

        per_feature[fname] = {
            "col_index": j,
            "best_direction": best_dir,
            "desc_W1": w1_pos,
            "asc_W1": w1_neg,
            "desc_W4": float(rep_pos["slices"]["W4"]["mean"]),
            "asc_W4": float(rep_neg["slices"]["W4"]["mean"]),
            "desc_W4_clean": float(rep_pos["slices"]["W4_clean"]["mean"]),
            "asc_W4_clean": float(rep_neg["slices"]["W4_clean"]["mean"]),
            "n_ties_float32": int(best_rep["n_ties_float32"]),
            "best_report": best_rep,
        }

    # 2) 5-fold D36 OOF Ridge checks (solo & paired over f1..f5)
    svd_cols = [
        FEATURE_INDEX["fresh_svd128_cos_max"],
        FEATURE_INDEX["fresh_svd128_cos_mean"],
        FEATURE_INDEX["fresh_svd128_dot_max"],
        FEATURE_INDEX["fresh_svd128_dot_mean"],
        FEATURE_INDEX["fresh_has_svd"],
        FEATURE_INDEX["fresh_svd128_cos_max_feed_z"],
        FEATURE_INDEX["fresh_svd128_cos_max_feed_pct"],
    ]
    block2_cols = list(range(0, 8)) + [
        FEATURE_INDEX["fresh_svd128_cos_max_feed_z"],
        FEATURE_INDEX["fresh_svd128_cos_max_feed_pct"],
        FEATURE_INDEX["fresh_cooc_cos_max_feed_z"],
        FEATURE_INDEX["fresh_cooc_cos_max_feed_pct"],
    ]

    sc_f15, info_f15 = _d36_oof_ridge_scores(
        val_f15, meta.target, meta.feed_indptr, meta.early_mask, meta.d36_fold
    )
    sc_svd, info_svd = _d36_oof_ridge_scores(
        val_feats[:, svd_cols], meta.target, meta.feed_indptr, meta.early_mask, meta.d36_fold
    )
    sc_b2, info_b2 = _d36_oof_ridge_scores(
        val_feats[:, block2_cols], meta.target, meta.feed_indptr, meta.early_mask, meta.d36_fold
    )
    sc_all, info_all = _d36_oof_ridge_scores(
        val_feats, meta.target, meta.feed_indptr, meta.early_mask, meta.d36_fold
    )
    sc_f15_svd, info_f15_svd = _d36_oof_ridge_scores(
        np.hstack([val_f15, val_feats[:, svd_cols]]),
        meta.target,
        meta.feed_indptr,
        meta.early_mask,
        meta.d36_fold,
    )
    sc_f15_all, info_f15_all = _d36_oof_ridge_scores(
        np.hstack([val_f15, val_feats]),
        meta.target,
        meta.feed_indptr,
        meta.early_mask,
        meta.d36_fold,
    )

    rep_f15 = evaluate_predictions(sc_f15, meta)
    rep_svd = evaluate_predictions(sc_svd, meta)
    rep_b2 = evaluate_predictions(sc_b2, meta)
    rep_all = evaluate_predictions(sc_all, meta)
    rep_f15_svd = evaluate_predictions(sc_f15_svd, meta, baseline_scores=sc_f15)
    rep_f15_all = evaluate_predictions(sc_f15_all, meta, baseline_scores=sc_f15)

    ridge_checks = {
        "f1_f5_baseline": {"meta": info_f15, "eval": rep_f15},
        "fresh_svd128_only": {
            "feature_names": [FEATURE_NAMES[i] for i in svd_cols],
            "meta": info_svd,
            "eval": rep_svd,
        },
        "block2_graph_and_svd128_only": {
            "feature_names": [FEATURE_NAMES[i] for i in block2_cols],
            "meta": info_b2,
            "eval": rep_b2,
        },
        "fresh_lf_all_45_only": {
            "feature_names": list(FEATURE_NAMES),
            "meta": info_all,
            "eval": rep_all,
        },
        "f1_f5_plus_fresh_svd128_vs_f1_f5": {
            "meta": info_f15_svd,
            "eval": rep_f15_svd,
        },
        "f1_f5_plus_fresh_lf_all_vs_f1_f5": {
            "meta": info_f15_all,
            "eval": rep_f15_all,
        },
    }

    report: Dict[str, object] = {
        "objective": "maximize_ndcg_unbounded",
        "late_labels_used": False,
        "n_early_feeds": int(np.sum(meta.early_mask)),
        "n_features": N_FEATURES,
        "elapsed_sec": round(time.time() - t0, 2),
        "per_feature_retrieval": per_feature,
        "d36_oof_ridge_checks": ridge_checks,
    }

    if verbose:
        print(
            f"[Eval] Done in {report['elapsed_sec']}s | "
            f"Ridge fresh_svd128 W1={rep_svd['slices']['W1']['mean']:.6f} "
            f"(W4={rep_svd['slices']['W4']['mean']:.6f}, W4_clean={rep_svd['slices']['W4_clean']['mean']:.6f}) | "
            f"f1_f5+fresh_lf W1={rep_f15_all['slices']['W1']['mean']:.6f} "
            f"(delta={rep_f15_all['slices']['W1']['delta']:+.6f}, "
            f"W4_delta={rep_f15_all['slices']['W4']['delta']:+.6f}, "
            f"d36_wins={rep_f15_all.get('d36_wins', 'N/A')})",
            flush=True,
        )
    return report


def generate_markdown_log(
    log_path: Path,
    manifest: Dict[str, object],
    causal_audit: Dict[str, object],
    graph_info: Dict[str, object],
    fatigue_info: Dict[str, object],
    eval_report: Optional[Dict[str, object]],
) -> None:
    """Генерирует подробный Markdown-журнал `docs/logs/tA_log.md`."""
    lines: List[str] = []
    lines.append("# Волна 1 · Трек A — Журнал `tA_fresh_lf` (Свежие Label-Free сигналы и кросс-ленточный контекст)")
    lines.append("")
    caus = manifest["causality"]
    lines.append("## 1. Сводка прогона и проверка инвариантов")
    lines.append("")
    lines.append("| Параметр / Инвариант | Значение |")
    lines.append("|---|---|")
    lines.append(f"| Версия / Тип хранения | `{manifest['version']}` · **`float32`** (Вариант А, `N_features = {manifest['n_features']}`) |")
    lines.append(f"| Открывался ли `cand_target` при построении признаков | **`{caus['target_opened_during_feature_build']}`** (0 меток $y$) |")
    lines.append(f"| `late_labels_used` | **`{caus['late_labels_used']}`** (поздние 6 880 лент val под замком) |")
    lines.append(f"| Guard `user_id == 0` | **PASS** (`is_anon_user` col `{manifest['is_anon_user_index']}`, обнулено `{fatigue_info['n_anon_feeds_zeroed']:,}` анонимных лент) |")
    lines.append(f"| Повторные реальные пользователи (`user_id > 0`, `>1 ts`) | `{fatigue_info['n_repeat_users_active']:,}` пользователей (`{fatigue_info['n_repeat_feeds_active']:,}` лент) |")
    lines.append(f"| Граф `X_hist_fresh` + `SVD-{graph_info['svd_dim']}` | backend=`{graph_info['backend']}`, окно=`{graph_info['window_days']}d`, дней=`{graph_info['n_days']}` |")
    lines.append(f"| Режим `--max-train-feeds` | `{caus['max_train_feeds']}` (`is_smoke_run={caus['is_smoke_run']}`) |")
    for sp_name in SPLIT_NAMES:
        sp = manifest["splits"][sp_name]
        lines.append(
            f"| Матрица `fresh_lf_{sp_name}.npy` | shape=`{sp['shape']}`, dtype=`{sp['dtype']}`, **`NaN/Inf = {sp['nan_inf_count']}`** |"
        )
    lines.append("")

    # Block 1 Causal Audit
    lines.append("## 2. Блок 1 — Каузальный аудит покрытия (`t_source < t_feed`, без меток)")
    lines.append("")
    lines.append("| Популяция | Строк | 24ч pool | 24ч hist | 24ч any | 72ч any | all any | fresh_all pool | fresh_all hist | fresh_all any |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    cold_cov = causal_audit["cold_coverage"]
    for gname, g in cold_cov.items():
        lines.append(
            f"| `{gname}` | {g['n_rows']:,} | {g['24h_pool']:.4f} | {g['24h_hist']:.4f} | "
            f"{g['24h_any']:.4f} | {g['72h_any']:.4f} | {g['all_any']:.4f} | "
            f"{g['fresh_all_pool']:.4f} | {g['fresh_all_hist']:.4f} | **{g['fresh_all_any']:.4f}** |"
        )
    lines.append("")

    csu = causal_audit["cross_split_users"]
    lines.append("### Сквозные повторы реальных пользователей (`user_id > 0`) и анонимные ленты (`user_id == 0`)")
    lines.append("")
    anon = csu["anon_user_id_0"]
    ov = csu["cross_split_user_overlaps_nonzero"]
    pf = csu["causal_feed_level_has_prev_feed_nonzero"]
    lines.append(
        f"- **Анонимные ленты (`user_id == 0`):** train=`{anon['train_feeds']:,}` (`{anon['train_share']:.4%}`), "
        f"val_early=`{anon['val_early_feeds']:,}` (`{anon['val_early_share']:.4%}`), "
        f"val_late=`{anon['val_late_feeds']:,}` (`{anon['val_late_share']:.4%}`), "
        f"test=`{anon['test_feeds']:,}` (`{anon['test_share']:.4%}`)."
    )
    lines.append(
        f"- **Пересечение `user_id > 0`:** `val_early ∩ train = {ov['val_early_in_train']:.4%}`, "
        f"`val_all ∩ train = {ov['val_all_in_train']:.4%}`, `test ∩ train = {ov['test_in_train']:.4%}`, "
        f"`test ∩ val = {ov['test_in_val_all']:.4%}`, `test ∩ (train ∪ val) = {ov['test_in_train_or_val']:.4%}`."
    )
    lines.append(
        f"- **Доля лент с строго предыдущей лентой (`t_prev < t_feed`, `user_id > 0`):** "
        f"train=`{pf['train_all_feeds_share']:.4%}`, val_early=`{pf['val_early_all_feeds_share']:.4%}`, "
        f"val_all=`{pf['val_all_feeds_share']:.4%}`, test=`{pf['test_all_feeds_share']:.4%}`."
    )
    lines.append("")

    # Coverage flags across splits
    lines.append("## 3. Покрытие бинарных флагов по сплитам (`train`, `val`, `test`)")
    lines.append("")
    lines.append("| Флаг | `train` | `val` | `test` |")
    lines.append("|---|---:|---:|---:|")
    for fl in COVERAGE_FLAGS:
        tr_r = manifest["splits"]["train"]["flag_rates"].get(fl, 0.0)
        va_r = manifest["splits"]["val"]["flag_rates"].get(fl, 0.0)
        te_r = manifest["splits"]["test"]["flag_rates"].get(fl, 0.0)
        lines.append(f"| `{fl}` | {tr_r:.4%} | {va_r:.4%} | {te_r:.4%} |")
    lines.append("")

    # Evaluation section
    if eval_report is not None:
        lines.append("## 4. Оценка на ранних лентах `val` (`src/eval_ndcg.py`, `late_labels_used = False`)")
        lines.append("")
        lines.append("### 4.1. 5-fold D36 OOF Ridge-проверка (`fresh_svd128` и полный блок `fresh_lf`)")
        lines.append("")
        lines.append(
            "| Модель | `W1` | `not_W4` | `W4` | `W4_clean` | `M > 150` | `ΔW1` (z) | `ΔW4` (z) | `D36 wins` | `n_ties_f32` |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for mname, mobj in eval_report["d36_oof_ridge_checks"].items():
            ev = mobj["eval"]
            sl = ev["slices"]
            d_w1 = f"{sl['W1']['delta']:+.6f} ({sl['W1']['z']:+.2f})" if "delta" in sl["W1"] else "—"
            d_w4 = f"{sl['W4']['delta']:+.6f} ({sl['W4']['z']:+.2f})" if "delta" in sl["W4"] else "—"
            wins = ev.get("d36_wins", "—")
            lines.append(
                f"| `{mname}` | {sl['W1']['mean']:.6f} | {sl['not_W4']['mean']:.6f} | "
                f"{sl['W4']['mean']:.6f} | {sl['W4_clean']['mean']:.6f} | {sl['M_gt_150']['mean']:.6f} | "
                f"{d_w1} | {d_w4} | {wins} | {ev['n_ties_float32']:,} |"
            )
        lines.append("")

        # Wave 2 GNN decision signal
        svd_paired = eval_report["d36_oof_ridge_checks"]["f1_f5_plus_fresh_svd128_vs_f1_f5"]["eval"]
        svd_solo = eval_report["d36_oof_ridge_checks"]["fresh_svd128_only"]["eval"]
        lines.append(
            f"> **Сигнал для решения по индуктивной GNN (Волна 2):** solo `fresh_svd128` даёт "
            f"`W1 = {svd_solo['slices']['W1']['mean']:.6f}`, `W4 = {svd_solo['slices']['W4']['mean']:.6f}`, "
            f"`W4_clean = {svd_solo['slices']['W4_clean']['mean']:.6f}`; прирост поверх `f1..f5`: "
            f"`ΔW1 = {svd_paired['slices']['W1']['delta']:+.6f}` (`z = {svd_paired['slices']['W1']['z']:+.2f}`), "
            f"`ΔW4 = {svd_paired['slices']['W4']['delta']:+.6f}` (`z = {svd_paired['slices']['W4']['z']:+.2f}`), "
            f"`D36 = {svd_paired.get('d36_wins', 'N/A')}`."
        )
        lines.append("")

        lines.append("### 4.2. Соло Retrieval NDCG всех 45 признаков (отсортировано по `W1`)")
        lines.append("")
        lines.append("| # | Признак | Напр. | `W1` | `not_W4` | `W4` | `W4_clean` | `M > 150` | `n_ties_f32` |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        ranked_feats = sorted(
            eval_report["per_feature_retrieval"].items(),
            key=lambda kv: kv[1]["best_report"]["slices"]["W1"]["mean"],
            reverse=True,
        )
        for rank_i, (fname, fobj) in enumerate(ranked_feats, start=1):
            sl = fobj["best_report"]["slices"]
            lines.append(
                f"| {rank_i} | `{fname}` | `{fobj['best_direction']}` | "
                f"{sl['W1']['mean']:.6f} | {sl['not_W4']['mean']:.6f} | "
                f"{sl['W4']['mean']:.6f} | {sl['W4_clean']['mean']:.6f} | "
                f"{sl['M_gt_150']['mean']:.6f} | {fobj['n_ties_float32']:,} |"
            )
        lines.append("")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_pipeline(
    data_dir: Path,
    out_dir: Path,
    log_path: Optional[Path] = None,
    device: str = "auto",
    n_workers: int = 0,
    max_train_feeds: int = 0,
    svd_dim: int = 128,
    svd_window_days: int = 14,
    svd_n_iter: int = 2,
    max_hist_items: int = 32,
    max_prev_embs: int = 512,
    skip_eval: bool = False,
    verbose: bool = True,
) -> Dict[str, object]:
    """Запускает полный пайплайн `tA_fresh_lf` и возвращает словарь путей и сводных отчётов."""
    t_total = time.time()
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Настраиваем число потоков Numba
    if n_workers > 0:
        try:
            import numba

            max_t = int(numba.config.NUMBA_NUM_THREADS)
            numba.set_num_threads(max(1, min(int(n_workers), max_t)))
        except Exception:
            pass

    if verbose:
        print(
            f"[tA_fresh_lf] Starting Wave 1 Track A | data_dir={data_dir} | out_dir={out_dir} "
            f"| device={device} | max_train_feeds={max_train_feeds}",
            flush=True,
        )

    # Загружаем memmap строго read-only и без cand_target
    tr = load_split_memmap(data_dir, "train", max_feeds=max_train_feeds)
    val = load_split_memmap(data_dir, "val", max_feeds=0)
    te = load_split_memmap(data_dir, "test", max_feeds=0)
    splits = (tr, val, te)

    # Загружаем только структурные маски val_meta.npz (без меток!) для Блока 1 (аудит)
    val_meta_path = data_dir / "val_meta.npz"
    if val_meta_path.exists():
        vm = np.load(val_meta_path)
        val_early_mask = np.asarray(vm["early_mask"], dtype=np.bool_)
        val_is_w4 = np.asarray(vm["is_w4"], dtype=np.bool_)
        val_is_w4_clean = np.asarray(vm["is_w4_clean"], dtype=np.bool_)
    else:
        val_early_mask = np.ones(val.n_feeds, dtype=np.bool_)
        val_is_w4 = np.zeros(val.n_feeds, dtype=np.bool_)
        val_is_w4_clean = np.zeros(val.n_feeds, dtype=np.bool_)

    # Преаллокация выходных float32 memmap-матриц на диске
    out_paths = {
        "train": out_dir / "fresh_lf_train.npy",
        "val": out_dir / "fresh_lf_val.npy",
        "test": out_dir / "fresh_lf_test.npy",
    }
    mm_tr = np.lib.format.open_memmap(
        out_paths["train"], mode="w+", dtype=np.float32, shape=(tr.n_cands, N_FEATURES)
    )
    mm_val = np.lib.format.open_memmap(
        out_paths["val"], mode="w+", dtype=np.float32, shape=(val.n_cands, N_FEATURES)
    )
    mm_te = np.lib.format.open_memmap(
        out_paths["test"], mode="w+", dtype=np.float32, shape=(te.n_cands, N_FEATURES)
    )
    outputs = (mm_tr, mm_val, mm_te)

    timings: Dict[str, float] = {}

    # 1) Блок 1 (Каузальный аудит) + Блок 3 (Внутридневные скользящие окна 24ч / 72ч)
    t_b = time.time()
    causal_audit, uniq_items = compute_intraday_and_audit(
        splits=splits,
        outputs=outputs,
        val_early_mask=val_early_mask,
        val_is_w4=val_is_w4,
        val_is_w4_clean=val_is_w4_clean,
        verbose=verbose,
    )
    for mm in outputs:
        mm.flush()
    timings["block1_and_3_intraday_sec"] = round(time.time() - t_b, 2)

    audit_path = out_dir / "causal_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(causal_audit, f, indent=2, ensure_ascii=False)

    # 2) Блок 4 (Кросс-ленточная усталость пользователя строго user_id > 0)
    t_b = time.time()
    fatigue_info = compute_cross_feed_fatigue(
        splits=splits,
        outputs=outputs,
        max_prev_embs=max_prev_embs,
        verbose=verbose,
    )
    for mm in outputs:
        mm.flush()
    timings["block4_fatigue_sec"] = round(time.time() - t_b, 2)
    gc.collect()

    # 3) Блок 2 (Свежий граф историй X_hist_fresh + SVD-128, дневные снимки < d МСК)
    t_b = time.time()
    graph_info = compute_fresh_graph_svd(
        splits=splits,
        outputs=outputs,
        uniq_items=uniq_items,
        svd_dim=svd_dim,
        window_days=svd_window_days,
        n_iter=svd_n_iter,
        max_hist_items=max_hist_items,
        device=device,
        verbose=verbose,
    )
    for mm in outputs:
        mm.flush()
    del uniq_items
    gc.collect()
    timings["block2_fresh_graph_svd_sec"] = round(time.time() - t_b, 2)

    # 4) Блок 5 (Флаги is_anon_user, f2_is_zero + feed_z / feed_pct + проверка 0 NaN/Inf)
    t_b = time.time()
    split_summaries = compute_block5_and_verify(
        splits=splits,
        outputs=outputs,
        verbose=verbose,
    )
    for mm in outputs:
        mm.flush()
    del mm_tr, mm_val, mm_te, outputs
    gc.collect()
    timings["block5_flags_norm_verify_sec"] = round(time.time() - t_b, 2)

    # Добавляем пути к сплитам в манифест
    for sp_name in SPLIT_NAMES:
        split_summaries[sp_name]["path"] = str(out_paths[sp_name])
        split_summaries[sp_name]["filename"] = out_paths[sp_name].name

    manifest: Dict[str, object] = {
        "version": "tA_fresh_lf_v1",
        "dtype": "float32",
        "n_features": N_FEATURES,
        "feature_names": list(FEATURE_NAMES),
        "feature_blocks": FEATURE_BLOCKS,
        "coverage_flags": list(COVERAGE_FLAGS),
        "is_anon_user_index": IS_ANON_USER_IDX,
        "f2_is_zero_index": F2_IS_ZERO_IDX,
        "feed_norm_sources": list(FEED_NORM_SOURCE_FEATURES),
        "causality": {
            "target_opened_during_feature_build": False,
            "late_labels_used": False,
            "intraday_rule": "strict t_source < t_feed grouped by unique feed_ts (evict -> query -> insert)",
            "daily_graph_rule": f"strict msk_day_source in [d - {svd_window_days}, d - 1], h != c, min_df >= 2",
            "fatigue_rule": "strict user_id > 0 and t_prev < t_feed grouped by unique feed_ts; user_id == 0 forced to 0.0",
            "item_id_as_age_used": False,
            "emb_missing_idx_masked": True,
            "max_train_feeds": int(max_train_feeds),
            "is_smoke_run": bool(max_train_feeds > 0),
        },
        "graph_svd_config": {
            "backend": graph_info["backend"],
            "svd_dim": int(svd_dim),
            "window_days": int(svd_window_days),
            "n_iter": int(svd_n_iter),
            "max_hist_items": int(max_hist_items),
            "n_days": graph_info["n_days"],
        },
        "fatigue_summary": fatigue_info,
        "splits": split_summaries,
        "timings_sec": timings,
    }

    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # 5) Финальная оценка на ранних 7 543 лентах val (ТОЛЬКО после закрытия записи матриц!)
    eval_report: Optional[Dict[str, object]] = None
    eval_path = out_dir / "eval_report.json"
    if not skip_eval:
        t_b = time.time()
        eval_report = evaluate_early_val(
            data_dir=data_dir,
            val_feats_path=out_paths["val"],
            verbose=verbose,
        )
        with open(eval_path, "w", encoding="utf-8") as f:
            json.dump(eval_report, f, indent=2, ensure_ascii=False)
        timings["eval_early_val_sec"] = round(time.time() - t_b, 2)
        manifest["timings_sec"] = timings
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

    timings["total_sec"] = round(time.time() - t_total, 2)
    manifest["timings_sec"] = timings
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    if log_path is not None:
        generate_markdown_log(
            log_path=Path(log_path),
            manifest=manifest,
            causal_audit=causal_audit,
            graph_info=graph_info,
            fatigue_info=fatigue_info,
            eval_report=eval_report,
        )

    if verbose:
        print(
            f"[tA_fresh_lf] All artifacts written to {out_dir} in {timings['total_sec']}s",
            flush=True,
        )

    return {
        "out_paths": {k: str(v) for k, v in out_paths.items()},
        "manifest_path": str(manifest_path),
        "causal_audit_path": str(audit_path),
        "eval_report_path": str(eval_path) if not skip_eval else None,
        "log_path": str(log_path) if log_path is not None else None,
        "manifest": manifest,
        "causal_audit": causal_audit,
        "eval_report": eval_report,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Wave 1 Track A (tA_fresh_lf): Label-Free Fresh Signals & Cross-Feed Context."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/memmap"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/tA"))
    parser.add_argument("--log-path", type=Path, default=Path("docs/logs/tA_log.md"))
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Backend for daily SVD-128 (auto uses CUDA if available).",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=0,
        help="Number of Numba worker threads (0 = Numba default).",
    )
    parser.add_argument(
        "--max-train-feeds",
        type=int,
        default=0,
        help="Cap train feeds for fast smoke testing (0 = full train).",
    )
    parser.add_argument("--svd-dim", type=int, default=128)
    parser.add_argument("--svd-window-days", type=int, default=14)
    parser.add_argument("--svd-n-iter", type=int, default=2)
    parser.add_argument("--max-hist-items", type=int, default=32)
    parser.add_argument("--max-prev-embs", type=int, default=512)
    parser.add_argument("--skip-eval", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_pipeline(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        log_path=args.log_path,
        device=args.device,
        n_workers=args.n_workers,
        max_train_feeds=args.max_train_feeds,
        svd_dim=args.svd_dim,
        svd_window_days=args.svd_window_days,
        svd_n_iter=args.svd_n_iter,
        max_hist_items=args.max_hist_items,
        max_prev_embs=args.max_prev_embs,
        skip_eval=args.skip_eval,
        verbose=True,
    )
    print("CHAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
