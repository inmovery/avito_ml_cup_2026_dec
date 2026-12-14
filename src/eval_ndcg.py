"""Единый оценщик NDCG для avito_v2.

Цель проекта: достижение абсолютного максимума метрики NDCG (Public / Private LB)
без искусственного потолка, при строгом соблюдении экспериментальной гигиены
(5 параллельных треков Волны 1, кросс-ленточный контекст, ApproxNDCG, label-free
предобучение, последующее подключение GNN и importance weighting).

Инварианты:
- Только ранние 7 543 ленты val (жёсткий запрет на передачу ненулевых меток поздних 6 880 лент).
- --no-rank-gauss (без ранговой гауссизации).
- 0 ничьих float32: детерминированный tie-break по item_id (лексикографическая сортировка).
- Расчёт срезов: W1, not_W4, W4, W4_clean, M > 150 и 5 фолдов D36 с парными SE.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np


# Исторические ориентиры прежних запусков (исключительно для справки, НЕ целевой потолок)
HISTORICAL_REF_WUKONG_S951 = 0.401088
HISTORICAL_REF_3NN_EMA = 0.402837


@dataclass(frozen=True)
class ValMeta:
    feed_indptr: np.ndarray        # int64 [N_feeds + 1]
    item_id: np.ndarray            # int64 [N_rows]
    target: np.ndarray             # int8/float32 [N_rows], late rows MUST be 0
    early_mask: np.ndarray         # bool [N_feeds], True for early 7543 feeds
    is_w4: np.ndarray              # bool [N_feeds]
    is_w4_clean: np.ndarray        # bool [N_feeds]
    d36_fold: np.ndarray           # int8 [N_feeds] in {0,1,2,3,4}

    @property
    def n_feeds(self) -> int:
        return int(len(self.feed_indptr) - 1)

    @property
    def feed_len(self) -> np.ndarray:
        return np.diff(self.feed_indptr)


def assert_early_only(meta: ValMeta) -> None:
    """Гарантирует, что метки поздних 6 880 лент val строго обнулены."""
    late_feeds = np.flatnonzero(~meta.early_mask)
    for f in late_feeds:
        s, e = int(meta.feed_indptr[f]), int(meta.feed_indptr[f + 1])
        if np.any(meta.target[s:e] != 0):
            raise RuntimeError(
                f"VIOLATION: late val feed {f} has non-zero target labels! "
                "Late 6,880 val feeds must remain locked during Waves 0-2."
            )


def per_feed_zscore(scores: np.ndarray, feed_indptr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Нормировка скоров внутри каждой ленты по среднему и std (без rank-gauss)."""
    scores = np.asarray(scores, dtype=np.float64)
    out = np.empty_like(scores, dtype=np.float32)
    for f in range(len(feed_indptr) - 1):
        s, e = int(feed_indptr[f]), int(feed_indptr[f + 1])
        seg = scores[s:e]
        mu = seg.mean()
        sd = seg.std()
        if sd < eps:
            out[s:e] = 0.0
        else:
            out[s:e] = ((seg - mu) / sd).astype(np.float32)
    return out


def compute_feed_ndcg(
    scores: np.ndarray,
    targets: np.ndarray,
    item_ids: np.ndarray,
    feed_indptr: np.ndarray,
    feed_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Считает официальный NDCG по каждой ленте с детерминированным tie-break по item_id."""
    scores = np.asarray(scores, dtype=np.float32)
    if not np.all(np.isfinite(scores)):
        raise ValueError("Scores contain NaN or Inf.")

    n_feeds = len(feed_indptr) - 1
    out = np.full(n_feeds, np.nan, dtype=np.float64)
    indices = np.arange(n_feeds) if feed_mask is None else np.flatnonzero(feed_mask)

    max_len = int(np.diff(feed_indptr).max()) if n_feeds > 0 else 0
    discounts = 1.0 / np.log2(np.arange(2, max_len + 2, dtype=np.float64))

    for f in indices:
        s, e = int(feed_indptr[f]), int(feed_indptr[f + 1])
        y = np.asarray(targets[s:e], dtype=np.float64)
        n_pos = int(np.sum(y > 0))
        if n_pos == 0:
            out[f] = 1.0
            continue
        sc = scores[s:e]
        it = item_ids[s:e]
        # Первичный ключ: -sc (убывание), вторичный ключ: it (возрастание item_id -> 0 ничьих)
        order = np.lexsort((it, -sc))
        y_ord = y[order]
        dcg = float(np.sum(y_ord * discounts[: len(y_ord)]))
        y_ideal = np.sort(y)[::-1]
        idcg = float(np.sum(y_ideal * discounts[: len(y_ideal)]))
        out[f] = dcg / idcg if idcg > 0.0 else 1.0
    return out


def count_float32_ties(
    scores: np.ndarray,
    feed_indptr: np.ndarray,
    feed_mask: Optional[np.ndarray] = None,
) -> Dict[str, int]:
    """Подсчитывает число ничьих float32 внутри лент (инвариант 0 ничьих для совпадения с пессимистичным NDCG)."""
    scores = np.asarray(scores, dtype=np.float32)
    n_feeds = len(feed_indptr) - 1
    indices = np.arange(n_feeds) if feed_mask is None else np.flatnonzero(feed_mask)
    total_tie_pairs = 0
    feeds_with_ties = 0
    for f in indices:
        s, e = int(feed_indptr[f]), int(feed_indptr[f + 1])
        if e - s <= 1:
            continue
        seg = np.sort(scores[s:e])
        n_eq = int(np.sum(seg[1:] == seg[:-1]))
        if n_eq > 0:
            total_tie_pairs += n_eq
            feeds_with_ties += 1
    return {
        "n_ties_float32": total_tie_pairs,
        "feeds_with_ties_float32": feeds_with_ties,
    }


def _mean_se(x: np.ndarray) -> Dict[str, float]:
    n = int(len(x))
    if n == 0:
        return {"n": 0, "mean": float("nan"), "se": float("nan")}
    mean = float(np.mean(x))
    se = float(np.std(x, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return {"n": n, "mean": mean, "se": se}


def evaluate_predictions(
    scores: np.ndarray,
    meta: ValMeta,
    baseline_scores: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Полный отчёт по ранним 7 543 лентам val (соло и опционально парно против базы)."""
    assert_early_only(meta)
    ndcg = compute_feed_ndcg(
        scores=scores,
        targets=meta.target,
        item_ids=meta.item_id,
        feed_indptr=meta.feed_indptr,
        feed_mask=meta.early_mask,
    )
    base_ndcg = (
        compute_feed_ndcg(
            scores=baseline_scores,
            targets=meta.target,
            item_ids=meta.item_id,
            feed_indptr=meta.feed_indptr,
            feed_mask=meta.early_mask,
        )
        if baseline_scores is not None
        else None
    )

    early = meta.early_mask
    slices = {
        "W1": early,
        "not_W4": early & (~meta.is_w4),
        "W4": early & meta.is_w4,
        "W4_clean": early & meta.is_w4_clean,
        "M_gt_150": early & (meta.feed_len > 150),
    }

    tie_stats = count_float32_ties(scores, meta.feed_indptr, meta.early_mask)
    report: Dict[str, object] = {
        "objective": "maximize_ndcg_unbounded",
        "late_labels_used": False,
        "n_early_feeds": int(np.sum(early)),
        "n_ties_float32": tie_stats["n_ties_float32"],
        "feeds_with_ties_float32": tie_stats["feeds_with_ties_float32"],
        "historical_ref_only": {
            "wukong_s951": HISTORICAL_REF_WUKONG_S951,
            "3nn_ema": HISTORICAL_REF_3NN_EMA,
        },
        "slices": {},
        "d36_folds": {},
    }

    for name, mask in slices.items():
        vals = ndcg[mask]
        entry = _mean_se(vals)
        if base_ndcg is not None:
            diff = vals - base_ndcg[mask]
            dstat = _mean_se(diff)
            entry["base_mean"] = float(np.mean(base_ndcg[mask])) if len(vals) > 0 else float("nan")
            entry["delta"] = dstat["mean"]
            entry["delta_se"] = dstat["se"]
            entry["z"] = dstat["mean"] / dstat["se"] if dstat["se"] > 0 else 0.0
        report["slices"][name] = entry

    wins = 0
    for fold in range(5):
        fmask = early & (meta.d36_fold == fold)
        fvals = ndcg[fmask]
        fentry = _mean_se(fvals)
        if base_ndcg is not None:
            fdiff = fvals - base_ndcg[fmask]
            fdstat = _mean_se(fdiff)
            fentry["delta"] = fdstat["mean"]
            fentry["delta_se"] = fdstat["se"]
            if fdstat["mean"] > 0:
                wins += 1
        report["d36_folds"][f"fold_{fold}"] = fentry

    if base_ndcg is not None:
        report["d36_wins"] = f"{wins}/5"

    return report


def save_report(report: Dict[str, object], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
