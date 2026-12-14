"""Волна 1 · Трек A — Свежие Label-Free сигналы и кросс-ленточный контекст (`tA_fresh_lf`).

Общая схема 45 признаков (float32, Вариант А), константы времени МСК и read-only
загрузчики memmap-массивов (без открытия `cand_target` на этапе построения признаков).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


# Константы времени и окон (МСК = UTC+3)
MSK_OFFSET_SEC = 3 * 3600
SEC_PER_DAY = 86400
SEC_24H = 86400
SEC_72H = 3 * 86400

# Точный порядок 45 признаков fresh_lf_{train,val,test}.npy (float32)
BLOCK2_GRAPH_FEATURES: Tuple[str, ...] = (
    "fresh_cooc_cos_max",       # 0
    "fresh_cooc_cos_mean",      # 1
    "fresh_svd128_cos_max",     # 2
    "fresh_svd128_cos_mean",    # 3
    "fresh_svd128_dot_max",     # 4
    "fresh_svd128_dot_mean",    # 5
    "fresh_has_pair",           # 6
    "fresh_has_svd",            # 7
)

BLOCK3_INTRADAY_FEATURES: Tuple[str, ...] = (
    "log1p_hist_cnt_24h",       # 8
    "log1p_hist_cnt_72h",       # 9
    "hist_strong_share_24h",    # 10
    "hist_strong_share_72h",    # 11
    "log1p_pool_cnt_24h",       # 12
    "log1p_pool_cnt_72h",       # 13
    "fresh_first_seen_age_h",   # 14
    "fresh_has_24h",            # 15
    "fresh_has_72h",            # 16
    "f4_x_log1p_pool_24h",      # 17
    "f5_x_log1p_pool_24h",      # 18
    "f4_x_fresh_age",           # 19
    "f5_x_log1p_hist_24h",      # 20
)

BLOCK4_FATIGUE_FEATURES: Tuple[str, ...] = (
    "user_has_prev_feed",               # 21
    "log1p_time_since_prev_feed_h",     # 22
    "user_prev_imp_24h",                # 23
    "user_prev_imp_72h",                # 24
    "user_prev_imp_all",                # 25
    "log1p_time_since_last_item_imp_h", # 26
    "user_prev_cat_24h",                # 27
    "user_prev_cat_72h",                # 28
    "user_prev_neardup95_24h",          # 29
    "user_prev_neardup95_72h",          # 30
    "user_prev_neardup95_all",          # 31
    "user_max_prev_cos_72h",            # 32
)

FEED_NORM_SOURCE_FEATURES: Tuple[str, ...] = (
    "fresh_svd128_cos_max",
    "fresh_cooc_cos_max",
    "log1p_pool_cnt_24h",
    "log1p_hist_cnt_24h",
    "user_prev_imp_72h",
)

BLOCK5_FLAGS_NORM_FEATURES: Tuple[str, ...] = (
    "is_anon_user",                     # 33
    "f2_is_zero",                       # 34
    "fresh_svd128_cos_max_feed_z",      # 35
    "fresh_svd128_cos_max_feed_pct",    # 36
    "fresh_cooc_cos_max_feed_z",        # 37
    "fresh_cooc_cos_max_feed_pct",      # 38
    "log1p_pool_cnt_24h_feed_z",        # 39
    "log1p_pool_cnt_24h_feed_pct",      # 40
    "log1p_hist_cnt_24h_feed_z",        # 41
    "log1p_hist_cnt_24h_feed_pct",      # 42
    "user_prev_imp_72h_feed_z",         # 43
    "user_prev_imp_72h_feed_pct",       # 44
)

FEATURE_NAMES: Tuple[str, ...] = (
    BLOCK2_GRAPH_FEATURES
    + BLOCK3_INTRADAY_FEATURES
    + BLOCK4_FATIGUE_FEATURES
    + BLOCK5_FLAGS_NORM_FEATURES
)

N_FEATURES: int = len(FEATURE_NAMES)
FEATURE_INDEX: Dict[str, int] = {name: i for i, name in enumerate(FEATURE_NAMES)}

BLOCK2_SLICE: Tuple[int, int] = (0, len(BLOCK2_GRAPH_FEATURES))
BLOCK3_SLICE: Tuple[int, int] = (
    BLOCK2_SLICE[1],
    BLOCK2_SLICE[1] + len(BLOCK3_INTRADAY_FEATURES),
)
BLOCK4_SLICE: Tuple[int, int] = (
    BLOCK3_SLICE[1],
    BLOCK3_SLICE[1] + len(BLOCK4_FATIGUE_FEATURES),
)
BLOCK5_SLICE: Tuple[int, int] = (
    BLOCK4_SLICE[1],
    BLOCK4_SLICE[1] + len(BLOCK5_FLAGS_NORM_FEATURES),
)

FEATURE_BLOCKS: Dict[str, Dict[str, object]] = {
    "block2_fresh_graph_svd128": {
        "col_start": BLOCK2_SLICE[0],
        "col_end": BLOCK2_SLICE[1],
        "features": list(BLOCK2_GRAPH_FEATURES),
    },
    "block3_intraday_sliding_window": {
        "col_start": BLOCK3_SLICE[0],
        "col_end": BLOCK3_SLICE[1],
        "features": list(BLOCK3_INTRADAY_FEATURES),
    },
    "block4_cross_feed_fatigue": {
        "col_start": BLOCK4_SLICE[0],
        "col_end": BLOCK4_SLICE[1],
        "features": list(BLOCK4_FATIGUE_FEATURES),
    },
    "block5_flags_and_feed_norm": {
        "col_start": BLOCK5_SLICE[0],
        "col_end": BLOCK5_SLICE[1],
        "features": list(BLOCK5_FLAGS_NORM_FEATURES),
    },
}

COVERAGE_FLAGS: Tuple[str, ...] = (
    "fresh_has_pair",
    "fresh_has_svd",
    "fresh_has_24h",
    "fresh_has_72h",
    "user_has_prev_feed",
    "is_anon_user",
    "f2_is_zero",
)

IS_ANON_USER_IDX: int = FEATURE_INDEX["is_anon_user"]
F2_IS_ZERO_IDX: int = FEATURE_INDEX["f2_is_zero"]
FEED_NORM_SOURCE_INDICES: Tuple[int, ...] = tuple(
    FEATURE_INDEX[name] for name in FEED_NORM_SOURCE_FEATURES
)

SPLIT_NAMES: Tuple[str, str, str] = ("train", "val", "test")


def msk_day_from_ts(ts: np.ndarray) -> np.ndarray:
    """Номер календарного дня по МСК (UTC+3): `(ts + 3*3600) // 86400`."""
    return (np.asarray(ts, dtype=np.int64) + MSK_OFFSET_SEC) // SEC_PER_DAY


def as_raw_ndarray(arr: np.ndarray) -> np.ndarray:
    """Zero-copy представление memmap как обычного np.ndarray для совместимости с Numba."""
    if isinstance(arr, np.memmap):
        return arr.view(np.ndarray)
    return np.asarray(arr)


@dataclass(frozen=True)
class SplitMemmap:
    """Read-only memmap-представление одного сплита (строго без cand_target)."""

    name: str
    n_feeds: int
    n_cands: int
    n_hists: int
    feed_id: np.ndarray          # int64 [n_feeds]
    feed_ts: np.ndarray          # int64 [n_feeds]
    user_id: np.ndarray          # int64 [n_feeds]
    feed_indptr: np.ndarray      # int64 [n_feeds + 1]
    hist_indptr: np.ndarray      # int64 [n_feeds + 1]
    cand_item_id: np.ndarray     # int64 [n_cands]
    cand_cat_id: np.ndarray      # int16 [n_cands]
    cand_emb_idx: np.ndarray     # int32 [n_cands]
    cand_f1_f5: np.ndarray       # float32 [n_cands, 5]
    hist_item_id: np.ndarray     # int64 [n_hists]
    hist_cat_id: np.ndarray      # int16 [n_hists]
    hist_emb_idx: np.ndarray     # int32 [n_hists]
    hist_event_type: np.ndarray  # int8 [n_hists]
    hist_source: np.ndarray      # int8 [n_hists]
    item_emb_fp16: np.ndarray    # float16 [n_item_emb, 128]


def load_split_memmap(
    data_dir: Path,
    split: str,
    max_feeds: int = 0,
) -> SplitMemmap:
    """Открывает memmap-массивы сплита строго read-only и без cand_target.

    При `max_feeds > 0` срезает первые `max_feeds` лент (для быстрого smoke-теста).
    """
    sp_dir = Path(data_dir) / split
    feed_indptr_full = np.load(sp_dir / "feed_indptr.npy", mmap_mode="r")
    hist_indptr_full = np.load(sp_dir / "hist_indptr.npy", mmap_mode="r")
    total_feeds = int(len(feed_indptr_full) - 1)

    if max_feeds > 0 and max_feeds < total_feeds:
        nf = int(max_feeds)
        nc = int(feed_indptr_full[nf])
        nh = int(hist_indptr_full[nf])
    else:
        nf = total_feeds
        nc = int(feed_indptr_full[nf])
        nh = int(hist_indptr_full[nf])

    feed_indptr = feed_indptr_full[: nf + 1]
    hist_indptr = hist_indptr_full[: nf + 1]

    return SplitMemmap(
        name=split,
        n_feeds=nf,
        n_cands=nc,
        n_hists=nh,
        feed_id=np.load(sp_dir / "feed_id.npy", mmap_mode="r")[:nf],
        feed_ts=np.load(sp_dir / "feed_ts.npy", mmap_mode="r")[:nf],
        user_id=np.load(sp_dir / "user_id.npy", mmap_mode="r")[:nf],
        feed_indptr=feed_indptr,
        hist_indptr=hist_indptr,
        cand_item_id=np.load(sp_dir / "cand_item_id.npy", mmap_mode="r")[:nc],
        cand_cat_id=np.load(sp_dir / "cand_cat_id.npy", mmap_mode="r")[:nc],
        cand_emb_idx=np.load(sp_dir / "cand_emb_idx.npy", mmap_mode="r")[:nc],
        cand_f1_f5=np.load(sp_dir / "cand_f1_f5.npy", mmap_mode="r")[:nc],
        hist_item_id=np.load(sp_dir / "hist_item_id.npy", mmap_mode="r")[:nh],
        hist_cat_id=np.load(sp_dir / "hist_cat_id.npy", mmap_mode="r")[:nh],
        hist_emb_idx=np.load(sp_dir / "hist_emb_idx.npy", mmap_mode="r")[:nh],
        hist_event_type=np.load(sp_dir / "hist_event_type.npy", mmap_mode="r")[:nh],
        hist_source=np.load(sp_dir / "hist_source.npy", mmap_mode="r")[:nh],
        item_emb_fp16=np.load(sp_dir / "item_emb_fp16.npy", mmap_mode="r"),
    )


def build_unique_item_vocab(
    splits: Tuple[SplitMemmap, SplitMemmap, SplitMemmap],
    chunk_size: int = 60_000_000,
) -> np.ndarray:
    """Потоково строит отсортированный массив уникальных int64 item_id across cand ∪ hist."""
    chunks: List[np.ndarray] = []
    for sp in splits:
        for arr in (sp.cand_item_id, sp.hist_item_id):
            n = len(arr)
            for s in range(0, n, chunk_size):
                e = min(s + chunk_size, n)
                if e > s:
                    chunks.append(np.unique(np.asarray(arr[s:e], dtype=np.int64)))
    if not chunks:
        return np.empty(0, dtype=np.int64)
    # Итеративно сливаем, чтобы не держать слишком много дублей одновременно
    while len(chunks) > 1:
        next_chunks: List[np.ndarray] = []
        for i in range(0, len(chunks), 4):
            grp = chunks[i : i + 4]
            if len(grp) == 1:
                next_chunks.append(grp[0])
            else:
                next_chunks.append(np.unique(np.concatenate(grp)))
        chunks = next_chunks
    return np.ascontiguousarray(chunks[0], dtype=np.int64)


__all__ = [
    "MSK_OFFSET_SEC",
    "SEC_PER_DAY",
    "SEC_24H",
    "SEC_72H",
    "BLOCK2_GRAPH_FEATURES",
    "BLOCK3_INTRADAY_FEATURES",
    "BLOCK4_FATIGUE_FEATURES",
    "BLOCK5_FLAGS_NORM_FEATURES",
    "FEED_NORM_SOURCE_FEATURES",
    "FEED_NORM_SOURCE_INDICES",
    "FEATURE_NAMES",
    "N_FEATURES",
    "FEATURE_INDEX",
    "BLOCK2_SLICE",
    "BLOCK3_SLICE",
    "BLOCK4_SLICE",
    "BLOCK5_SLICE",
    "FEATURE_BLOCKS",
    "COVERAGE_FLAGS",
    "IS_ANON_USER_IDX",
    "F2_IS_ZERO_IDX",
    "SPLIT_NAMES",
    "SplitMemmap",
    "msk_day_from_ts",
    "as_raw_ndarray",
    "load_split_memmap",
    "build_unique_item_vocab",
]
