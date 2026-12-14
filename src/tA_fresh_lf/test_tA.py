"""Комплексные юнит-тесты для Волны 1 · Трека A (`tA_fresh_lf`).

Проверяют на синтетических memmap-датасетах:
1. Строгую каузальность всех 45 признаков (изменение историй/пулов/эмбеддингов в
   моменты t >= t_feed, включая тот же бакет feed_ts, даёт ПОБИТОВО ИДЕНТИЧНЫЙ выход).
2. Guard `user_id == 0`: анонимные ленты никогда не агрегируются между собой (все 12
   признаков усталости и их feed_z/feed_pct строго 0.0, `is_anon_user == 1.0`).
3. Безопасность краевых случаев: `cand_emb_idx == -1`, `hist_emb_idx == -1`, `H == 0`,
   `M == 1`, `f2 == 0.0`, несортированный `feed_ts`, 0 NaN/Inf.
4. Точную дневную каузальность `< d` МСК для `fresh_cooc_cos` (h != c) и `SVD-128`,
   плюс корректность точного окна 24ч / 72ч / first_seen и tie-safe `feed_pct`.
5. Полный end-to-end прогон `run_pipeline`: `float32`, формы, `manifest.json`,
   `causal_audit.json`, `eval_report.json` (`late_labels_used == False`), `tA_log.md`,
   отсутствие обращения к `train/cand_target.npy` и `val/cand_target_locked_full.npy`,
   а также smoke-режим `--max-train-feeds`.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    from src.tA_fresh_lf import (
        BLOCK2_SLICE,
        BLOCK4_SLICE,
        COVERAGE_FLAGS,
        F2_IS_ZERO_IDX,
        FEATURE_INDEX,
        FEATURE_NAMES,
        IS_ANON_USER_IDX,
        N_FEATURES,
        SEC_PER_DAY,
    )
    from src.tA_fresh_lf.build_fresh_lf import run_pipeline
else:
    from . import (
        BLOCK2_SLICE,
        BLOCK4_SLICE,
        COVERAGE_FLAGS,
        F2_IS_ZERO_IDX,
        FEATURE_INDEX,
        FEATURE_NAMES,
        IS_ANON_USER_IDX,
        N_FEATURES,
        SEC_PER_DAY,
    )
    from .build_fresh_lf import run_pipeline


# Базовая метка времени (2026-09-10 00:00:00 МСК = UTC+3 -> кратно 128)
BASE_TS_DAY0 = 1788987648  # (1788987648 + 10800) % 86400 == 0, % 128 == 0


def _make_unit_emb(seed: int, n_items: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((n_items, 128)).astype(np.float32)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    raw = raw / np.maximum(norms, 1e-8)
    return raw.astype(np.float16)


def _write_split(
    split_dir: Path,
    feeds: List[Dict[str, object]],
    item_emb_fp16: np.ndarray,
    write_val_early_target: bool = False,
) -> None:
    """Записывает один синтетический memmap-сплит СТРОГО без locked/train таргетов."""
    split_dir.mkdir(parents=True, exist_ok=True)
    nf = len(feeds)

    feed_id = np.array([int(f["feed_id"]) for f in feeds], dtype=np.int64)
    feed_ts = np.array([int(f["feed_ts"]) for f in feeds], dtype=np.int64)
    user_id = np.array([int(f["user_id"]) for f in feeds], dtype=np.int64)
    user_emb = _make_unit_emb(seed=101 + nf, n_items=max(1, nf))[:nf]

    c_lens = [len(f["cand_item_id"]) for f in feeds]
    h_lens = [len(f["hist_item_id"]) for f in feeds]
    feed_indptr = np.zeros(nf + 1, dtype=np.int64)
    hist_indptr = np.zeros(nf + 1, dtype=np.int64)
    if nf > 0:
        np.cumsum(c_lens, out=feed_indptr[1:])
        np.cumsum(h_lens, out=hist_indptr[1:])

    nc = int(feed_indptr[-1])
    nh = int(hist_indptr[-1])

    cand_item_id = np.empty(nc, dtype=np.int64)
    cand_cat_id = np.empty(nc, dtype=np.int16)
    cand_emb_idx = np.empty(nc, dtype=np.int32)
    cand_f1_f5 = np.empty((nc, 5), dtype=np.float32)
    cand_target = np.zeros(nc, dtype=np.int8)

    hist_item_id = np.empty(nh, dtype=np.int64)
    hist_cat_id = np.empty(nh, dtype=np.int16)
    hist_emb_idx = np.empty(nh, dtype=np.int32)
    hist_event_type = np.empty(nh, dtype=np.int8)
    hist_source = np.empty(nh, dtype=np.int8)

    for i, f in enumerate(feeds):
        cs, ce = int(feed_indptr[i]), int(feed_indptr[i + 1])
        if ce > cs:
            cand_item_id[cs:ce] = np.asarray(f["cand_item_id"], dtype=np.int64)
            cand_cat_id[cs:ce] = np.asarray(f["cand_cat_id"], dtype=np.int16)
            cand_emb_idx[cs:ce] = np.asarray(f["cand_emb_idx"], dtype=np.int32)
            cand_f1_f5[cs:ce] = np.asarray(f["cand_f1_f5"], dtype=np.float32)
            if "cand_target" in f:
                cand_target[cs:ce] = np.asarray(f["cand_target"], dtype=np.int8)

        hs, he = int(hist_indptr[i]), int(hist_indptr[i + 1])
        if he > hs:
            hist_item_id[hs:he] = np.asarray(f["hist_item_id"], dtype=np.int64)
            hist_cat_id[hs:he] = np.asarray(f["hist_cat_id"], dtype=np.int16)
            hist_emb_idx[hs:he] = np.asarray(f["hist_emb_idx"], dtype=np.int32)
            hist_event_type[hs:he] = np.asarray(f["hist_event_type"], dtype=np.int8)
            hist_source[hs:he] = np.asarray(f["hist_source"], dtype=np.int8)

    np.save(split_dir / "feed_id.npy", feed_id)
    np.save(split_dir / "feed_ts.npy", feed_ts)
    np.save(split_dir / "user_id.npy", user_id)
    np.save(split_dir / "user_emb_fp16.npy", user_emb)
    np.save(split_dir / "feed_indptr.npy", feed_indptr)
    np.save(split_dir / "hist_indptr.npy", hist_indptr)
    np.save(split_dir / "cand_item_id.npy", cand_item_id)
    np.save(split_dir / "cand_cat_id.npy", cand_cat_id)
    np.save(split_dir / "cand_emb_idx.npy", cand_emb_idx)
    np.save(split_dir / "cand_f1_f5.npy", cand_f1_f5)
    np.save(split_dir / "hist_item_id.npy", hist_item_id)
    np.save(split_dir / "hist_cat_id.npy", hist_cat_id)
    np.save(split_dir / "hist_emb_idx.npy", hist_emb_idx)
    np.save(split_dir / "hist_event_type.npy", hist_event_type)
    np.save(split_dir / "hist_source.npy", hist_source)
    np.save(split_dir / "item_emb_fp16.npy", item_emb_fp16.astype(np.float16))

    if write_val_early_target:
        np.save(split_dir / "cand_target_early_only.npy", cand_target)


def _build_base_synthetic_dataset(
    root: Path,
    mutate_future: bool = False,
) -> Dict[str, object]:
    """Создаёт детерминированный синтетический memmap-датасет с несортированным feed_ts.

    Конструкция покрывает:
    - Несколько дней МСК (train: дни 0, 1, 2; val: дни 4, 5; test: дни 6, 7).
    - Повторного реального пользователя `user_id = 777` через train -> val -> test.
    - Анонимного `user_id = 0` в train, val и test с одинаковыми товарами и эмбеддингами.
    - Два фида с ОДИНАКОВЫМ `feed_ts` (для проверки изоляции внутри бакета).
    - Ленту с `H == 0` (пустая история), ленту с `M == 1`, кандидатов с `emb_idx == -1`,
      историю с `hist_emb_idx == -1`, и `f2 == 0.0`.
    - При `mutate_future=True` изменяет пулы/истории/эмбеддинги в целевой момент `t_cut`
      (другие ленты того же бакета) и в будущие моменты `t > t_cut` (val_late и test).
    """
    # Общее пространство эмбеддингов (индекс 0..9):
    # emb 0 и emb 1 — почти идентичны (cos > 0.99 > 0.95)
    # emb 2 — ортогонален emb 0 (cos ≈ 0.0)
    base_emb = np.zeros((16, 128), dtype=np.float32)
    base_emb[0, 0] = 1.0
    base_emb[1, 0] = 0.995
    base_emb[1, 1] = math.sqrt(1.0 - 0.995 * 0.995)
    base_emb[2, 2] = 1.0
    for k in range(3, 16):
        base_emb[k, k] = 1.0
    base_emb_fp16 = base_emb.astype(np.float16)

    def _f15(m: int, f2_zeros: Tuple[int, ...] = (), f4_val: float = 0.5, f5_val: float = 0.8) -> np.ndarray:
        arr = np.full((m, 5), 0.4, dtype=np.float32)
        arr[:, 1] = 0.25  # f2
        arr[:, 3] = f4_val  # f4
        arr[:, 4] = f5_val  # f5
        for idx in f2_zeros:
            if 0 <= idx < m:
                arr[idx, 1] = 0.0
        return arr

    # День 0 (train): 3 ленты, строят совместную встречаемость (100, 101) и (102, 103)
    t_d0_a = BASE_TS_DAY0 + 128 * 10
    t_d0_b = BASE_TS_DAY0 + 128 * 20
    # День 1 (train): 3 ленты (в т.ч. user 777 и anon 0), несортированный порядок на диске
    t_d1_a = BASE_TS_DAY0 + SEC_PER_DAY + 128 * 5
    t_d1_b = BASE_TS_DAY0 + SEC_PER_DAY + 128 * 15
    # День 2 (train): +25h и +73h проверки
    t_d2_a = BASE_TS_DAY0 + 2 * SEC_PER_DAY + 128 * 10

    # День 4 (val_early): t_cut = t_val_e1
    t_val_e0 = BASE_TS_DAY0 + 4 * SEC_PER_DAY + 128 * 10
    t_val_e1 = BASE_TS_DAY0 + 4 * SEC_PER_DAY + 128 * 40  # +1.07h после t_val_e0
    # День 5 (val_late): строго позже val_early
    t_val_l0 = BASE_TS_DAY0 + 5 * SEC_PER_DAY + 128 * 10
    # День 6 (test)
    t_te_0 = BASE_TS_DAY0 + 6 * SEC_PER_DAY + 128 * 10
    t_te_1 = BASE_TS_DAY0 + 6 * SEC_PER_DAY + 128 * 50

    # Намеренно несортированный порядок feed_ts в train!
    train_feeds = [
        # f0: день 1 (идёт на диске раньше дня 0!)
        {
            "feed_id": 1001,
            "feed_ts": t_d1_a,
            "user_id": 777,
            "cand_item_id": [100, 200, 300],
            "cand_cat_id": [5, 5, 10],
            "cand_emb_idx": [0, 2, -1],
            "cand_f1_f5": _f15(3, f2_zeros=(1,), f4_val=0.6, f5_val=0.7),
            "hist_item_id": [101, 100, 102],
            "hist_cat_id": [5, 5, 10],
            "hist_emb_idx": [1, 0, -1],
            "hist_event_type": [2, 1, 2],
            "hist_source": [0, 1, 0],
        },
        # f1: день 0 — история содержит (100, 101) с сильным событием
        {
            "feed_id": 1000,
            "feed_ts": t_d0_a,
            "user_id": 111,
            "cand_item_id": [100, 101],
            "cand_cat_id": [5, 5],
            "cand_emb_idx": [0, 1],
            "cand_f1_f5": _f15(2, f4_val=0.3, f5_val=0.9),
            "hist_item_id": [100, 101, 100],  # дубль 100 внутри одной ленты
            "hist_cat_id": [5, 5, 5],
            "hist_emb_idx": [0, 1, 0],
            "hist_event_type": [1, 2, 2],
            "hist_source": [0, 0, 1],
        },
        # f2: день 0 — ещё одна лента с (100, 101) и (102, 103) -> df >= 2 для 100, 101
        {
            "feed_id": 1002,
            "feed_ts": t_d0_b,
            "user_id": 0,  # АНОНИМНЫЙ пользователь!
            "cand_item_id": [500, 501],
            "cand_cat_id": [7, 7],
            "cand_emb_idx": [0, 1],
            "cand_f1_f5": _f15(2, f2_zeros=(0,)),
            "hist_item_id": [100, 101, 102, 103],
            "hist_cat_id": [5, 5, 10, 10],
            "hist_emb_idx": [0, 1, -1, 2],
            "hist_event_type": [2, 2, 1, 1],
            "hist_source": [0, 0, 1, 1],
        },
        # f3: день 0 — ещё одна лента с (102, 103) -> df >= 2 для 102, 103
        {
            "feed_id": 1003,
            "feed_ts": t_d0_b,  # тот же feed_ts, что и f2!
            "user_id": 222,
            "cand_item_id": [102],  # M == 1!
            "cand_cat_id": [10],
            "cand_emb_idx": [2],
            "cand_f1_f5": _f15(1),
            "hist_item_id": [102, 103],
            "hist_cat_id": [10, 10],
            "hist_emb_idx": [-1, 2],
            "hist_event_type": [1, 2],
            "hist_source": [0, 0],
        },
        # f4: день 1 — H == 0 (пустая история) + анонимный пользователь с тем же товаром 500
        {
            "feed_id": 1004,
            "feed_ts": t_d1_b,
            "user_id": 0,  # АНОНИМНЫЙ пользователь!
            "cand_item_id": [500, 501, 100],
            "cand_cat_id": [7, 7, 5],
            "cand_emb_idx": [0, 1, -1],
            "cand_f1_f5": _f15(3),
            "hist_item_id": [],
            "hist_cat_id": [],
            "hist_emb_idx": [],
            "hist_event_type": [],
            "hist_source": [],
        },
        # f5: день 2 — повтор user 777 (+24h..72h после f0) и свежая история с холодным кандидатом 900
        {
            "feed_id": 1005,
            "feed_ts": t_d2_a,
            "user_id": 777,
            "cand_item_id": [100, 101, 300],
            "cand_cat_id": [5, 5, 10],
            "cand_emb_idx": [1, 0, -1],  # emb 1 имеет cos > 0.95 к emb 0 из f0!
            "cand_f1_f5": _f15(3, f4_val=0.7, f5_val=0.5),
            "hist_item_id": [100, 101],
            "hist_cat_id": [5, 5],
            "hist_emb_idx": [0, 1],
            "hist_event_type": [2, 2],
            "hist_source": [0, 0],
        },
    ]

    # val: 5 ранних лент (по 1 на каждый d36 fold 0..4) + 2 поздние ленты (таргеты строго 0!)
    # Несортированный feed_ts на диске!
    val_feeds = [
        # vf0 (early, fold 0, W4): t_val_e1 — целевая лента для теста каузальности!
        # user_id=777 уже был в train (f0, f5) И в val (vf1 при t_val_e0 < t_val_e1)
        {
            "feed_id": 2001,
            "feed_ts": t_val_e1,
            "user_id": 777,
            "cand_item_id": [900, 100, 901, 300],  # 900 холодный (был в vf1!), 100 тёплый, 901 новый
            "cand_cat_id": [5, 5, 8, 10],
            "cand_emb_idx": [1, 0, 2, -1],
            "cand_f1_f5": _f15(4, f2_zeros=(2,), f4_val=0.8, f5_val=0.6),
            "hist_item_id": [101, 102],
            "hist_cat_id": [5, 10],
            "hist_emb_idx": [1, -1],
            "hist_event_type": [2, 1],
            "hist_source": [0, 0],
            "cand_target": [1, 0, 0, 0],
        },
        # vf1 (early, fold 1): t_val_e0 (< t_val_e1) — раньше vf0 в тот же день!
        {
            "feed_id": 2000,
            "feed_ts": t_val_e0,
            "user_id": 777,
            "cand_item_id": [900, 902, 102],
            "cand_cat_id": [5, 8, 10],
            "cand_emb_idx": [0, 3, 2],
            "cand_f1_f5": _f15(3, f4_val=0.4, f5_val=0.9),
            "hist_item_id": [900, 100],
            "hist_cat_id": [5, 5],
            "hist_emb_idx": [0, 0],
            "hist_event_type": [2, 1],
            "hist_source": [0, 0],
            "cand_target": [1, 0, 0],
        },
        # vf2 (early, fold 2): t_val_e1 (ТОТ ЖЕ feed_ts, что и vf0! Мутируется при mutate_future=True)
        {
            "feed_id": 2002,
            "feed_ts": t_val_e1,
            "user_id": 777,  # тот же user_id и тот же feed_ts, что и vf0!
            "cand_item_id": [900, 901, 100] if not mutate_future else [900, 9999, 9998],
            "cand_cat_id": [5, 8, 5],
            "cand_emb_idx": [0, 1, 2] if not mutate_future else [5, 6, 7],
            "cand_f1_f5": _f15(3),
            "hist_item_id": [901, 100] if not mutate_future else [900, 901, 9999, 101],
            "hist_cat_id": [8, 5] if not mutate_future else [5, 8, 9, 5],
            "hist_emb_idx": [1, 0] if not mutate_future else [5, 6, 7, 8],
            "hist_event_type": [2, 2] if not mutate_future else [2, 2, 2, 2],
            "hist_source": [0, 0] if not mutate_future else [0, 0, 0, 0],
            "cand_target": [0, 1, 0],
        },
        # vf3 (early, fold 3): анонимный user_id == 0 с повтором 500, 501
        {
            "feed_id": 2003,
            "feed_ts": t_val_e1,
            "user_id": 0,
            "cand_item_id": [500, 501, 100],
            "cand_cat_id": [7, 7, 5],
            "cand_emb_idx": [0, 1, 0],
            "cand_f1_f5": _f15(3, f2_zeros=(0, 2)),
            "hist_item_id": [100],  # проверка самосовпадения h == c для кандидата 100!
            "hist_cat_id": [5],
            "hist_emb_idx": [0],
            "hist_event_type": [2],
            "hist_source": [0],
            "cand_target": [1, 0, 0],
        },
        # vf4 (early, fold 4, W4_clean): H == 0, холодные кандидаты
        {
            "feed_id": 2004,
            "feed_ts": t_val_e1,
            "user_id": 888,
            "cand_item_id": [900, 905, 906],
            "cand_cat_id": [5, 9, 9],
            "cand_emb_idx": [0, -1, 4],
            "cand_f1_f5": _f15(3),
            "hist_item_id": [],
            "hist_cat_id": [],
            "hist_emb_idx": [],
            "hist_event_type": [],
            "hist_source": [],
            "cand_target": [1, 0, 0],
        },
        # vf5 (late): строго позже val_early, таргет строго 0! Мутируется при mutate_future=True
        {
            "feed_id": 2005,
            "feed_ts": t_val_l0,
            "user_id": 777,
            "cand_item_id": [900, 100] if not mutate_future else [900, 100, 9997],
            "cand_cat_id": [5, 5] if not mutate_future else [5, 5, 5],
            "cand_emb_idx": [0, 1] if not mutate_future else [8, 9, 10],
            "cand_f1_f5": _f15(2 if not mutate_future else 3),
            "hist_item_id": [900, 901, 100] if not mutate_future else [9997, 9998, 900, 901, 100],
            "hist_cat_id": [5, 8, 5] if not mutate_future else [5, 8, 5, 8, 5],
            "hist_emb_idx": [0, 1, 0] if not mutate_future else [8, 9, 0, 1, 0],
            "hist_event_type": [2, 2, 1] if not mutate_future else [2, 2, 2, 2, 2],
            "hist_source": [0, 0, 0] if not mutate_future else [0, 0, 0, 0, 0],
            "cand_target": [0, 0] if not mutate_future else [0, 0, 0],
        },
        # vf6 (late): анонимная поздняя лента, таргет строго 0!
        {
            "feed_id": 2006,
            "feed_ts": t_val_l0,
            "user_id": 0,
            "cand_item_id": [500, 900],
            "cand_cat_id": [7, 5],
            "cand_emb_idx": [0, 1],
            "cand_f1_f5": _f15(2),
            "hist_item_id": [900, 101],
            "hist_cat_id": [5, 5],
            "hist_emb_idx": [1, 1],
            "hist_event_type": [2, 2],
            "hist_source": [0, 0],
            "cand_target": [0, 0],
        },
    ]

    test_feeds = [
        # tf0: день 6, повтор user_id=777 и холодный 900 (был в val!)
        {
            "feed_id": 3000,
            "feed_ts": t_te_0,
            "user_id": 777,
            "cand_item_id": [900, 100, 950],
            "cand_cat_id": [5, 5, 11],
            "cand_emb_idx": [1, 0, -1],
            "cand_f1_f5": _f15(3),
            "hist_item_id": [101, 900] if not mutate_future else [9991, 9992, 101],
            "hist_cat_id": [5, 5] if not mutate_future else [5, 5, 5],
            "hist_emb_idx": [1, 0] if not mutate_future else [4, 5, 1],
            "hist_event_type": [2, 2] if not mutate_future else [2, 2, 2],
            "hist_source": [0, 0] if not mutate_future else [0, 0, 0],
        },
        # tf1: день 6, анонимный user_id == 0
        {
            "feed_id": 3001,
            "feed_ts": t_te_1,
            "user_id": 0,
            "cand_item_id": [500, 950],
            "cand_cat_id": [7, 11],
            "cand_emb_idx": [0, 2],
            "cand_f1_f5": _f15(2),
            "hist_item_id": [950],
            "hist_cat_id": [11],
            "hist_emb_idx": [2],
            "hist_event_type": [1],
            "hist_source": [0],
        },
    ]

    _write_split(root / "train", train_feeds, base_emb_fp16, write_val_early_target=False)
    _write_split(root / "val", val_feeds, base_emb_fp16, write_val_early_target=True)
    _write_split(root / "test", test_feeds, base_emb_fp16, write_val_early_target=False)

    # Создаём val_meta.npz
    early_mask = np.array([True, True, True, True, True, False, False], dtype=np.bool_)
    is_w4 = np.array([True, False, False, False, True, False, False], dtype=np.bool_)
    is_w4_clean = np.array([False, False, False, False, True, False, False], dtype=np.bool_)
    d36_fold = np.array([0, 1, 2, 3, 4, 0, 1], dtype=np.int8)
    feed_len = np.array([len(f["cand_item_id"]) for f in val_feeds], dtype=np.int32)
    hist_len = np.array([len(f["hist_item_id"]) for f in val_feeds], dtype=np.int32)
    np.savez(
        root / "val_meta.npz",
        early_mask=early_mask,
        late_mask=~early_mask,
        is_w4=is_w4,
        is_w4_clean=is_w4_clean,
        feed_len=feed_len,
        hist_len=hist_len,
        cold_share=np.where(is_w4, 0.75, 0.1).astype(np.float32),
        cold_share_all=np.where(is_w4, 0.75, 0.1).astype(np.float32),
        user_cold=is_w4_clean,
        d36_fold=d36_fold,
    )

    return {
        "t_val_e0": t_val_e0,
        "t_val_e1": t_val_e1,
        "t_d0_a": t_d0_a,
        "t_d1_a": t_d1_a,
        "t_d2_a": t_d2_a,
    }


class TestTrackAFreshLF(unittest.TestCase):
    def test_strict_causality_bitwise_invariance(self) -> None:
        """(a) Мутация пулов/историй/эмбеддингов в t >= t_cut (включая тот же бакет feed_ts)
        должна давать ПОБИТОВО ИДЕНТИЧНЫЙ выход для всех немодифицированных лент <= t_cut."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            d_orig = tmp_path / "data_orig"
            d_mut = tmp_path / "data_mut"
            o_orig = tmp_path / "out_orig"
            o_mut = tmp_path / "out_mut"

            _build_base_synthetic_dataset(d_orig, mutate_future=False)
            _build_base_synthetic_dataset(d_mut, mutate_future=True)

            run_pipeline(
                data_dir=d_orig,
                out_dir=o_orig,
                device="cpu",
                skip_eval=True,
                verbose=False,
            )
            run_pipeline(
                data_dir=d_mut,
                out_dir=o_mut,
                device="cpu",
                skip_eval=True,
                verbose=False,
            )

            # Весь train (t < t_val_e1) обязан совпасть побитово
            tr_a = np.load(o_orig / "fresh_lf_train.npy")
            tr_b = np.load(o_mut / "fresh_lf_train.npy")
            self.assertTrue(
                np.array_equal(tr_a.view(np.uint32), tr_b.view(np.uint32)),
                "Train features changed when future val/test data were mutated!",
            )

            # В val ленты vf0 (t_val_e1, тот же бакет что и мутированная vf2!),
            # vf1 (t_val_e0 < t_val_e1), vf3 (t_val_e1), vf4 (t_val_e1) обязаны совпасть ПОБИТОВО!
            val_indptr = np.load(d_orig / "val" / "feed_indptr.npy")
            va_a = np.load(o_orig / "fresh_lf_val.npy")
            va_b = np.load(o_mut / "fresh_lf_val.npy")

            for f_idx in (0, 1, 3, 4):
                s, e = int(val_indptr[f_idx]), int(val_indptr[f_idx + 1])
                self.assertTrue(
                    np.array_equal(
                        va_a[s:e].view(np.uint32), va_b[s:e].view(np.uint32)
                    ),
                    f"Causality violation on val feed {f_idx}: features changed after mutating t >= t_feed!",
                )

    def test_anon_user_zero_guard_and_real_user_fatigue(self) -> None:
        """(b) user_id == 0 всегда имеет нулевую усталость и is_anon_user == 1.0;
        user_id > 0 получает точные счётчики повторов, категорий и cos > 0.95."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            d_dir = tmp_path / "data"
            o_dir = tmp_path / "out"
            _build_base_synthetic_dataset(d_dir, mutate_future=False)

            run_pipeline(
                data_dir=d_dir,
                out_dir=o_dir,
                device="cpu",
                skip_eval=True,
                verbose=False,
            )

            b4_s, b4_e = BLOCK4_SLICE
            z_imp72 = FEATURE_INDEX["user_prev_imp_72h_feed_z"]
            p_imp72 = FEATURE_INDEX["user_prev_imp_72h_feed_pct"]

            for split in ("train", "val", "test"):
                uid = np.load(d_dir / split / "user_id.npy")
                indptr = np.load(d_dir / split / "feed_indptr.npy")
                feats = np.load(o_dir / f"fresh_lf_{split}.npy")

                for f in range(len(uid)):
                    s, e = int(indptr[f]), int(indptr[f + 1])
                    if uid[f] == 0:
                        self.assertTrue(
                            np.all(feats[s:e, IS_ANON_USER_IDX] == 1.0),
                            f"is_anon_user != 1.0 for user_id==0 in {split} feed {f}",
                        )
                        self.assertTrue(
                            np.all(feats[s:e, b4_s:b4_e] == 0.0),
                            f"Non-zero fatigue for user_id==0 in {split} feed {f}!",
                        )
                        self.assertTrue(np.all(feats[s:e, z_imp72] == 0.0))
                        self.assertTrue(np.all(feats[s:e, p_imp72] == 0.0))
                    else:
                        self.assertTrue(np.all(feats[s:e, IS_ANON_USER_IDX] == 0.0))

            # Проверяем точные значения для повторного user_id=777 на val vf0 (t_val_e1):
            # Предыдущие ленты user 777: train f0 (d1, ~72h+ -> вне 72ч), train f5 (d2, ~48h -> в 72ч, вне 24ч),
            # val vf1 (t_val_e0, ~1.07h -> в 24ч и 72ч).
            # Кандидаты vf0: [900 (cat 5, emb 1), 100 (cat 5, emb 0), 901 (cat 8, emb 2), 300 (cat 10, emb -1)]
            va = np.load(o_dir / "fresh_lf_val.npy")
            val_indptr = np.load(d_dir / "val" / "feed_indptr.npy")
            s0, e0 = int(val_indptr[0]), int(val_indptr[1])
            vf0 = va[s0:e0]

            # Все кандидаты vf0 видят user_has_prev_feed == 1.0
            self.assertTrue(np.all(vf0[:, FEATURE_INDEX["user_has_prev_feed"]] == 1.0))
            self.assertTrue(np.all(vf0[:, FEATURE_INDEX["log1p_time_since_prev_feed_h"]] > 0.0))

            # Кандидат 0 (item 900): был 1 раз в vf1 (24h=1, 72h=1, all=1)
            self.assertEqual(vf0[0, FEATURE_INDEX["user_prev_imp_24h"]], 1.0)
            self.assertEqual(vf0[0, FEATURE_INDEX["user_prev_imp_72h"]], 1.0)
            self.assertEqual(vf0[0, FEATURE_INDEX["user_prev_imp_all"]], 1.0)
            # emb 1 имеет cos > 0.95 к emb 0 (vf1: 1 шт в 24ч; f5: emb 1 + emb 0 = 2 шт в 72ч; f0: emb 0 = 1 шт в all)
            self.assertEqual(vf0[0, FEATURE_INDEX["user_prev_neardup95_24h"]], 1.0)
            self.assertEqual(vf0[0, FEATURE_INDEX["user_prev_neardup95_72h"]], 3.0)
            self.assertEqual(vf0[0, FEATURE_INDEX["user_prev_neardup95_all"]], 4.0)
            self.assertGreater(vf0[0, FEATURE_INDEX["user_max_prev_cos_72h"]], 0.99)

            # Кандидат 1 (item 100): был в f0 (>72ч) и f5 (в 72ч, >24ч), не был в vf1 -> 24h=0, 72h=1, all=2
            self.assertEqual(vf0[1, FEATURE_INDEX["user_prev_imp_24h"]], 0.0)
            self.assertEqual(vf0[1, FEATURE_INDEX["user_prev_imp_72h"]], 1.0)
            self.assertEqual(vf0[1, FEATURE_INDEX["user_prev_imp_all"]], 2.0)

            # Кандидат 3 (item 300, emb_idx == -1): точный повтор all=2 (f0, f5), 72h=1, но near-dup/cos СТРОГО 0.0!
            self.assertEqual(vf0[3, FEATURE_INDEX["user_prev_imp_72h"]], 1.0)
            self.assertEqual(vf0[3, FEATURE_INDEX["user_prev_imp_all"]], 2.0)
            self.assertEqual(vf0[3, FEATURE_INDEX["user_prev_neardup95_24h"]], 0.0)
            self.assertEqual(vf0[3, FEATURE_INDEX["user_prev_neardup95_72h"]], 0.0)
            self.assertEqual(vf0[3, FEATURE_INDEX["user_prev_neardup95_all"]], 0.0)
            self.assertEqual(vf0[3, FEATURE_INDEX["user_max_prev_cos_72h"]], 0.0)

    def test_missing_emb_empty_hist_single_cand_and_f2_zero(self) -> None:
        """(c) Проверка emb_idx == -1, H == 0, M == 1, f2 == 0.0, tie-safe feed_pct и 0 NaN/Inf."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            d_dir = tmp_path / "data"
            o_dir = tmp_path / "out"
            _build_base_synthetic_dataset(d_dir, mutate_future=False)

            run_pipeline(
                data_dir=d_dir,
                out_dir=o_dir,
                device="cpu",
                skip_eval=True,
                verbose=False,
            )

            for split in ("train", "val", "test"):
                feats = np.load(o_dir / f"fresh_lf_{split}.npy")
                self.assertEqual(feats.dtype, np.float32)
                self.assertEqual(feats.shape[1], N_FEATURES)
                self.assertTrue(np.all(np.isfinite(feats)), f"NaN/Inf in {split}!")

            # Проверка M == 1 (train f3): все feed_z и feed_pct == 0.0
            tr = np.load(o_dir / "fresh_lf_train.npy")
            tr_indptr = np.load(d_dir / "train" / "feed_indptr.npy")
            s3, e3 = int(tr_indptr[3]), int(tr_indptr[4])
            self.assertEqual(e3 - s3, 1)
            self.assertTrue(np.all(tr[s3:e3, 35:45] == 0.0))

            # Проверка H == 0 (train f4 и val vf4): весь Блок 2 == 0.0
            s4, e4 = int(tr_indptr[4]), int(tr_indptr[5])
            self.assertTrue(np.all(tr[s4:e4, BLOCK2_SLICE[0] : BLOCK2_SLICE[1]] == 0.0))

            va = np.load(o_dir / "fresh_lf_val.npy")
            va_indptr = np.load(d_dir / "val" / "feed_indptr.npy")
            sv4, ev4 = int(va_indptr[4]), int(va_indptr[5])
            self.assertTrue(np.all(va[sv4:ev4, BLOCK2_SLICE[0] : BLOCK2_SLICE[1]] == 0.0))

            # Проверка f2_is_zero на val vf3 (f2_zeros=(0, 2) из 3 кандидатов)
            sv3, ev3 = int(va_indptr[3]), int(va_indptr[4])
            np.testing.assert_array_equal(
                va[sv3:ev3, F2_IS_ZERO_IDX], np.array([1.0, 0.0, 1.0], dtype=np.float32)
            )

            # Проверка tie-safe feed_pct: на vf4 все кандидаты имеют log1p_pool_cnt_24h = [log1p(1), 0, 0]
            # два нулевых кандидата ДОЛЖНЫ иметь одинаковый midrank pct = 0.5 / 2 = 0.25!
            p_pool = FEATURE_INDEX["log1p_pool_cnt_24h_feed_pct"]
            self.assertAlmostEqual(float(va[sv4 + 1, p_pool]), float(va[sv4 + 2, p_pool]), places=6)
            self.assertAlmostEqual(float(va[sv4 + 1, p_pool]), 0.25, places=6)
            self.assertAlmostEqual(float(va[sv4 + 0, p_pool]), 1.0, places=6)

    def test_daily_graph_svd_and_self_exclusion(self) -> None:
        """(d) Проверка дневного < d графа X_hist_fresh + SVD-128 и исключения h == c."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            d_dir = tmp_path / "data"
            o_dir = tmp_path / "out"
            _build_base_synthetic_dataset(d_dir, mutate_future=False)

            run_pipeline(
                data_dir=d_dir,
                out_dir=o_dir,
                device="cpu",
                skip_eval=True,
                verbose=False,
            )

            tr = np.load(o_dir / "fresh_lf_train.npy")
            tr_indptr = np.load(d_dir / "train" / "feed_indptr.npy")

            # День 0 (train f1, f2, f3): нет завершённых дней < d -> весь Блок 2 строго 0.0!
            for f_day0 in (1, 2, 3):
                s, e = int(tr_indptr[f_day0]), int(tr_indptr[f_day0 + 1])
                self.assertTrue(
                    np.all(tr[s:e, BLOCK2_SLICE[0] : BLOCK2_SLICE[1]] == 0.0),
                    f"Day 0 feed {f_day0} leaked Block 2 graph features!",
                )

            # День 1 (train f0): кандидат 0 (item 100) имеет историю [101, 100, 102].
            # На дне 0 пары (100, 101) встречались вместе в 2 лентах (f1 и f2, веса 2 и 2 -> cooc_cos == 1.0)!
            s0, e0 = int(tr_indptr[0]), int(tr_indptr[1])
            self.assertEqual(tr[s0, FEATURE_INDEX["fresh_has_pair"]], 1.0)
            self.assertEqual(tr[s0, FEATURE_INDEX["fresh_has_svd"]], 1.0)
            self.assertAlmostEqual(
                float(tr[s0, FEATURE_INDEX["fresh_cooc_cos_max"]]), 1.0, places=5
            )
            self.assertGreater(float(tr[s0, FEATURE_INDEX["fresh_svd128_cos_max"]]), 0.5)
            self.assertGreater(float(tr[s0, FEATURE_INDEX["fresh_svd128_dot_max"]]), 0.0)

            # Проверка строгого h != c на val vf3: кандидат 2 — item 100, единственная история — [100]!
            va = np.load(o_dir / "fresh_lf_val.npy")
            va_indptr = np.load(d_dir / "val" / "feed_indptr.npy")
            sv3 = int(va_indptr[3])
            cand100_row = sv3 + 2
            self.assertEqual(va[cand100_row, FEATURE_INDEX["fresh_cooc_cos_max"]], 0.0)
            self.assertEqual(va[cand100_row, FEATURE_INDEX["fresh_has_pair"]], 0.0)
            self.assertEqual(va[cand100_row, FEATURE_INDEX["fresh_has_svd"]], 0.0)
            self.assertEqual(va[cand100_row, FEATURE_INDEX["fresh_svd128_cos_max"]], 0.0)

    def test_end_to_end_manifest_eval_log_and_smoke_mode(self) -> None:
        """(e) Полный прогон: float32, manifest, causal_audit, eval_report, tA_log.md, --max-train-feeds."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            d_dir = tmp_path / "data"
            o_dir = tmp_path / "out"
            log_file = tmp_path / "logs" / "tA_log.md"
            _build_base_synthetic_dataset(d_dir, mutate_future=False)

            # Убеждаемся, что train/cand_target.npy и val/cand_target_locked_full.npy вообще отсутствуют
            self.assertFalse((d_dir / "train" / "cand_target.npy").exists())
            self.assertFalse((d_dir / "val" / "cand_target_locked_full.npy").exists())

            res = run_pipeline(
                data_dir=d_dir,
                out_dir=o_dir,
                log_path=log_file,
                device="cpu",
                skip_eval=False,
                verbose=False,
            )

            # Проверяем manifest.json
            manifest = json.loads((o_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["dtype"], "float32")
            self.assertEqual(manifest["n_features"], N_FEATURES)
            self.assertEqual(manifest["feature_names"], list(FEATURE_NAMES))
            self.assertEqual(manifest["is_anon_user_index"], IS_ANON_USER_IDX)
            self.assertEqual(manifest["coverage_flags"], list(COVERAGE_FLAGS))
            self.assertFalse(manifest["causality"]["target_opened_during_feature_build"])
            self.assertFalse(manifest["causality"]["late_labels_used"])
            for sp in ("train", "val", "test"):
                self.assertEqual(manifest["splits"][sp]["nan_inf_count"], 0)
                self.assertEqual(manifest["splits"][sp]["dtype"], "float32")

            # Проверяем causal_audit.json
            audit = json.loads((o_dir / "causal_audit.json").read_text(encoding="utf-8"))
            self.assertFalse(audit["late_labels_used"])
            self.assertFalse(audit["target_opened"])
            self.assertIn("val_early_w4_cold_vs_train_cands", audit["cold_coverage"])
            self.assertIn("test_cold_vs_train_cands", audit["cold_coverage"])
            # Холодный товар 900 на test встречался в val -> fresh_all_any > 0!
            self.assertGreater(
                audit["cold_coverage"]["test_cold_vs_train_cands"]["fresh_all_any"], 0.0
            )

            # Проверяем eval_report.json
            ev = json.loads((o_dir / "eval_report.json").read_text(encoding="utf-8"))
            self.assertFalse(ev["late_labels_used"])
            self.assertEqual(ev["n_early_feeds"], 5)
            self.assertEqual(len(ev["per_feature_retrieval"]), N_FEATURES)
            self.assertIn("fresh_svd128_only", ev["d36_oof_ridge_checks"])
            self.assertIn("f1_f5_plus_fresh_lf_all_vs_f1_f5", ev["d36_oof_ridge_checks"])

            # Проверяем tA_log.md
            self.assertTrue(log_file.exists())
            md_text = log_file.read_text(encoding="utf-8")
            self.assertIn("tA_fresh_lf", md_text)
            self.assertIn("fresh_svd128_only", md_text)

            # Проверяем --max-train-feeds smoke mode
            o_smoke = tmp_path / "out_smoke"
            run_pipeline(
                data_dir=d_dir,
                out_dir=o_smoke,
                device="cpu",
                max_train_feeds=3,
                skip_eval=True,
                verbose=False,
            )
            tr_smoke = np.load(o_smoke / "fresh_lf_train.npy")
            tr_indptr = np.load(d_dir / "train" / "feed_indptr.npy")
            self.assertEqual(tr_smoke.shape, (int(tr_indptr[3]), N_FEATURES))
            m_smoke = json.loads((o_smoke / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(m_smoke["causality"]["is_smoke_run"])
            self.assertEqual(m_smoke["causality"]["max_train_feeds"], 3)
            self.assertIsNotNone(res["eval_report"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
