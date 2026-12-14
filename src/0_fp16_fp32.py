"""Волна 0: каркас конвертации сырых данных соревнования в memmap (Вариант А).

Стратегия точности (Вариант А):
- Тяжёлые эмбеддинги и массивы хранятся в float16 / int32 (без u8-квантования).
- Обучение нейросетей идёт в bfloat16.
- Табличные признаки (cand_f1_f5 и производные), логиты, TTA, стекинг и метрики
  считаются и сохраняются в float32 (с промежуточными расчётами в float64 при необходимости).

Инварианты:
- NUMPY_MADVISE_HUGEPAGE=0 выставляется в окружении.
- Строгое обнуление меток поздних 6 880 лент val в открытом файле cand_target_early_only.npy.
- Контроль RowMap через SHA-256 и подготовка данных для Data Forensics.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Dict

import numpy as np


def sha256_array(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    view = np.ascontiguousarray(arr)
    h.update(view.view(np.uint8).data)
    return h.hexdigest()


def verify_causality(train_ts: np.ndarray, val_early_ts: np.ndarray, val_late_ts: np.ndarray) -> Dict[str, int]:
    t_tr_max = int(np.max(train_ts))
    t_ve_min = int(np.min(val_early_ts))
    t_ve_max = int(np.max(val_early_ts))
    t_vl_min = int(np.min(val_late_ts))
    if not (t_tr_max < t_ve_min and t_ve_max < t_vl_min):
        raise AssertionError(
            f"Causality split broken: train_max={t_tr_max}, "
            f"val_early=[{t_ve_min}, {t_ve_max}], val_late_min={t_vl_min}"
        )
    return {
        "train_max_ts": t_tr_max,
        "val_early_min_ts": t_ve_min,
        "val_early_max_ts": t_ve_max,
        "val_late_min_ts": t_vl_min,
        "gap_train_to_val_sec": t_ve_min - t_tr_max,
    }


def lock_late_val_targets(
    full_targets: np.ndarray,
    feed_indptr: np.ndarray,
    early_mask: np.ndarray,
) -> np.ndarray:
    """Возвращает копию таргетов val с обнулёнными метками на поздних 6 880 лентах."""
    out = np.asarray(full_targets, dtype=np.int8).copy()
    for f in np.flatnonzero(~early_mask):
        s, e = int(feed_indptr[f]), int(feed_indptr[f + 1])
        out[s:e] = 0
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 0 raw-to-memmap preparation for avito_v2 (Variant A).")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/memmap"))
    args = parser.parse_args()

    os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raise NotImplementedError(
        "Подключите чтение локальных сырых файлов соревнования в data/raw/ "
        "согласно спецификации w0_foundation.md (Вариант А: эмбеддинги в float16, "
        "признаки/скоры в float32, выгрузка val_meta.npz, cand_target_early_only.npy и rowmap_sha256.json)."
    )


if __name__ == "__main__":
    main()