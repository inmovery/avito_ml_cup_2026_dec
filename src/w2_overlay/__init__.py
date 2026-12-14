"""Локальная геометрия ленты (18 признаков F1/F2/S2) и разбиение на фолды по пользователю.

Планировались ещё `pos_clone` и `te_scalars`; в этом пакете они не были написаны.
Клон позиции показа реализован в `src/sigsearch/build.py` (группа `re_posclone`).
"""

from src.w2_overlay.folds_and_norms import (
    assign_user_folds,
    per_feed_iqr,
    per_feed_pct,
    per_feed_zscore_fast,
)
from src.w2_overlay.local_f1f2s2 import LOCAL_F1F2S2_NAMES, compute_local_f1f2s2_split

__all__ = [
    "LOCAL_F1F2S2_NAMES",
    "assign_user_folds",
    "compute_local_f1f2s2_split",
    "per_feed_iqr",
    "per_feed_pct",
    "per_feed_zscore_fast",
]
