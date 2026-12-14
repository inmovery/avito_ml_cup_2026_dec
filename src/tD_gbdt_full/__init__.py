"""Wave 1 · Track D (`tD_gbdt_full`): Full-Train GBDT Fleet + Clean Exposure Model."""

from __future__ import annotations

try:
    from src.tD_gbdt_full.exposure import ExposureModel
    from src.tD_gbdt_full.features import (
        FEATURE_NAMES,
        GROUP_A_NAMES,
        GROUP_B_NAMES,
        GROUP_C_NAMES,
        N_FEATURES,
        build_all_features,
    )
except ImportError:
    from exposure import ExposureModel
    from features import (
        FEATURE_NAMES,
        GROUP_A_NAMES,
        GROUP_B_NAMES,
        GROUP_C_NAMES,
        N_FEATURES,
        build_all_features,
    )

__all__ = [
    "ExposureModel",
    "FEATURE_NAMES",
    "GROUP_A_NAMES",
    "GROUP_B_NAMES",
    "GROUP_C_NAMES",
    "N_FEATURES",
    "build_all_features",
]
