"""Wave 1 · Track E (`tE_pretrain`) — Label-Free History Encoder Pretraining."""

from __future__ import annotations

try:
    from .encoders import (
        HSTUBlock,
        HSTUHistoryEncoder,
        PreLNTransformerBlock,
        TransformerHistoryEncoder,
        build_history_encoder,
    )
except ImportError:  # pragma: no cover - allows static inspection without torch installed
    HSTUBlock = None  # type: ignore[assignment]
    HSTUHistoryEncoder = None  # type: ignore[assignment]
    PreLNTransformerBlock = None  # type: ignore[assignment]
    TransformerHistoryEncoder = None  # type: ignore[assignment]
    build_history_encoder = None  # type: ignore[assignment]

__all__ = [
    "PreLNTransformerBlock",
    "TransformerHistoryEncoder",
    "HSTUBlock",
    "HSTUHistoryEncoder",
    "build_history_encoder",
]
