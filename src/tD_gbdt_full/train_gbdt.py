"""Full-Train GBDT Fleet (CatBoost YetiRank GPU + LightGBM LambdaRank D-Init + XGBoost GPU rank:ndcg D-Init).

Wave 1 · Track D (`tD_gbdt_full`):
- Trains all three GBDT rankers on ALL 3,151,208 train feeds (246.7M rows, zero subsampling by default).
- Uses clean ExposureModel D-Init `init_score = log(e_hat)` strictly on `train` ONLY (`val`/`test` = 0).
- Strictly obeys the late-val lock: ONLY opens `data/memmap/val/cand_target_early_only.npy`
  and monitors/evaluates early 7,543 val feeds via `src/eval_ndcg.py`.
- Optimizes non-negative blend weights on `per_feed_zscore` of early val ONLY with 5-fold D36 OOF check.
- Saves models, float32 val/test predictions, `data/tD/eval_report.json`, `data/tD/feature_names.json`,
  and `docs/logs/tD_log.md`, then prints `CHAIN_DONE`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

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

try:
    from src.eval_ndcg import (
        ValMeta,
        assert_early_only,
        compute_feed_ndcg,
        evaluate_predictions,
        per_feed_zscore,
        save_report,
    )
    from src.tD_gbdt_full.exposure import ExposureModel
    from src.tD_gbdt_full.features import (
        FEATURE_NAMES,
        N_FEATURES,
        _as_ndarray_view,
        _close_memmap,
        build_all_features,
        save_feature_names,
    )
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.eval_ndcg import (
        ValMeta,
        assert_early_only,
        compute_feed_ndcg,
        evaluate_predictions,
        per_feed_zscore,
        save_report,
    )
    from src.tD_gbdt_full.exposure import ExposureModel
    from src.tD_gbdt_full.features import (
        FEATURE_NAMES,
        N_FEATURES,
        _as_ndarray_view,
        _close_memmap,
        build_all_features,
        save_feature_names,
    )


ALL_MODELS: Tuple[str, ...] = ("catboost", "lightgbm", "xgboost")
MODEL_SHORT: Dict[str, str] = {
    "catboost": "cb",
    "lightgbm": "lgb",
    "xgboost": "xgb",
}


# ---------------------------------------------------------------------------
# Hardware & data helpers
# ---------------------------------------------------------------------------


def _has_cuda_gpu() -> bool:
    """Detects whether a CUDA GPU is available without requiring PyTorch."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return True
    except Exception:
        pass
    if shutil.which("nvidia-smi") is not None:
        try:
            proc = subprocess.run(
                ["nvidia-smi", "-L"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and b"GPU " in proc.stdout:
                return True
        except Exception:
            pass
    return False


def load_early_val_meta(memmap_dir: Path) -> ValMeta:
    """Loads ValMeta using STRICTLY `cand_target_early_only.npy` and enforces late lock."""
    val_dir = Path(memmap_dir) / "val"
    meta_npz = np.load(Path(memmap_dir) / "val_meta.npz")
    meta = ValMeta(
        feed_indptr=np.asarray(np.load(val_dir / "feed_indptr.npy", mmap_mode="r"), dtype=np.int64),
        item_id=np.asarray(np.load(val_dir / "cand_item_id.npy", mmap_mode="r"), dtype=np.int64),
        target=np.asarray(np.load(val_dir / "cand_target_early_only.npy", mmap_mode="r"), dtype=np.int8),
        early_mask=np.asarray(meta_npz["early_mask"], dtype=np.bool_),
        is_w4=np.asarray(meta_npz["is_w4"], dtype=np.bool_),
        is_w4_clean=np.asarray(meta_npz["is_w4_clean"], dtype=np.bool_),
        d36_fold=np.asarray(meta_npz["d36_fold"], dtype=np.int8),
    )
    assert_early_only(meta)
    return meta


def extract_early_val_subset(
    X_val: np.ndarray,
    meta: ValMeta,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extracts contiguous early-val-only rows (handles unsorted/interleaved early_mask)."""
    assert_early_only(meta)
    early_feeds = np.flatnonzero(meta.early_mask)
    feed_lens = np.diff(meta.feed_indptr)[early_feeds].astype(np.int32)
    n_early_rows = int(np.sum(feed_lens))
    n_feat = int(X_val.shape[1])

    X_early = np.empty((n_early_rows, n_feat), dtype=np.float32)
    y_early = np.empty(n_early_rows, dtype=np.float32)
    ptr = 0
    for f in early_feeds:
        s, e = int(meta.feed_indptr[f]), int(meta.feed_indptr[f + 1])
        m = e - s
        if m <= 0:
            continue
        X_early[ptr : ptr + m] = X_val[s:e]
        y_early[ptr : ptr + m] = meta.target[s:e]
        ptr += m

    qid_early = np.repeat(np.arange(len(early_feeds), dtype=np.uint32), feed_lens)
    return X_early, y_early, feed_lens, qid_early


def build_feed_aligned_chunks(
    feed_indptr: np.ndarray,
    n_feeds: int,
    target_chunk_rows: int,
) -> List[Tuple[int, int, int, int]]:
    """Splits feeds [0, n_feeds) into feed-aligned chunks (f0, f1, r0, r1) of ~target_chunk_rows."""
    chunks: List[Tuple[int, int, int, int]] = []
    f0 = 0
    while f0 < n_feeds:
        r0 = int(feed_indptr[f0])
        # Binary search for first feed boundary >= r0 + target_chunk_rows
        target_r = r0 + target_chunk_rows
        f1 = int(np.searchsorted(feed_indptr[: n_feeds + 1], target_r, side="left"))
        if f1 <= f0:
            f1 = f0 + 1
        if f1 > n_feeds:
            f1 = n_feeds
        r1 = int(feed_indptr[f1])
        chunks.append((f0, f1, r0, r1))
        f0 = f1
    return chunks


def _predict_chunked(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    chunk_rows: int = 250_000,
) -> np.ndarray:
    """Runs model inference in contiguous float32 row chunks and asserts finite outputs."""
    n_rows = int(X.shape[0])
    out = np.empty(n_rows, dtype=np.float32)
    for s in range(0, n_rows, chunk_rows):
        e = min(s + chunk_rows, n_rows)
        blk = np.ascontiguousarray(X[s:e], dtype=np.float32)
        pred = np.asarray(predict_fn(blk), dtype=np.float32).reshape(-1)
        if len(pred) != (e - s):
            raise RuntimeError(f"Prediction length mismatch: got {len(pred)}, expected {e - s}")
        out[s:e] = pred
    if not np.all(np.isfinite(out)):
        n_bad = int(np.count_nonzero(~np.isfinite(out)))
        raise RuntimeError(f"Model produced {n_bad} NaN/Inf predictions!")
    return out


# ---------------------------------------------------------------------------
# Model 1: CatBoost GPU (YetiRank)
# ---------------------------------------------------------------------------


def train_catboost_ranker(
    X_train: np.ndarray,
    y_train: np.ndarray,
    tr_feed_lens: np.ndarray,
    init_score_train: np.ndarray,
    X_val_early: np.ndarray,
    y_val_early: np.ndarray,
    val_early_lens: np.ndarray,
    X_val_all: np.ndarray,
    X_test: np.ndarray,
    out_dir: Path,
    seed: int = 951,
    iterations: int = 4000,
    depth: int = 7,
    learning_rate: float = 0.08,
    border_count: int = 128,
    task_type: str = "GPU",
    devices: Optional[str] = None,
    early_stopping_rounds: int = 200,
    metric_period: int = 50,
    predict_chunk_rows: int = 250_000,
    use_baseline: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Trains CatBoost YetiRank (GPU/CPU) on full train with graceful baseline fallback."""
    from catboost import CatBoostRanker, Pool  # type: ignore

    t0 = time.time()
    eff_task_type = ("GPU" if _has_cuda_gpu() else "CPU") if task_type.lower() == "auto" else task_type.upper()

    n_tr_rows = int(np.sum(tr_feed_lens))
    X_tr_view = _as_ndarray_view(X_train[:n_tr_rows])
    y_tr_f32 = np.asarray(y_train[:n_tr_rows], dtype=np.float32)
    gid_tr = np.repeat(np.arange(len(tr_feed_lens), dtype=np.int32), tr_feed_lens)
    gid_val = np.repeat(np.arange(len(val_early_lens), dtype=np.int32), val_early_lens)

    cb_params: Dict[str, object] = {
        "loss_function": "YetiRank",
        "eval_metric": "NDCG:top=10",
        "task_type": eff_task_type,
        "random_seed": int(seed),
        "iterations": int(iterations),
        "depth": int(depth),
        "learning_rate": float(learning_rate),
        "border_count": int(border_count),
        "metric_period": int(metric_period),
        "thread_count": -1,
        "allow_writing_files": False,
        "verbose": 100,
    }
    if eff_task_type == "GPU" and devices:
        cb_params["devices"] = devices

    used_baseline = False
    baseline_fallback_reason: Optional[str] = None
    model: Optional[CatBoostRanker] = None

    if use_baseline:
        try:
            print(
                f"[CatBoost] Building Pools (rows={n_tr_rows:,}, task={eff_task_type}, baseline=D-Init)...",
                flush=True,
            )
            tr_pool = Pool(
                data=X_tr_view,
                label=y_tr_f32,
                group_id=gid_tr,
                baseline=np.asarray(init_score_train[:n_tr_rows], dtype=np.float32),
            )
            # Val pool gets explicit all-zero baseline to match Pool schema (0 init_score on val!)
            val_pool = Pool(
                data=X_val_early,
                label=y_val_early,
                group_id=gid_val,
                baseline=np.zeros(len(y_val_early), dtype=np.float32),
            )
            model = CatBoostRanker(**cb_params)
            model.fit(
                tr_pool,
                eval_set=val_pool,
                use_best_model=True,
                early_stopping_rounds=int(early_stopping_rounds),
            )
            used_baseline = True
            del tr_pool, val_pool
        except Exception as exc:
            baseline_fallback_reason = f"{type(exc).__name__}: {exc}"
            print(
                f"[CatBoost] WARNING: YetiRank ({eff_task_type}) rejected baseline=init_score "
                f"({baseline_fallback_reason}). Falling back to training without baseline.",
                flush=True,
            )
            model = None
            gc.collect()

    if model is None:
        print(
            f"[CatBoost] Building Pools without baseline (rows={n_tr_rows:,}, task={eff_task_type})...",
            flush=True,
        )
        tr_pool = Pool(data=X_tr_view, label=y_tr_f32, group_id=gid_tr)
        val_pool = Pool(data=X_val_early, label=y_val_early, group_id=gid_val)
        model = CatBoostRanker(**cb_params)
        model.fit(
            tr_pool,
            eval_set=val_pool,
            use_best_model=True,
            early_stopping_rounds=int(early_stopping_rounds),
        )
        used_baseline = False
        del tr_pool, val_pool

    del gid_tr, gid_val, y_tr_f32
    gc.collect()

    model_path = Path(out_dir) / f"cb_s{seed}.cbm"
    model.save_model(str(model_path))

    # Inference on ALL val & test rows with ZERO baseline (D-Init removed at inference!)
    val_pred = _predict_chunked(lambda blk: model.predict(blk), X_val_all, chunk_rows=predict_chunk_rows)
    test_pred = _predict_chunked(lambda blk: model.predict(blk), X_test, chunk_rows=predict_chunk_rows)

    np.save(Path(out_dir) / f"val_pred_cb_s{seed}.npy", val_pred)
    np.save(Path(out_dir) / f"test_pred_cb_s{seed}.npy", test_pred)

    best_iter = model.get_best_iteration()
    info = {
        "model": "catboost",
        "loss_function": "YetiRank",
        "task_type": eff_task_type,
        "seed": int(seed),
        "iterations_max": int(iterations),
        "best_iteration": int(best_iter) if best_iter is not None else -1,
        "depth": int(depth),
        "learning_rate": float(learning_rate),
        "border_count": int(border_count),
        "used_baseline": used_baseline,
        "baseline_fallback_reason": baseline_fallback_reason,
        "model_path": str(model_path),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    del model
    gc.collect()
    return val_pred, test_pred, info


# ---------------------------------------------------------------------------
# Model 2: LightGBM (LambdaRank with D-Init)
# ---------------------------------------------------------------------------


def train_lightgbm_ranker(
    X_train: np.ndarray,
    y_train: np.ndarray,
    tr_feed_indptr: np.ndarray,
    n_tr_feeds: int,
    init_score_train: np.ndarray,
    X_val_early: np.ndarray,
    y_val_early: np.ndarray,
    val_early_lens: np.ndarray,
    X_val_all: np.ndarray,
    X_test: np.ndarray,
    out_dir: Path,
    seed: int = 951,
    num_boost_round: int = 3000,
    learning_rate: float = 0.05,
    num_leaves: int = 127,
    min_data_in_leaf: int = 200,
    feature_fraction: float = 0.8,
    bagging_fraction: float = 0.8,
    bagging_freq: int = 1,
    max_bin: int = 255,
    lambdarank_truncation_level: int = 30,
    early_stopping_rounds: int = 150,
    chunk_rows: int = 4_000_000,
    num_threads: int = -1,
    predict_chunk_rows: int = 250_000,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Trains LightGBM LambdaRank with train-only D-Init (`init_score = log(e_hat)`)."""
    import lightgbm as lgb  # type: ignore

    t0 = time.time()
    n_tr_rows = int(tr_feed_indptr[n_tr_feeds])
    tr_feed_lens = np.diff(tr_feed_indptr[: n_tr_feeds + 1]).astype(np.int32)
    y_tr_f32 = np.asarray(y_train[:n_tr_rows], dtype=np.float32)
    init_tr = np.asarray(init_score_train[:n_tr_rows], dtype=np.float32)

    params: Dict[str, object] = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [10, 50],
        "lambdarank_truncation_level": int(lambdarank_truncation_level),
        "learning_rate": float(learning_rate),
        "num_leaves": int(num_leaves),
        "min_data_in_leaf": int(min_data_in_leaf),
        "feature_fraction": float(feature_fraction),
        "bagging_fraction": float(bagging_fraction),
        "bagging_freq": int(bagging_freq),
        "max_bin": int(max_bin),
        "seed": int(seed),
        "feature_fraction_seed": int(seed),
        "bagging_seed": int(seed),
        "data_random_seed": int(seed),
        "num_threads": int(num_threads),
        "force_col_wise": True,
        "verbose": -1,
    }

    ds_params = {**params, "two_round": True}
    chunks = build_feed_aligned_chunks(tr_feed_indptr, n_tr_feeds, target_chunk_rows=chunk_rows)

    print(
        f"[LightGBM] Constructing Dataset (rows={n_tr_rows:,}, feeds={n_tr_feeds:,}, "
        f"chunks={len(chunks)}, D-Init=True)...",
        flush=True,
    )
    train_ds = None
    if len(chunks) > 1:
        try:
            mats = [_as_ndarray_view(X_train[r0:r1]) for (_, _, r0, r1) in chunks]
            train_ds = lgb.Dataset(
                data=mats,
                label=y_tr_f32,
                group=tr_feed_lens,
                init_score=init_tr,
                feature_name=list(FEATURE_NAMES),
                free_raw_data=True,
                params=ds_params,
            ).construct()
            del mats
        except Exception as exc:
            print(
                f"[LightGBM] Chunked Dataset fallback to direct memmap view ({type(exc).__name__}: {exc})",
                flush=True,
            )
            train_ds = None

    if train_ds is None:
        train_ds = lgb.Dataset(
            data=_as_ndarray_view(X_train[:n_tr_rows]),
            label=y_tr_f32,
            group=tr_feed_lens,
            init_score=init_tr,
            feature_name=list(FEATURE_NAMES),
            free_raw_data=True,
            params=ds_params,
        ).construct()

    del y_tr_f32, init_tr
    gc.collect()

    # Early val ONLY, with NO init_score (0 baseline)
    val_ds = lgb.Dataset(
        data=X_val_early,
        label=y_val_early,
        group=val_early_lens,
        reference=train_ds,
        free_raw_data=True,
        params=ds_params,
    ).construct()

    callbacks = [
        lgb.early_stopping(stopping_rounds=int(early_stopping_rounds), first_metric_only=False, verbose=True),
        lgb.log_evaluation(period=50),
    ]
    booster = lgb.train(
        params=params,
        train_set=train_ds,
        num_boost_round=int(num_boost_round),
        valid_sets=[val_ds],
        valid_names=["val_early"],
        callbacks=callbacks,
    )

    del train_ds, val_ds
    gc.collect()

    model_path = Path(out_dir) / f"lgb_s{seed}.txt"
    booster.save_model(str(model_path))

    best_it = booster.best_iteration if (booster.best_iteration and booster.best_iteration > 0) else None
    val_pred = _predict_chunked(
        lambda blk: booster.predict(blk, num_iteration=best_it),
        X_val_all,
        chunk_rows=predict_chunk_rows,
    )
    test_pred = _predict_chunked(
        lambda blk: booster.predict(blk, num_iteration=best_it),
        X_test,
        chunk_rows=predict_chunk_rows,
    )

    np.save(Path(out_dir) / f"val_pred_lgb_s{seed}.npy", val_pred)
    np.save(Path(out_dir) / f"test_pred_lgb_s{seed}.npy", test_pred)

    info = {
        "model": "lightgbm",
        "objective": "lambdarank",
        "used_d_init": True,
        "seed": int(seed),
        "num_boost_round_max": int(num_boost_round),
        "best_iteration": int(best_it) if best_it is not None else int(booster.current_iteration()),
        "num_leaves": int(num_leaves),
        "min_data_in_leaf": int(min_data_in_leaf),
        "learning_rate": float(learning_rate),
        "max_bin": int(max_bin),
        "lambdarank_truncation_level": int(lambdarank_truncation_level),
        "model_path": str(model_path),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    del booster
    gc.collect()
    return val_pred, test_pred, info


# ---------------------------------------------------------------------------
# Model 3: XGBoost GPU (`rank:ndcg` + D-Init via streaming QuantileDMatrix)
# ---------------------------------------------------------------------------


def _make_xgb_data_iter_class():
    import xgboost as xgb  # type: ignore

    class MemmapRankDataIter(xgb.DataIter):
        """Streams feed-aligned ~2M-row chunks from float32 memmaps into QuantileDMatrix."""

        def __init__(
            self,
            X: np.ndarray,
            y: np.ndarray,
            feed_indptr: np.ndarray,
            n_feeds: int,
            base_margin: Optional[np.ndarray] = None,
            chunk_rows: int = 2_000_000,
        ) -> None:
            super().__init__()
            self._X = X
            self._y = y
            self._feed_indptr = feed_indptr
            self._base_margin = base_margin
            self._chunks = build_feed_aligned_chunks(feed_indptr, n_feeds, target_chunk_rows=chunk_rows)
            self._it = 0

        def reset(self) -> None:
            self._it = 0

        def next(self, input_data) -> int:
            if self._it >= len(self._chunks):
                return 0
            f0, f1, r0, r1 = self._chunks[self._it]
            self._it += 1

            X_blk = np.ascontiguousarray(self._X[r0:r1], dtype=np.float32)
            y_blk = np.ascontiguousarray(self._y[r0:r1], dtype=np.float32)
            lens = np.diff(self._feed_indptr[f0 : f1 + 1]).astype(np.int64)
            qid_blk = np.repeat(np.arange(f0, f1, dtype=np.uint32), lens)

            kwargs: Dict[str, object] = {
                "data": X_blk,
                "label": y_blk,
                "qid": qid_blk,
            }
            if self._base_margin is not None:
                kwargs["base_margin"] = np.ascontiguousarray(self._base_margin[r0:r1], dtype=np.float32)
            input_data(**kwargs)
            return 1

    return MemmapRankDataIter


def train_xgboost_ranker(
    X_train: np.ndarray,
    y_train: np.ndarray,
    tr_feed_indptr: np.ndarray,
    n_tr_feeds: int,
    init_score_train: np.ndarray,
    X_val_early: np.ndarray,
    y_val_early: np.ndarray,
    qid_val_early: np.ndarray,
    X_val_all: np.ndarray,
    X_test: np.ndarray,
    out_dir: Path,
    seed: int = 951,
    num_boost_round: int = 3000,
    max_depth: int = 7,
    learning_rate: float = 0.05,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    max_bin: int = 256,
    device: str = "cuda",
    chunk_rows: int = 2_000_000,
    early_stopping_rounds: int = 150,
    predict_chunk_rows: int = 250_000,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Trains XGBoost rank:ndcg with D-Init using streaming QuantileDMatrix (low VRAM peak)."""
    import xgboost as xgb  # type: ignore

    t0 = time.time()
    eff_device = ("cuda" if _has_cuda_gpu() else "cpu") if device.lower() == "auto" else device.lower()

    xgb_major = int(str(getattr(xgb, "__version__", "2.0.0")).split(".")[0])
    params: Dict[str, object] = {
        "objective": "rank:ndcg",
        "eval_metric": ["ndcg@10", "ndcg@50"],
        "max_depth": int(max_depth),
        "learning_rate": float(learning_rate),
        "subsample": float(subsample),
        "colsample_bytree": float(colsample_bytree),
        "max_bin": int(max_bin),
        "seed": int(seed),
        "verbosity": 1,
    }
    if xgb_major >= 2:
        params["tree_method"] = "hist"
        params["device"] = eff_device
    else:
        params["tree_method"] = "gpu_hist" if eff_device == "cuda" else "hist"

    DataIterCls = _make_xgb_data_iter_class()
    train_iter = DataIterCls(
        X=X_train,
        y=y_train,
        feed_indptr=tr_feed_indptr,
        n_feeds=n_tr_feeds,
        base_margin=init_score_train,
        chunk_rows=int(chunk_rows),
    )

    n_tr_rows = int(tr_feed_indptr[n_tr_feeds])
    print(
        f"[XGBoost] Building streaming QuantileDMatrix (rows={n_tr_rows:,}, feeds={n_tr_feeds:,}, "
        f"chunks={len(train_iter._chunks)}, device={eff_device}, D-Init=True)...",
        flush=True,
    )
    dtrain = xgb.QuantileDMatrix(train_iter, max_bin=int(max_bin))
    # Early val ONLY, with NO base_margin (0 init_score)
    dval = xgb.DMatrix(
        np.ascontiguousarray(X_val_early, dtype=np.float32),
        label=np.ascontiguousarray(y_val_early, dtype=np.float32),
        qid=np.ascontiguousarray(qid_val_early, dtype=np.uint32),
    )

    evals_result: Dict[str, Dict[str, List[float]]] = {}
    booster = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=int(num_boost_round),
        evals=[(dval, "val_early")],
        early_stopping_rounds=int(early_stopping_rounds),
        evals_result=evals_result,
        verbose_eval=50,
    )

    del dtrain, dval, train_iter
    gc.collect()

    model_path = Path(out_dir) / f"xgb_s{seed}.ubj"
    booster.save_model(str(model_path))

    best_it = getattr(booster, "best_iteration", None)
    iter_range = (0, int(best_it) + 1) if best_it is not None else (0, 0)

    def _xgb_pred_blk(blk: np.ndarray) -> np.ndarray:
        try:
            return booster.inplace_predict(blk, iteration_range=iter_range)
        except Exception:
            return booster.predict(xgb.DMatrix(blk), iteration_range=iter_range)

    val_pred = _predict_chunked(_xgb_pred_blk, X_val_all, chunk_rows=predict_chunk_rows)
    test_pred = _predict_chunked(_xgb_pred_blk, X_test, chunk_rows=predict_chunk_rows)

    np.save(Path(out_dir) / f"val_pred_xgb_s{seed}.npy", val_pred)
    np.save(Path(out_dir) / f"test_pred_xgb_s{seed}.npy", test_pred)

    info = {
        "model": "xgboost",
        "objective": "rank:ndcg",
        "tree_method": params["tree_method"],
        "device": eff_device,
        "used_d_init": True,
        "seed": int(seed),
        "num_boost_round_max": int(num_boost_round),
        "best_iteration": int(best_it) if best_it is not None else int(num_boost_round - 1),
        "max_depth": int(max_depth),
        "learning_rate": float(learning_rate),
        "subsample": float(subsample),
        "colsample_bytree": float(colsample_bytree),
        "max_bin": int(max_bin),
        "chunk_rows": int(chunk_rows),
        "model_path": str(model_path),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    del booster
    gc.collect()
    return val_pred, test_pred, info


# ---------------------------------------------------------------------------
# Fast exact tie-broken NDCG & 5-fold D36 OOF simplex blend optimizer
# ---------------------------------------------------------------------------


@njit(parallel=True, cache=True)
def _fast_feed_ndcg_nb(
    scores: np.ndarray,
    targets: np.ndarray,
    item_ids: np.ndarray,
    feed_indptr: np.ndarray,
    feed_indices: np.ndarray,
    discounts: np.ndarray,
) -> np.ndarray:
    """Exact tie-broken NDCG per feed (primary: -score, secondary: +item_id) in parallel."""
    n_f = feed_indices.shape[0]
    out = np.empty(n_f, dtype=np.float64)

    for fi in prange(n_f):
        f = int(feed_indices[fi])
        s = int(feed_indptr[f])
        e = int(feed_indptr[f + 1])
        m = e - s
        if m <= 0:
            out[fi] = 1.0
            continue

        n_pos = 0
        for i in range(m):
            if targets[s + i] > 0:
                n_pos += 1
        if n_pos == 0:
            out[fi] = 1.0
            continue

        # Sort local indices [0..m-1] by (-score, +item_id) via heapsort (O(m log m), zero recursion)
        idx = np.arange(m, dtype=np.int32)
        sc = np.empty(m, dtype=np.float32)
        it = np.empty(m, dtype=np.int64)
        for i in range(m):
            sc[i] = scores[s + i]
            it[i] = item_ids[s + i]

        # Build max-heap where "greater" means comes LATER in sorted order:
        # a comes before b iff (sc[a] > sc[b]) or (sc[a] == sc[b] and it[a] < it[b]).
        # So a is "greater" (worse rank) than b iff (sc[a] < sc[b]) or (sc[a] == sc[b] and it[a] > it[b]).
        for start in range(m // 2 - 1, -1, -1):
            root = start
            while True:
                child = 2 * root + 1
                if child >= m:
                    break
                if child + 1 < m:
                    c1 = idx[child]
                    c2 = idx[child + 1]
                    if (sc[c1] > sc[c2]) or (sc[c1] == sc[c2] and it[c1] < it[c2]):
                        child += 1
                ra = idx[root]
                ca = idx[child]
                if (sc[ra] > sc[ca]) or (sc[ra] == sc[ca] and it[ra] < it[ca]):
                    idx[root] = ca
                    idx[child] = ra
                    root = child
                else:
                    break

        for end in range(m - 1, 0, -1):
            tmp = idx[0]
            idx[0] = idx[end]
            idx[end] = tmp
            root = 0
            while True:
                child = 2 * root + 1
                if child >= end:
                    break
                if child + 1 < end:
                    c1 = idx[child]
                    c2 = idx[child + 1]
                    if (sc[c1] > sc[c2]) or (sc[c1] == sc[c2] and it[c1] < it[c2]):
                        child += 1
                ra = idx[root]
                ca = idx[child]
                if (sc[ra] > sc[ca]) or (sc[ra] == sc[ca] and it[ra] < it[ca]):
                    idx[root] = ca
                    idx[child] = ra
                    root = child
                else:
                    break

        dcg = 0.0
        for i in range(m):
            y_val = float(targets[s + idx[i]])
            if y_val > 0.0:
                dcg += y_val * discounts[i]

        # Binary targets {0,1} -> ideal DCG is sum of first n_pos discounts (general fallback for multi-grade)
        idcg = 0.0
        all_binary = True
        for i in range(m):
            yv = targets[s + i]
            if yv != 0 and yv != 1:
                all_binary = False
                break
        if all_binary:
            for i in range(n_pos):
                idcg += discounts[i]
        else:
            y_buf = np.empty(m, dtype=np.float64)
            for i in range(m):
                y_buf[i] = float(targets[s + i])
            y_sorted = np.sort(y_buf)
            for i in range(m):
                yv_s = y_sorted[m - 1 - i]
                if yv_s > 0.0:
                    idcg += yv_s * discounts[i]

        out[fi] = dcg / idcg if idcg > 0.0 else 1.0
    return out


def _eval_mean_ndcg_fast(
    scores: np.ndarray,
    meta: ValMeta,
    feed_indices: np.ndarray,
    discounts: np.ndarray,
) -> float:
    if len(feed_indices) == 0:
        return float("nan")
    if HAS_NUMBA:
        vals = _fast_feed_ndcg_nb(
            np.ascontiguousarray(scores, dtype=np.float32),
            meta.target,
            meta.item_id,
            meta.feed_indptr,
            np.ascontiguousarray(feed_indices, dtype=np.int64),
            discounts,
        )
        return float(np.mean(vals))
    mask = np.zeros(meta.n_feeds, dtype=np.bool_)
    mask[feed_indices] = True
    vals = compute_feed_ndcg(scores, meta.target, meta.item_id, meta.feed_indptr, feed_mask=mask)
    return float(np.mean(vals[mask]))


def _generate_simplex_grid(k: int, step: float = 0.05) -> List[Tuple[float, ...]]:
    """Generates non-negative weight vectors summing to 1.0 on the (k-1)-simplex."""
    if k == 1:
        return [(1.0,)]
    n = int(round(1.0 / step))
    pts: List[Tuple[float, ...]] = []
    if k == 2:
        for i in range(n + 1):
            pts.append((i / n, (n - i) / n))
        return pts
    if k == 3:
        for i in range(n + 1):
            for j in range(n + 1 - i):
                r = n - i - j
                pts.append((i / n, j / n, r / n))
        return pts
    # General k >= 4 fallback: uniform + Dirichlet-like vertices & pairwise midpoints
    pts.append(tuple(1.0 / k for _ in range(k)))
    for i in range(k):
        v = [0.0] * k
        v[i] = 1.0
        pts.append(tuple(v))
    return pts


def _optimize_simplex_weights(
    z_preds: List[np.ndarray],
    meta: ValMeta,
    feed_indices: np.ndarray,
    discounts: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Coarse-to-fine non-negative simplex optimization maximizing exact early-val NDCG."""
    k = len(z_preds)
    if k == 1:
        w = np.array([1.0], dtype=np.float64)
        sc = _eval_mean_ndcg_fast(z_preds[0], meta, feed_indices, discounts)
        return w, sc

    # Stack (k, n_rows) for fast weighted linear combinations
    Z = np.vstack([p.astype(np.float32, copy=False) for p in z_preds])

    def _score_w(w_tuple: Tuple[float, ...]) -> float:
        w_arr = np.asarray(w_tuple, dtype=np.float32)
        comb = np.tensordot(w_arr, Z, axes=(0, 0)).astype(np.float32, copy=False)
        return _eval_mean_ndcg_fast(comb, meta, feed_indices, discounts)

    # 1. Coarse global simplex search (step=0.05: 231 pts for k=3, 21 pts for k=2)
    coarse_step = 0.02 if k == 2 else 0.05
    best_w = tuple(1.0 / k for _ in range(k))
    best_val = -1.0
    for w in _generate_simplex_grid(k, step=coarse_step):
        val = _score_w(w)
        if val > best_val:
            best_val = val
            best_w = w

    # 2. Local fine search around best_w (step=0.01 within +/- 0.05)
    fine_candidates: List[Tuple[float, ...]] = []
    if k == 2:
        c0 = best_w[0]
        for d in range(-4, 5):
            w0 = min(1.0, max(0.0, round(c0 + d * 0.005, 6)))
            fine_candidates.append((w0, 1.0 - w0))
    elif k == 3:
        c0, c1, _ = best_w
        for d0 in range(-5, 6):
            for d1 in range(-5, 6):
                w0 = c0 + d0 * 0.01
                w1 = c1 + d1 * 0.01
                w2 = 1.0 - w0 - w1
                if w0 >= -1e-9 and w1 >= -1e-9 and w2 >= -1e-9:
                    w0c = max(0.0, w0)
                    w1c = max(0.0, w1)
                    w2c = max(0.0, w2)
                    s = w0c + w1c + w2c
                    if s > 0.0:
                        fine_candidates.append((w0c / s, w1c / s, w2c / s))

    for w in fine_candidates:
        val = _score_w(w)
        if val > best_val:
            best_val = val
            best_w = w

    return np.asarray(best_w, dtype=np.float64), float(best_val)


def optimize_and_evaluate_blend(
    model_names: List[str],
    val_preds: Dict[str, np.ndarray],
    test_preds: Dict[str, np.ndarray],
    meta: ValMeta,
    test_feed_indptr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Evaluates all single models, runs 5-fold D36 OOF blend weight check, and builds final blend."""
    assert_early_only(meta)

    # 1. Solo evaluations & find best single model as paired baseline
    single_reports: Dict[str, Dict[str, object]] = {}
    best_single_name = model_names[0]
    best_single_w1 = -1.0
    for m in model_names:
        rep = evaluate_predictions(val_preds[m], meta)
        single_reports[m] = rep
        w1 = float(rep["slices"]["W1"]["mean"])
        if w1 > best_single_w1:
            best_single_w1 = w1
            best_single_name = m
    best_single_val = val_preds[best_single_name]

    # 2. Per-feed z-score normalization (strictly NO rank-gauss)
    z_val_list = [per_feed_zscore(val_preds[m], meta.feed_indptr) for m in model_names]
    z_test_list = [per_feed_zscore(test_preds[m], test_feed_indptr) for m in model_names]

    max_len = int(np.max(meta.feed_len)) if meta.n_feeds > 0 else 1
    discounts = 1.0 / np.log2(np.arange(2, max_len + 2, dtype=np.float64))
    early_feeds = np.flatnonzero(meta.early_mask)

    # 3. Full early-val simplex optimization (reference)
    w_full_early, full_early_ndcg = _optimize_simplex_weights(z_val_list, meta, early_feeds, discounts)

    # 4. 5-fold D36 OOF check to prevent overfitting blend weights
    oof_blend_val = np.zeros(len(meta.target), dtype=np.float32)
    fold_weights: Dict[str, Dict[str, float]] = {}
    valid_fold_w_list: List[np.ndarray] = []

    for fold in range(5):
        tr_mask = meta.early_mask & (meta.d36_fold != fold)
        va_mask = meta.early_mask & (meta.d36_fold == fold)
        tr_feeds = np.flatnonzero(tr_mask)
        va_feeds = np.flatnonzero(va_mask)
        if len(va_feeds) == 0:
            continue
        if len(tr_feeds) == 0:
            wf = np.full(len(model_names), 1.0 / len(model_names), dtype=np.float64)
        else:
            wf, _ = _optimize_simplex_weights(z_val_list, meta, tr_feeds, discounts)
        valid_fold_w_list.append(wf)
        fold_weights[f"fold_{fold}"] = {m: round(float(wf[i]), 6) for i, m in enumerate(model_names)}

        for f in va_feeds:
            s, e = int(meta.feed_indptr[f]), int(meta.feed_indptr[f + 1])
            acc = np.zeros(e - s, dtype=np.float64)
            for i in range(len(model_names)):
                acc += wf[i] * z_val_list[i][s:e].astype(np.float64)
            oof_blend_val[s:e] = acc.astype(np.float32)

    # Regularized deployed weights = mean across populated D36 OOF folds (or full early fallback)
    if len(valid_fold_w_list) >= 2:
        w_final = np.mean(np.stack(valid_fold_w_list, axis=0), axis=0)
        w_final = np.maximum(w_final, 0.0)
        w_sum = float(np.sum(w_final))
        w_final = w_final / w_sum if w_sum > 0.0 else np.full(len(model_names), 1.0 / len(model_names))
        weight_source = "d36_oof_5fold_mean"
    else:
        w_final = w_full_early
        weight_source = "full_early_val"

    # Build final val (all 14,423 feeds) and test (all 28,595 feeds) blend predictions
    val_blend = np.zeros_like(z_val_list[0], dtype=np.float64)
    test_blend = np.zeros_like(z_test_list[0], dtype=np.float64)
    for i in range(len(model_names)):
        val_blend += w_final[i] * z_val_list[i].astype(np.float64)
        test_blend += w_final[i] * z_test_list[i].astype(np.float64)
    val_blend_f32 = val_blend.astype(np.float32)
    test_blend_f32 = test_blend.astype(np.float32)

    if not (np.all(np.isfinite(val_blend_f32)) and np.all(np.isfinite(test_blend_f32))):
        raise RuntimeError("Blend predictions contain NaN/Inf!")

    oof_report = evaluate_predictions(oof_blend_val, meta, baseline_scores=best_single_val)
    final_blend_report = evaluate_predictions(val_blend_f32, meta, baseline_scores=best_single_val)

    blend_summary = {
        "models_blended": list(model_names),
        "best_single_model": best_single_name,
        "best_single_W1": best_single_w1,
        "normalization": "per_feed_zscore_no_rank_gauss",
        "weight_source": weight_source,
        "weights_final": {m: round(float(w_final[i]), 6) for i, m in enumerate(model_names)},
        "weights_full_early_ref": {m: round(float(w_full_early[i]), 6) for i, m in enumerate(model_names)},
        "full_early_ref_W1": full_early_ndcg,
        "d36_fold_weights": fold_weights,
        "single_reports": single_reports,
        "blend_oof_d36_report": oof_report,
        "blend_final_report": final_blend_report,
    }
    return val_blend_f32, test_blend_f32, blend_summary


# ---------------------------------------------------------------------------
# Markdown experiment log writer
# ---------------------------------------------------------------------------


def write_tD_log(log_path: Path, report: Dict[str, object]) -> None:
    """Writes clean Markdown log to `docs/logs/tD_log.md`."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = []
    lines.append("# Wave 1 · Track D (`tD_gbdt_full`) — Experiment Log")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{report.get('timestamp_utc', '')}`")
    lines.append(f"- **Seed:** `{report.get('seed', 951)}`")
    lines.append(f"- **Late val labels used:** `{report.get('late_labels_used', False)}` (early 7,543 feeds ONLY)")
    lines.append(f"- **Feature matrix:** `{report.get('n_features', N_FEATURES)}` float32 features (Variant A, strictly causal)")
    lines.append(
        f"- **Train size:** `{report.get('n_train_feeds', 0):,}` feeds / `{report.get('n_train_rows', 0):,}` rows "
        f"(`max_train_feeds={report.get('max_train_feeds')}`)"
    )
    lines.append("")

    exp = report.get("exposure", {})
    if isinstance(exp, dict) and exp:
        lines.append("## Clean Exposure Model `e_hat(pos, M)` (D-Init on train ONLY)")
        lines.append("")
        lines.append(f"- Impressions: `{exp.get('total_impressions', 0):,}`, Clicks: `{exp.get('total_clicks', 0):,}`, Global CTR: `{exp.get('global_ctr', 0.0):.6f}`")
        ge = exp.get("global_e_at_pos", {})
        if isinstance(ge, dict) and ge:
            pos_str = ", ".join(f"pos {k}: `{v:.4f}`" for k, v in ge.items())
            lines.append(f"- Global `e_hat`: {pos_str}")
        lines.append("")

    lines.append("## Early Val Metrics (`src/eval_ndcg.py`, 7,543 early feeds)")
    lines.append("")
    lines.append("| Model / Blend | W1 | not_W4 | W4 | W4_clean | M > 150 | float32 ties | Delta vs Best Single |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")

    def _fmt_row(label: str, rep: Dict[str, object]) -> str:
        sl = rep.get("slices", {})
        w1 = sl.get("W1", {})
        nw4 = sl.get("not_W4", {})
        w4 = sl.get("W4", {})
        w4c = sl.get("W4_clean", {})
        m150 = sl.get("M_gt_150", {})
        ties = rep.get("n_ties_float32", 0)
        if "delta" in w1:
            d_str = f"`{w1['delta']:+.6f}` (z={w1.get('z', 0.0):+.2f}, D36={rep.get('d36_wins', '-')})"
        else:
            d_str = "—"
        return (
            f"| {label} | `{w1.get('mean', float('nan')):.6f}` ± `{w1.get('se', float('nan')):.6f}` "
            f"| `{nw4.get('mean', float('nan')):.6f}` | `{w4.get('mean', float('nan')):.6f}` "
            f"| `{w4c.get('mean', float('nan')):.6f}` | `{m150.get('mean', float('nan')):.6f}` "
            f"| `{ties}` | {d_str} |"
        )

    blend_info = report.get("blend", {})
    if isinstance(blend_info, dict):
        single_reports = blend_info.get("single_reports", {})
        for m_name, m_rep in single_reports.items():
            lines.append(_fmt_row(f"`{m_name}`", m_rep))
        if "blend_oof_d36_report" in blend_info:
            lines.append(_fmt_row("**Blend (5-fold D36 OOF)**", blend_info["blend_oof_d36_report"]))
        if "blend_final_report" in blend_info:
            lines.append(_fmt_row("**Blend (Final `val_pred_blend`)**", blend_info["blend_final_report"]))
        lines.append("")
        lines.append("## Blend Weights (`per_feed_zscore`, non-negative simplex)")
        lines.append("")
        lines.append(f"- Source: `{blend_info.get('weight_source')}`")
        lines.append(f"- Final weights: `{json.dumps(blend_info.get('weights_final', {}))}`")
        lines.append(f"- Full early-val reference weights: `{json.dumps(blend_info.get('weights_full_early_ref', {}))}`")
        lines.append(f"- D36 per-fold weights: `{json.dumps(blend_info.get('d36_fold_weights', {}))}`")
        lines.append("")

    train_meta = report.get("models_trained", {})
    if isinstance(train_meta, dict) and train_meta:
        lines.append("## Training Diagnostics")
        lines.append("")
        for m_name, m_info in train_meta.items():
            lines.append(f"- **`{m_name}`**: `{json.dumps(m_info)}`")
        lines.append("")

    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# End-to-end orchestrator
# ---------------------------------------------------------------------------


def run_pipeline(args: argparse.Namespace) -> Dict[str, object]:
    t_all = time.time()
    memmap_dir = Path(args.memmap_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed)

    requested_models = [m.strip().lower() for m in str(args.models).split(",") if m.strip()]
    for m in requested_models:
        if m not in ALL_MODELS:
            raise ValueError(f"Unknown model '{m}'. Choose from {ALL_MODELS}.")

    tr_dir = memmap_dir / "train"
    val_dir = memmap_dir / "val"
    te_dir = memmap_dir / "test"

    tr_indptr = np.asarray(np.load(tr_dir / "feed_indptr.npy", mmap_mode="r"), dtype=np.int64)
    n_tr_feeds = (
        int(len(tr_indptr) - 1)
        if args.max_train_feeds is None
        else min(int(args.max_train_feeds), int(len(tr_indptr) - 1))
    )
    n_tr_rows = int(tr_indptr[n_tr_feeds])

    meta = load_early_val_meta(memmap_dir)
    n_val_rows = int(meta.feed_indptr[-1])
    te_indptr = np.asarray(np.load(te_dir / "feed_indptr.npy", mmap_mode="r"), dtype=np.int64)
    n_test_rows = int(te_indptr[-1])

    # 1. Build or reuse feature matrices + D-Init
    x_tr_path = out_dir / "X_train.npy"
    x_val_path = out_dir / "X_val.npy"
    x_te_path = out_dir / "X_test.npy"
    init_path = out_dir / "init_score_train.npy"
    exp_path = out_dir / "exposure_model.npz"

    can_reuse = (
        bool(args.reuse_features)
        and x_tr_path.exists()
        and x_val_path.exists()
        and x_te_path.exists()
        and init_path.exists()
    )
    if can_reuse:
        chk_tr = np.load(x_tr_path, mmap_mode="r")
        chk_val = np.load(x_val_path, mmap_mode="r")
        chk_te = np.load(x_te_path, mmap_mode="r")
        chk_init = np.load(init_path, mmap_mode="r")
        shape_ok = (
            chk_tr.shape == (n_tr_rows, N_FEATURES)
            and chk_val.shape == (n_val_rows, N_FEATURES)
            and chk_te.shape == (n_test_rows, N_FEATURES)
            and chk_init.shape == (n_tr_rows,)
        )
        _close_memmap(chk_tr)
        _close_memmap(chk_val)
        _close_memmap(chk_te)
        _close_memmap(chk_init)
        del chk_tr, chk_val, chk_te, chk_init
        if not shape_ok:
            print("[Features] Existing feature shapes do not match current split; rebuilding...", flush=True)
            can_reuse = False

    if can_reuse:
        print(f"[Features] Reusing existing {N_FEATURES}-feature memmaps in {out_dir}", flush=True)
        save_feature_names(out_dir / "feature_names.json")
        exp_summary = ExposureModel.load(exp_path).summary() if exp_path.exists() else {}
        feat_info: Dict[str, object] = {"reused": True, "n_features": N_FEATURES, "exposure": exp_summary}
    else:
        feat_info = build_all_features(
            memmap_dir=memmap_dir,
            out_dir=out_dir,
            max_train_feeds=args.max_train_feeds,
            chunk_feeds=int(args.feature_chunk_feeds),
            verbose=True,
        )
        exp_summary = feat_info.get("exposure", {})

    # Open feature memmaps + train target/init_score
    X_train = np.load(x_tr_path, mmap_mode="r")
    X_val = np.load(x_val_path, mmap_mode="r")
    X_test = np.load(x_te_path, mmap_mode="r")
    init_score_train = np.load(init_path, mmap_mode="r")
    y_train = np.load(tr_dir / "cand_target.npy", mmap_mode="r")

    X_val_early, y_val_early, val_early_lens, qid_val_early = extract_early_val_subset(X_val, meta)
    tr_feed_lens = np.diff(tr_indptr[: n_tr_feeds + 1]).astype(np.int32)

    val_preds: Dict[str, np.ndarray] = {}
    test_preds: Dict[str, np.ndarray] = {}
    models_trained: Dict[str, Dict[str, object]] = {}

    # 2. Train requested GBDT models
    if "catboost" in requested_models:
        vp, tp, minfo = train_catboost_ranker(
            X_train=X_train,
            y_train=y_train,
            tr_feed_lens=tr_feed_lens,
            init_score_train=init_score_train,
            X_val_early=X_val_early,
            y_val_early=y_val_early,
            val_early_lens=val_early_lens,
            X_val_all=X_val,
            X_test=X_test,
            out_dir=out_dir,
            seed=seed,
            iterations=int(args.cb_iterations),
            depth=int(args.cb_depth),
            learning_rate=float(args.cb_lr),
            border_count=int(args.cb_border_count),
            task_type=str(args.cb_task_type),
            devices=args.cb_devices,
            early_stopping_rounds=int(args.cb_early_stopping),
            metric_period=int(args.cb_metric_period),
            predict_chunk_rows=int(args.predict_chunk_rows),
        )
        val_preds["catboost"] = vp
        test_preds["catboost"] = tp
        models_trained["catboost"] = minfo

    if "lightgbm" in requested_models:
        vp, tp, minfo = train_lightgbm_ranker(
            X_train=X_train,
            y_train=y_train,
            tr_feed_indptr=tr_indptr,
            n_tr_feeds=n_tr_feeds,
            init_score_train=init_score_train,
            X_val_early=X_val_early,
            y_val_early=y_val_early,
            val_early_lens=val_early_lens,
            X_val_all=X_val,
            X_test=X_test,
            out_dir=out_dir,
            seed=seed,
            num_boost_round=int(args.lgb_num_boost_round),
            learning_rate=float(args.lgb_lr),
            num_leaves=int(args.lgb_num_leaves),
            min_data_in_leaf=int(args.lgb_min_data_in_leaf),
            feature_fraction=float(args.lgb_feature_fraction),
            bagging_fraction=float(args.lgb_bagging_fraction),
            bagging_freq=int(args.lgb_bagging_freq),
            max_bin=int(args.lgb_max_bin),
            lambdarank_truncation_level=int(args.lgb_truncation_level),
            early_stopping_rounds=int(args.lgb_early_stopping),
            chunk_rows=int(args.lgb_chunk_rows),
            num_threads=int(args.lgb_num_threads),
            predict_chunk_rows=int(args.predict_chunk_rows),
        )
        val_preds["lightgbm"] = vp
        test_preds["lightgbm"] = tp
        models_trained["lightgbm"] = minfo

    if "xgboost" in requested_models:
        vp, tp, minfo = train_xgboost_ranker(
            X_train=X_train,
            y_train=y_train,
            tr_feed_indptr=tr_indptr,
            n_tr_feeds=n_tr_feeds,
            init_score_train=init_score_train,
            X_val_early=X_val_early,
            y_val_early=y_val_early,
            qid_val_early=qid_val_early,
            X_val_all=X_val,
            X_test=X_test,
            out_dir=out_dir,
            seed=seed,
            num_boost_round=int(args.xgb_num_boost_round),
            max_depth=int(args.xgb_max_depth),
            learning_rate=float(args.xgb_lr),
            subsample=float(args.xgb_subsample),
            colsample_bytree=float(args.xgb_colsample_bytree),
            max_bin=int(args.xgb_max_bin),
            device=str(args.xgb_device),
            chunk_rows=int(args.xgb_chunk_rows),
            early_stopping_rounds=int(args.xgb_early_stopping),
            predict_chunk_rows=int(args.predict_chunk_rows),
        )
        val_preds["xgboost"] = vp
        test_preds["xgboost"] = tp
        models_trained["xgboost"] = minfo

    # Load any previously saved peer model predictions from out_dir (for multi-run resume)
    for m in ALL_MODELS:
        if m in val_preds:
            continue
        short = MODEL_SHORT[m]
        vp_path = out_dir / f"val_pred_{short}_s{seed}.npy"
        tp_path = out_dir / f"test_pred_{short}_s{seed}.npy"
        if vp_path.exists() and tp_path.exists():
            vp_disk = np.asarray(np.load(vp_path), dtype=np.float32)
            tp_disk = np.asarray(np.load(tp_path), dtype=np.float32)
            if vp_disk.shape == (n_val_rows,) and tp_disk.shape == (n_test_rows,):
                print(f"[Blend] Loaded existing saved predictions for '{m}' from {out_dir}", flush=True)
                val_preds[m] = vp_disk
                test_preds[m] = tp_disk

    # Close feature memmaps before final reporting
    for mm in (X_train, X_val, X_test, init_score_train, y_train):
        _close_memmap(mm)

    avail_models = [m for m in ALL_MODELS if m in val_preds]
    if not avail_models:
        raise RuntimeError("No models were trained or loaded for evaluation.")

    # 3. Evaluate solo models + 5-fold D36 OOF simplex blend
    val_blend, test_blend, blend_summary = optimize_and_evaluate_blend(
        model_names=avail_models,
        val_preds=val_preds,
        test_preds=test_preds,
        meta=meta,
        test_feed_indptr=te_indptr,
    )
    np.save(out_dir / f"val_pred_blend_s{seed}.npy", val_blend)
    np.save(out_dir / f"test_pred_blend_s{seed}.npy", test_blend)

    # 4. Save eval_report.json and docs/logs/tD_log.md
    report: Dict[str, object] = {
        "track": "tD_gbdt_full",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "objective": "maximize_ndcg_unbounded",
        "late_labels_used": False,
        "seed": seed,
        "n_features": N_FEATURES,
        "max_train_feeds": args.max_train_feeds,
        "n_train_feeds": n_tr_feeds,
        "n_train_rows": n_tr_rows,
        "n_val_feeds": int(meta.n_feeds),
        "n_val_rows": n_val_rows,
        "n_test_feeds": int(len(te_indptr) - 1),
        "n_test_rows": n_test_rows,
        "exposure": exp_summary,
        "features": feat_info,
        "models_trained": models_trained,
        "blend": blend_summary,
        "total_elapsed_sec": round(time.time() - t_all, 2),
    }
    report_path = out_dir / "eval_report.json"
    save_report(report, str(report_path))
    write_tD_log(Path(args.log_path), report)

    print(
        f"[tD_gbdt_full] Saved eval report -> {report_path} | log -> {args.log_path} "
        f"| Blend W1={blend_summary['blend_final_report']['slices']['W1']['mean']:.6f} "
        f"| OOF D36 W1={blend_summary['blend_oof_d36_report']['slices']['W1']['mean']:.6f}",
        flush=True,
    )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wave 1 · Track D (tD_gbdt_full): Full-Train GBDT Fleet + Clean Exposure D-Init."
    )
    parser.add_argument("--memmap-dir", type=Path, default=Path("data/memmap"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/tD"))
    parser.add_argument("--log-path", type=Path, default=Path("docs/logs/tD_log.md"))
    parser.add_argument("--models", type=str, default="catboost,lightgbm,xgboost")
    parser.add_argument("--reuse-features", action="store_true")
    parser.add_argument("--seed", type=int, default=951)
    parser.add_argument(
        "--max-train-feeds",
        type=int,
        default=None,
        help="Optional feed cap for unit/smoke tests ONLY (default None = FULL 3.15M train feeds).",
    )
    parser.add_argument("--feature-chunk-feeds", type=int, default=8192)
    parser.add_argument("--predict-chunk-rows", type=int, default=250_000)

    # CatBoost YetiRank
    parser.add_argument("--cb-iterations", type=int, default=4000)
    parser.add_argument("--cb-depth", type=int, default=7)
    parser.add_argument("--cb-lr", type=float, default=0.08)
    parser.add_argument("--cb-border-count", type=int, default=128)
    parser.add_argument("--cb-task-type", type=str, default="GPU", choices=["GPU", "CPU", "auto"])
    parser.add_argument("--cb-devices", type=str, default=None)
    parser.add_argument("--cb-early-stopping", type=int, default=200)
    parser.add_argument("--cb-metric-period", type=int, default=50)

    # LightGBM LambdaRank D-Init
    parser.add_argument("--lgb-num-boost-round", type=int, default=3000)
    parser.add_argument("--lgb-lr", type=float, default=0.05)
    parser.add_argument("--lgb-num-leaves", type=int, default=127)
    parser.add_argument("--lgb-min-data-in-leaf", type=int, default=200)
    parser.add_argument("--lgb-feature-fraction", type=float, default=0.8)
    parser.add_argument("--lgb-bagging-fraction", type=float, default=0.8)
    parser.add_argument("--lgb-bagging-freq", type=int, default=1)
    parser.add_argument("--lgb-max-bin", type=int, default=255)
    parser.add_argument("--lgb-truncation-level", type=int, default=30)
    parser.add_argument("--lgb-early-stopping", type=int, default=150)
    parser.add_argument("--lgb-chunk-rows", type=int, default=4_000_000)
    parser.add_argument("--lgb-num-threads", type=int, default=-1)

    # XGBoost GPU rank:ndcg D-Init
    parser.add_argument("--xgb-num-boost-round", type=int, default=3000)
    parser.add_argument("--xgb-max-depth", type=int, default=7)
    parser.add_argument("--xgb-lr", type=float, default=0.05)
    parser.add_argument("--xgb-subsample", type=float, default=0.8)
    parser.add_argument("--xgb-colsample-bytree", type=float, default=0.8)
    parser.add_argument("--xgb-max-bin", type=int, default=256)
    parser.add_argument("--xgb-device", type=str, default="cuda", choices=["cuda", "cpu", "auto"])
    parser.add_argument("--xgb-chunk-rows", type=int, default=2_000_000)
    parser.add_argument("--xgb-early-stopping", type=int, default=150)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_pipeline(args)
    print("CHAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
