"""Волна 0: потоковая конвертация сырых данных соревнования в memmap (fp16/fp32/int32/int64).

Цель проекта: достижение абсолютного максимума метрики NDCG (Public / Private LB)
без искусственного потолка и без потерь точности на u8-квантовании.
Режим Вариант А: тяжёлые эмбеддинги сохраняются в float16 (L2-нормированные, без u8),
табличные признаки (f1-f5), логиты, TTA, стекинг и расчёт NDCG опираются на float32
(с промежуточными агрегациями в float64 при необходимости), а нейросети работают в bfloat16.

Инварианты:
- NUMPY_MADVISE_HUGEPAGE=0 выставляется в окружении.
- Без u8-квантования: эмбеддинги сохраняются в float16; f1-f5 выгружаются в float32
  (и при необходимости совместимости сохраняются без потери точности).
- Строгое обнуление меток поздних 6 880 лент val в открытом файле cand_target_early_only.npy.
- Контроль RowMap через SHA-256 и проверка всех критериев PASS W0.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from src.eval_ndcg import ValMeta, assert_early_only
except ImportError:
    from eval_ndcg import ValMeta, assert_early_only


# Точная граница раннего val: 22-23.09.2026 МСК (ровно 7 543 ленты; поздние 6 880 начинаются с 1790197248)
VAL_EARLY_MAX_TS_MSK = 1790110848
EXPECTED_VAL_EARLY_FEEDS = 7543
EXPECTED_VAL_LATE_FEEDS = 6880


def sha256_array(arr: np.ndarray, chunk_bytes: int = 64 * 1024 * 1024) -> str:
    """Потоковый SHA-256 без копирования больших memmap-массивов целиком в RAM."""
    h = hashlib.sha256()
    if arr.size == 0:
        return h.hexdigest()
    flat = arr.reshape(-1)
    itemsize = flat.dtype.itemsize
    step = max(1, chunk_bytes // itemsize)
    for start in range(0, len(flat), step):
        seg = np.ascontiguousarray(flat[start : start + step])
        h.update(seg.view(np.uint8).data)
    return h.hexdigest()


def verify_causality(
    train_ts: np.ndarray,
    val_early_ts: np.ndarray,
    val_late_ts: np.ndarray,
    test_ts: np.ndarray | None = None,
) -> Dict[str, int]:
    t_tr_max = int(np.max(train_ts))
    t_ve_min = int(np.min(val_early_ts))
    t_ve_max = int(np.max(val_early_ts))
    t_vl_min = int(np.min(val_late_ts))
    t_vl_max = int(np.max(val_late_ts))
    if not (t_tr_max < t_ve_min and t_ve_max < t_vl_min):
        raise AssertionError(
            f"Causality split broken: train_max={t_tr_max}, "
            f"val_early=[{t_ve_min}, {t_ve_max}], val_late_min={t_vl_min}"
        )
    res = {
        "train_max_ts": t_tr_max,
        "val_early_min_ts": t_ve_min,
        "val_early_max_ts": t_ve_max,
        "val_late_min_ts": t_vl_min,
        "val_late_max_ts": t_vl_max,
        "gap_train_to_val_sec": t_ve_min - t_tr_max,
        "gap_val_early_to_late_sec": t_vl_min - t_ve_max,
    }
    if test_ts is not None and len(test_ts) > 0:
        t_te_min = int(np.min(test_ts))
        t_te_max = int(np.max(test_ts))
        if not (t_vl_max < t_te_min):
            raise AssertionError(
                f"Causality val->test broken: val_late_max={t_vl_max}, test_min={t_te_min}"
            )
        res["test_min_ts"] = t_te_min
        res["test_max_ts"] = t_te_max
        res["gap_val_late_to_test_sec"] = t_te_min - t_vl_max
    return res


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


def compute_d36_user_folds(
    user_ids: np.ndarray,
    feed_ids: np.ndarray | None = None,
    n_folds: int = 5,
) -> np.ndarray:
    """Детерминированное 5-фолдовое разбиение по user_id (при user_id == 0 — по feed_id)."""
    uids = np.asarray(user_ids, dtype=np.int64)
    fids = np.asarray(feed_ids, dtype=np.int64) if feed_ids is not None else np.arange(len(uids), dtype=np.int64)
    out = np.empty(len(uids), dtype=np.int8)

    nz_mask = uids > 0
    if np.any(nz_mask):
        uniq_u, inv = np.unique(uids[nz_mask], return_inverse=True)
        uniq_folds = np.empty(len(uniq_u), dtype=np.int8)
        for i, u in enumerate(uniq_u):
            digest = hashlib.blake2b(b"u:" + int(u).to_bytes(8, "little", signed=True), digest_size=8).digest()
            uniq_folds[i] = int.from_bytes(digest, "little") % n_folds
        out[nz_mask] = uniq_folds[inv]

    if np.any(~nz_mask):
        for idx in np.flatnonzero(~nz_mask):
            digest = hashlib.blake2b(b"f:" + int(fids[idx]).to_bytes(8, "little", signed=True), digest_size=8).digest()
            out[idx] = int.from_bytes(digest, "little") % n_folds
    return out


def _list_array_flat_and_lens(col: pa.Array) -> Tuple[np.ndarray, np.ndarray]:
    """Извлекает плоский numpy-массив значений и длины списков из PyArrow ListArray."""
    offsets = col.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    lens = np.diff(offsets)
    start = int(offsets[0])
    end = int(offsets[-1])
    vals = col.values.slice(start, end - start).to_numpy(zero_copy_only=False)
    return vals, lens


def _convert_item_embeddings(raw_emb_dir: Path, out_split_dir: Path, chunk_rows: int = 500_000) -> Dict[str, object]:
    """Потоковая L2-нормировка item_embeddings (int8 -> float16, Вариант А) с флагом валидности."""
    meta = json.loads((raw_emb_dir / "data.meta").read_text(encoding="utf-8"))
    shape = tuple(meta["shape"])
    n_items, dim = int(shape[0]), int(shape[1])
    if dim != 128:
        raise AssertionError(f"Expected 128d item embeddings, got shape={shape}")

    src = np.memmap(
        raw_emb_dir / "data.memmap",
        dtype=meta["dtype"],
        mode="r",
        shape=shape,
        order=meta["order"],
    )
    dst_emb = np.lib.format.open_memmap(
        out_split_dir / "item_emb_fp16.npy",
        mode="w+",
        dtype=np.float16,
        shape=(n_items, dim),
    )
    dst_valid = np.lib.format.open_memmap(
        out_split_dir / "item_emb_valid.npy",
        mode="w+",
        dtype=np.bool_,
        shape=(n_items,),
    )

    n_valid = 0
    n_nan_inf = 0
    for s in range(0, n_items, chunk_rows):
        e = min(s + chunk_rows, n_items)
        blk = np.asarray(src[s:e], dtype=np.float32)
        norms = np.linalg.norm(blk, axis=1)
        valid = np.isfinite(norms) & (norms > 0.0)
        safe_norms = np.where(valid, norms, 1.0)[:, None]
        normed = blk / safe_norms
        if not np.all(valid):
            normed[~valid] = 0.0
        fp16 = normed.astype(np.float16)
        n_nan_inf += int((~np.isfinite(fp16)).sum())
        dst_emb[s:e] = fp16
        dst_valid[s:e] = valid
        n_valid += int(valid.sum())

    dst_emb.flush()
    dst_valid.flush()
    del dst_emb, dst_valid, src

    if n_nan_inf != 0:
        raise AssertionError(f"Found {n_nan_inf} NaN/Inf in item_emb_fp16.npy at {out_split_dir}")

    return {
        "n_embeddings": n_items,
        "dim": dim,
        "storage_dtype": "float16",
        "n_valid": n_valid,
        "valid_share": float(n_valid / max(1, n_items)),
        "nan_inf_count": n_nan_inf,
    }


def _scan_split_counts(parts: List[str]) -> Tuple[int, int, int]:
    """Быстрый подсчёт числа лент, кандидатов и событий истории через Polars lazy."""
    lf = pl.scan_parquet(parts)
    row = lf.select(
        pl.len().alias("n_feeds"),
        pl.col("item_id").list.len().sum().alias("n_cands"),
        pl.col("history__item_id").list.len().sum().alias("n_hists"),
    ).collect().row(0, named=True)
    return int(row["n_feeds"]), int(row["n_cands"]), int(row["n_hists"])


def process_split(raw_root: Path, out_root: Path, split: str) -> Dict[str, object]:
    """Потоково конвертирует один сплит (train/val/test) в memmap .npy файлы (Вариант А)."""
    t0 = time.time()
    split_raw = raw_root / split
    split_out = out_root / split
    split_out.mkdir(parents=True, exist_ok=True)

    parts = sorted(glob.glob(str(split_raw / "impressions" / "part-*.parquet")))
    if not parts:
        raise FileNotFoundError(f"No parquet parts found in {split_raw / 'impressions'}")

    n_feeds, n_cands, n_hists = _scan_split_counts(parts)
    print(f"[{split}] parts={len(parts)}, feeds={n_feeds:,}, cands={n_cands:,}, hists={n_hists:,}", flush=True)

    has_pos = split == "train"
    has_target = split in ("train", "val")

    # Preallocate memmap .npy files on disk (Вариант А: эмбеддинги в float16, признаки f1-f5 в float32)
    mm_feed_indptr = np.lib.format.open_memmap(split_out / "feed_indptr.npy", mode="w+", dtype=np.int64, shape=(n_feeds + 1,))
    mm_feed_id = np.lib.format.open_memmap(split_out / "feed_id.npy", mode="w+", dtype=np.int64, shape=(n_feeds,))
    mm_user_id = np.lib.format.open_memmap(split_out / "user_id.npy", mode="w+", dtype=np.int64, shape=(n_feeds,))
    mm_feed_ts = np.lib.format.open_memmap(split_out / "feed_ts.npy", mode="w+", dtype=np.int64, shape=(n_feeds,))
    mm_user_emb = np.lib.format.open_memmap(split_out / "user_emb_fp16.npy", mode="w+", dtype=np.float16, shape=(n_feeds, 128))

    mm_cand_item = np.lib.format.open_memmap(split_out / "cand_item_id.npy", mode="w+", dtype=np.int64, shape=(n_cands,))
    mm_cand_cat = np.lib.format.open_memmap(split_out / "cand_cat_id.npy", mode="w+", dtype=np.int16, shape=(n_cands,))
    mm_cand_f15 = np.lib.format.open_memmap(split_out / "cand_f1_f5.npy", mode="w+", dtype=np.float32, shape=(n_cands, 5))
    mm_cand_eidx = np.lib.format.open_memmap(split_out / "cand_emb_idx.npy", mode="w+", dtype=np.int32, shape=(n_cands,))
    mm_cand_pos = (
        np.lib.format.open_memmap(split_out / "cand_pos.npy", mode="w+", dtype=np.int16, shape=(n_cands,))
        if has_pos
        else None
    )
    target_filename = "cand_target.npy" if split == "train" else "cand_target_locked_full.npy"
    mm_cand_target = (
        np.lib.format.open_memmap(split_out / target_filename, mode="w+", dtype=np.int8, shape=(n_cands,))
        if has_target
        else None
    )

    mm_hist_indptr = np.lib.format.open_memmap(split_out / "hist_indptr.npy", mode="w+", dtype=np.int64, shape=(n_feeds + 1,))
    mm_hist_item = np.lib.format.open_memmap(split_out / "hist_item_id.npy", mode="w+", dtype=np.int64, shape=(n_hists,))
    mm_hist_cat = np.lib.format.open_memmap(split_out / "hist_cat_id.npy", mode="w+", dtype=np.int16, shape=(n_hists,))
    mm_hist_et = np.lib.format.open_memmap(split_out / "hist_event_type.npy", mode="w+", dtype=np.int8, shape=(n_hists,))
    mm_hist_src = np.lib.format.open_memmap(split_out / "hist_source.npy", mode="w+", dtype=np.int8, shape=(n_hists,))
    mm_hist_eidx = np.lib.format.open_memmap(split_out / "hist_emb_idx.npy", mode="w+", dtype=np.int32, shape=(n_hists,))

    mm_feed_indptr[0] = 0
    mm_hist_indptr[0] = 0

    cols = [
        "feed_id",
        "timestamp",
        "user_id",
        "user_embedding",
        "item_id",
        "category_id",
        "f1",
        "f2",
        "f3",
        "f4",
        "f5",
        "item_id__embedding_idx",
        "history__item_id",
        "history__category_id",
        "history__event_type",
        "history__event_source",
        "history__item_id__embedding_idx",
    ]
    if has_pos:
        cols.append("pos")
    if has_target:
        cols.append("target")

    f_ptr = 0
    c_ptr = 0
    h_ptr = 0
    f15_nan_inf = 0
    user_emb_nan_inf = 0

    for pi, ppath in enumerate(parts):
        pf = pq.ParquetFile(ppath)
        for batch in pf.iter_batches(batch_size=65536, columns=cols):
            nf = batch.num_rows
            if nf == 0:
                continue
            f_end = f_ptr + nf

            mm_feed_id[f_ptr:f_end] = batch.column("feed_id").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            mm_user_id[f_ptr:f_end] = batch.column("user_id").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            mm_feed_ts[f_ptr:f_end] = batch.column("timestamp").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)

            # user_embedding: list<int8> of fixed length 128 -> L2-normalized float16
            u_vals, u_lens = _list_array_flat_and_lens(batch.column("user_embedding"))
            if not np.all(u_lens == 128):
                raise AssertionError(f"[{split}] user_embedding length != 128 in {ppath}")
            u_f32 = u_vals.reshape(nf, 128).astype(np.float32)
            u_norms = np.linalg.norm(u_f32, axis=1)
            u_valid = np.isfinite(u_norms) & (u_norms > 0.0)
            u_normed = u_f32 / np.where(u_valid, u_norms, 1.0)[:, None]
            if not np.all(u_valid):
                u_normed[~u_valid] = 0.0
            u_fp16 = u_normed.astype(np.float16)
            user_emb_nan_inf += int((~np.isfinite(u_fp16)).sum())
            mm_user_emb[f_ptr:f_end] = u_fp16

            # Candidates
            c_item, c_lens = _list_array_flat_and_lens(batch.column("item_id"))
            nc = len(c_item)
            c_end = c_ptr + nc

            mm_feed_indptr[f_ptr + 1 : f_end + 1] = c_ptr + np.cumsum(c_lens, dtype=np.int64)
            mm_cand_item[c_ptr:c_end] = c_item.astype(np.int64, copy=False)

            c_cat, _ = _list_array_flat_and_lens(batch.column("category_id"))
            mm_cand_cat[c_ptr:c_end] = c_cat.astype(np.int16, copy=False)

            c_eidx, _ = _list_array_flat_and_lens(batch.column("item_id__embedding_idx"))
            mm_cand_eidx[c_ptr:c_end] = c_eidx.astype(np.int32, copy=False)

            # Табличные признаки f1-f5 сохраняются в float32 для максимальной точности сигналов
            f_blk = np.empty((nc, 5), dtype=np.float32)
            for j, fname in enumerate(("f1", "f2", "f3", "f4", "f5")):
                fv, _ = _list_array_flat_and_lens(batch.column(fname))
                f_blk[:, j] = fv.astype(np.float32, copy=False)
            f15_nan_inf += int((~np.isfinite(f_blk)).sum())
            mm_cand_f15[c_ptr:c_end] = f_blk

            if has_pos and mm_cand_pos is not None:
                c_pos, _ = _list_array_flat_and_lens(batch.column("pos"))
                mm_cand_pos[c_ptr:c_end] = c_pos.astype(np.int16, copy=False)

            if has_target and mm_cand_target is not None:
                c_tgt, _ = _list_array_flat_and_lens(batch.column("target"))
                mm_cand_target[c_ptr:c_end] = c_tgt.astype(np.int8, copy=False)

            # History
            h_item, h_lens = _list_array_flat_and_lens(batch.column("history__item_id"))
            nh = len(h_item)
            h_end = h_ptr + nh

            mm_hist_indptr[f_ptr + 1 : f_end + 1] = h_ptr + np.cumsum(h_lens, dtype=np.int64)
            if nh > 0:
                mm_hist_item[h_ptr:h_end] = h_item.astype(np.int64, copy=False)
                h_cat, _ = _list_array_flat_and_lens(batch.column("history__category_id"))
                mm_hist_cat[h_ptr:h_end] = h_cat.astype(np.int16, copy=False)
                h_et, _ = _list_array_flat_and_lens(batch.column("history__event_type"))
                mm_hist_et[h_ptr:h_end] = h_et.astype(np.int8, copy=False)
                h_src, _ = _list_array_flat_and_lens(batch.column("history__event_source"))
                mm_hist_src[h_ptr:h_end] = h_src.astype(np.int8, copy=False)
                h_eidx, _ = _list_array_flat_and_lens(batch.column("history__item_id__embedding_idx"))
                mm_hist_eidx[h_ptr:h_end] = h_eidx.astype(np.int32, copy=False)

            f_ptr = f_end
            c_ptr = c_end
            h_ptr = h_end

        if (pi + 1) % 64 == 0 or (pi + 1) == len(parts):
            print(
                f"  [{split}] {pi + 1}/{len(parts)} parts | feeds={f_ptr:,}/{n_feeds:,} "
                f"| cands={c_ptr:,}/{n_cands:,} | elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    if f_ptr != n_feeds or c_ptr != n_cands or h_ptr != n_hists:
        raise AssertionError(
            f"[{split}] Count mismatch: f={f_ptr}/{n_feeds}, c={c_ptr}/{n_cands}, h={h_ptr}/{n_hists}"
        )
    if f15_nan_inf != 0 or user_emb_nan_inf != 0:
        raise AssertionError(f"[{split}] NaN/Inf detected: f1_f5={f15_nan_inf}, user_emb={user_emb_nan_inf}")

    # Flush memmaps
    for mm in (
        mm_feed_indptr, mm_feed_id, mm_user_id, mm_feed_ts, mm_user_emb,
        mm_cand_item, mm_cand_cat, mm_cand_f15, mm_cand_eidx,
        mm_hist_indptr, mm_hist_item, mm_hist_cat, mm_hist_et, mm_hist_src, mm_hist_eidx,
    ):
        mm.flush()
    if mm_cand_pos is not None:
        mm_cand_pos.flush()
    if mm_cand_target is not None:
        mm_cand_target.flush()

    # SHA-256 checksums of RowMap arrays
    checksums = {
        "feed_id_sha256": sha256_array(mm_feed_id),
        "cand_item_id_sha256": sha256_array(mm_cand_item),
        "feed_indptr_sha256": sha256_array(mm_feed_indptr),
    }

    del mm_feed_indptr, mm_feed_id, mm_user_id, mm_feed_ts, mm_user_emb
    del mm_cand_item, mm_cand_cat, mm_cand_f15, mm_cand_eidx, mm_cand_pos, mm_cand_target
    del mm_hist_indptr, mm_hist_item, mm_hist_cat, mm_hist_et, mm_hist_src, mm_hist_eidx

    # Convert item embeddings (int8 -> L2-normalized float16)
    t_emb = time.time()
    emb_info = _convert_item_embeddings(split_raw / "item_embeddings", split_out)
    print(f"  [{split}] item_emb_fp16 done in {time.time() - t_emb:.1f}s -> {emb_info}", flush=True)

    return {
        "n_feeds": n_feeds,
        "n_cand_rows": n_cands,
        "n_hist_rows": n_hists,
        "f1_f5_dtype": "float32",
        "embeddings_dtype": "float16",
        "f1_f5_nan_inf": f15_nan_inf,
        "user_emb_nan_inf": user_emb_nan_inf,
        "has_history_timestamp": False,
        "embeddings": emb_info,
        "checksums": checksums,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def build_val_meta_and_lock(out_root: Path) -> Dict[str, object]:
    """Строит val_meta.npz (label-free), обнуляет поздние 6 880 лент в cand_target_early_only.npy и проверяет замок."""
    t0 = time.time()
    tr_dir = out_root / "train"
    val_dir = out_root / "val"
    te_dir = out_root / "test"

    tr_ts = np.load(tr_dir / "feed_ts.npy", mmap_mode="r")
    val_ts = np.load(val_dir / "feed_ts.npy", mmap_mode="r")
    te_ts = np.load(te_dir / "feed_ts.npy", mmap_mode="r")

    early_mask = (np.asarray(val_ts) <= VAL_EARLY_MAX_TS_MSK).astype(np.bool_)
    late_mask = ~early_mask
    n_early = int(early_mask.sum())
    n_late = int(late_mask.sum())
    if n_early != EXPECTED_VAL_EARLY_FEEDS or n_late != EXPECTED_VAL_LATE_FEEDS:
        raise AssertionError(
            f"Unexpected val split counts: early={n_early} (expected {EXPECTED_VAL_EARLY_FEEDS}), "
            f"late={n_late} (expected {EXPECTED_VAL_LATE_FEEDS})"
        )

    causality = verify_causality(tr_ts, val_ts[early_mask], val_ts[late_mask], te_ts)
    print(f"[val_meta] Causality PASS: {causality}", flush=True)

    # Lock late val targets strictly
    val_indptr = np.load(val_dir / "feed_indptr.npy", mmap_mode="r")
    val_full_target = np.load(val_dir / "cand_target_locked_full.npy", mmap_mode="r")
    early_only_target = lock_late_val_targets(val_full_target, val_indptr, early_mask)
    np.save(val_dir / "cand_target_early_only.npy", early_only_target)

    # Verify late rows sum == 0
    late_row_sum = 0
    for f in np.flatnonzero(late_mask):
        s, e = int(val_indptr[f]), int(val_indptr[f + 1])
        late_row_sum += int(np.abs(early_only_target[s:e]).sum())
    if late_row_sum != 0:
        raise AssertionError(f"Lock verification failed: late_row_sum={late_row_sum}")

    # Label-free coldness relative to train (strictly without touching any val target!)
    print("[val_meta] Computing unique train users/items for coldness masks...", flush=True)
    tr_users_raw = np.unique(np.load(tr_dir / "user_id.npy", mmap_mode="r"))
    tr_users = tr_users_raw[tr_users_raw > 0]  # user_id == 0 is reserved for anonymous/missing user
    tr_cand_items = np.unique(np.load(tr_dir / "cand_item_id.npy", mmap_mode="r"))

    # Also build union with train history items in chunks to keep RAM modest
    tr_hist = np.load(tr_dir / "hist_item_id.npy", mmap_mode="r")
    hist_uniq_chunks = []
    step = 60_000_000
    for s in range(0, len(tr_hist), step):
        hist_uniq_chunks.append(np.unique(tr_hist[s : s + step]))
    tr_hist_items = np.unique(np.concatenate(hist_uniq_chunks))
    del hist_uniq_chunks
    tr_all_items = np.union1d(tr_cand_items, tr_hist_items)
    del tr_hist_items

    val_users = np.asarray(np.load(val_dir / "user_id.npy", mmap_mode="r"))
    val_feed_ids = np.asarray(np.load(val_dir / "feed_id.npy", mmap_mode="r"))
    val_cand_items = np.asarray(np.load(val_dir / "cand_item_id.npy", mmap_mode="r"))
    val_hist_indptr = np.load(val_dir / "hist_indptr.npy", mmap_mode="r")

    feed_len = np.diff(val_indptr).astype(np.int32)
    hist_len = np.diff(val_hist_indptr).astype(np.int32)

    user_cold = (val_users == 0) | (~np.isin(val_users, tr_users))
    cand_cold = ~np.isin(val_cand_items, tr_cand_items)
    cand_cold_all = ~np.isin(val_cand_items, tr_all_items)

    cold_counts = np.add.reduceat(cand_cold.astype(np.int32), val_indptr[:-1])
    cold_all_counts = np.add.reduceat(cand_cold_all.astype(np.int32), val_indptr[:-1])
    cold_share = (cold_counts.astype(np.float64) / feed_len.astype(np.float64)).astype(np.float32)
    cold_share_all = (cold_all_counts.astype(np.float64) / feed_len.astype(np.float64)).astype(np.float32)

    # Label-free W4 & W4_clean definitions:
    # is_w4: feeds where >= 50% of candidates are cold (unseen in train candidates)
    # is_w4_clean: strict subset of is_w4 where the user is also unseen in train (or anonymous user_id==0)
    is_w4 = (cold_share >= 0.50).astype(np.bool_)
    is_w4_clean = (is_w4 & user_cold).astype(np.bool_)
    d36_fold = compute_d36_user_folds(val_users, feed_ids=val_feed_ids, n_folds=5)

    np.savez(
        out_root / "val_meta.npz",
        early_mask=early_mask,
        late_mask=late_mask,
        is_w4=is_w4,
        is_w4_clean=is_w4_clean,
        feed_len=feed_len,
        hist_len=hist_len,
        cold_share=cold_share,
        cold_share_all=cold_share_all,
        user_cold=user_cold,
        d36_fold=d36_fold,
    )

    # Verify assert_early_only via ValMeta
    meta_check = ValMeta(
        feed_indptr=val_indptr,
        item_id=val_cand_items,
        target=np.load(val_dir / "cand_target_early_only.npy", mmap_mode="r"),
        early_mask=early_mask,
        is_w4=is_w4,
        is_w4_clean=is_w4_clean,
        d36_fold=d36_fold,
    )
    assert_early_only(meta_check)

    return {
        "n_early_feeds": n_early,
        "n_late_feeds": n_late,
        "late_val_lock_zero_sum": late_row_sum,
        "early_is_w4_feeds": int((early_mask & is_w4).sum()),
        "early_is_w4_clean_feeds": int((early_mask & is_w4_clean).sum()),
        "early_m_gt_150_feeds": int((early_mask & (feed_len > 150)).sum()),
        "early_d36_fold_counts": [int((early_mask & (d36_fold == k)).sum()) for k in range(5)],
        "w4_definition": "cold_share_vs_train_cands >= 0.50 (label-free)",
        "w4_clean_definition": "is_w4 & user_id not in train (label-free)",
        "causality": causality,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def verify_test_vs_sample_submission(raw_root: Path, out_root: Path) -> Dict[str, object]:
    """Проверяет 1-в-1 совпадение пар (feed_id, item_id) между test memmap и sample_submission.parquet."""
    sub_path = raw_root / "sample_submission.parquet"
    if not sub_path.exists():
        return {"checked": False, "reason": f"{sub_path} not found"}

    sub = pl.read_parquet(sub_path, columns=["feed_id", "item_id"])
    te_dir = out_root / "test"
    te_indptr = np.load(te_dir / "feed_indptr.npy", mmap_mode="r")
    te_fid = np.load(te_dir / "feed_id.npy", mmap_mode="r")
    te_iid = np.load(te_dir / "cand_item_id.npy", mmap_mode="r")
    te_row_fid = np.repeat(te_fid, np.diff(te_indptr))

    if len(sub) != len(te_iid):
        raise AssertionError(f"test rows ({len(te_iid)}) != sample_submission rows ({len(sub)})")

    sub_fid = sub["feed_id"].to_numpy().astype(np.int64)
    sub_iid = sub["item_id"].to_numpy().astype(np.int64)

    exact_order_match = bool(np.array_equal(te_row_fid, sub_fid) and np.array_equal(te_iid, sub_iid))
    if not exact_order_match:
        te_order = np.lexsort((te_iid, te_row_fid))
        sub_order = np.lexsort((sub_iid, sub_fid))
        set_match = bool(
            np.array_equal(te_row_fid[te_order], sub_fid[sub_order])
            and np.array_equal(te_iid[te_order], sub_iid[sub_order])
        )
        if not set_match:
            raise AssertionError("test (feed_id, item_id) keys do NOT match sample_submission.parquet!")
    else:
        set_match = True

    return {
        "checked": True,
        "n_rows": int(len(sub)),
        "exact_order_match": exact_order_match,
        "key_set_1to1_match": set_match,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 0 raw-to-memmap preparation for avito_v2.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/competition"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/memmap"))
    args = parser.parse_args()

    os.environ["NUMPY_MADVISE_HUGEPAGE"] = "0"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    summary: Dict[str, object] = {
        "precision_mode": "variant_a_fp16_emb_bf16_nn_fp32_feat_scores",
        "late_labels_used": False,
        "splits": {},
    }

    for split in ("train", "val", "test"):
        summary["splits"][split] = process_split(args.raw_dir, args.out_dir, split)

    summary["val_meta"] = build_val_meta_and_lock(args.out_dir)
    summary["sample_submission_check"] = verify_test_vs_sample_submission(args.raw_dir, args.out_dir)
    summary["total_elapsed_sec"] = round(time.time() - t_all, 2)

    out_sha = args.out_dir / "rowmap_sha256.json"
    with open(out_sha, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"PASS W0 data_prep complete in {summary['total_elapsed_sec']}s -> {out_sha}", flush=True)


if __name__ == "__main__":
    main()
