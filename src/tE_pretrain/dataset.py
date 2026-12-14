"""Label-free history-only dataset, deduplication, and length-bucketed DDP sampler.

STRICT ZERO-TARGET-LEAKAGE INVARIANT:
This module opens ONLY raw user history arrays (`hist_indptr.npy`, `hist_item_id.npy`,
`hist_cat_id.npy`, `hist_emb_idx.npy`, `hist_event_type.npy`, `hist_source.npy`,
`item_emb_fp16.npy`, `user_id.npy`, `feed_id.npy`). It never opens any candidate
features, positions, or click labels.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

# Allowlist of memmap files that Track E is permitted to open.
ALLOWED_HISTORY_FILES: Tuple[str, ...] = (
    "hist_indptr.npy",
    "hist_item_id.npy",
    "hist_cat_id.npy",
    "hist_emb_idx.npy",
    "hist_event_type.npy",
    "hist_source.npy",
    "item_emb_fp16.npy",
    "user_id.npy",
    "feed_id.npy",
)

CAT_VOCAB = 64
ET_VOCAB = 16
SRC_VOCAB = 32
EMB_DIM = 128
DEFAULT_MAX_LEN = 256


def _open_allowed_memmap(split_dir: Path, filename: str) -> np.ndarray:
    """Open a read-only memmap strictly from the history allowlist."""
    if filename not in ALLOWED_HISTORY_FILES:
        raise ValueError(f"Track E forbidden file access attempted: {filename!r}")
    return np.load(split_dir / filename, mmap_mode="r")


def _mix64(x: np.ndarray) -> np.ndarray:
    """Fast vectorized SplitMix64 mixing on uint64 array (mod 2^64)."""
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z


@dataclass
class DedupStats:
    """Summary statistics for history filtering and `user_id == 0`-safe deduplication."""

    per_split_raw_feeds: Dict[str, int]
    per_split_after_min_len: Dict[str, int]
    total_raw_feeds: int
    total_after_min_len: int
    total_after_dedup: int
    known_user_before_dedup: int
    known_user_after_dedup: int
    anon_user_before_dedup: int
    anon_user_after_dedup: int
    dedup_removed: int
    dedup_keep_ratio: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _compute_split_fingerprints(
    split_dir: Path,
    min_len: int = 2,
    max_len: int = DEFAULT_MAX_LEN,
    chunk_feeds: int = 65536,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute vectorized per-feed sequence fingerprints for one memmap split.

    Returns:
        feed_indices: int32 `[M]` original feed indices with `raw_len >= min_len`
        eff_lens: int16 `[M]` clipped lengths in `[min_len, max_len]`
        user_ids: int64 `[M]` user IDs (`0` = anonymous)
        signatures: structured array `[M]` containing
            `(user_id, eff_len, first_item, mid_item, last_item, sum_hash, pos_hash)`
        n_raw_feeds: total feeds in split
    """
    hist_indptr = np.asarray(_open_allowed_memmap(split_dir, "hist_indptr.npy"), dtype=np.int64)
    hist_item_id = _open_allowed_memmap(split_dir, "hist_item_id.npy")
    user_id_mm = _open_allowed_memmap(split_dir, "user_id.npy")

    n_raw_feeds = int(len(hist_indptr) - 1)
    if n_raw_feeds <= 0:
        sig_dtype = _signature_dtype()
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int16),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=sig_dtype),
            0,
        )

    starts = hist_indptr[:-1]
    ends = hist_indptr[1:]
    raw_lens = ends - starts

    valid_mask = raw_lens >= min_len
    keep_feeds = np.flatnonzero(valid_mask).astype(np.int32)
    m = len(keep_feeds)
    sig_dtype = _signature_dtype()
    if m == 0:
        return (
            keep_feeds,
            np.empty(0, dtype=np.int16),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=sig_dtype),
            n_raw_feeds,
        )

    keep_starts = starts[keep_feeds]
    keep_eff_lens = np.minimum(raw_lens[keep_feeds], max_len).astype(np.int64)
    keep_ends = keep_starts + keep_eff_lens
    keep_uids = np.asarray(user_id_mm[keep_feeds], dtype=np.int64)

    sigs = np.empty(m, dtype=sig_dtype)
    sigs["user_id"] = keep_uids
    sigs["eff_len"] = keep_eff_lens.astype(np.int32)

    for c0 in range(0, m, chunk_feeds):
        c1 = min(c0 + chunk_feeds, m)
        c_starts = keep_starts[c0:c1]
        c_ends = keep_ends[c0:c1]
        c_lens = keep_eff_lens[c0:c1]

        base = int(c_starts[0])
        top = int(np.max(c_ends))
        seg = np.ascontiguousarray(hist_item_id[base:top], dtype=np.int64)

        rel_s = c_starts - base
        rel_e = c_ends - base

        # Exact sequence boundary / midpoint probes (raw order: newest..oldest)
        first_it = seg[rel_s]
        mid_it = seg[rel_s + (c_lens // 2)]
        last_it = seg[np.maximum(rel_s, rel_e - 1)]

        # Vectorized mod-2^64 multiset hash and order-sensitive position-weighted hash
        seg_u64 = seg.view(np.uint64)
        mixed = _mix64(seg_u64)

        csum_m = np.empty(len(mixed) + 1, dtype=np.uint64)
        csum_m[0] = np.uint64(0)
        with np.errstate(over="ignore"):
            np.cumsum(mixed, out=csum_m[1:])
            sum_hash = csum_m[rel_e] - csum_m[rel_s]

            pos_idx = np.arange(len(mixed), dtype=np.uint64)
            pos_mixed = pos_idx * mixed
            csum_km = np.empty(len(mixed) + 1, dtype=np.uint64)
            csum_km[0] = np.uint64(0)
            np.cumsum(pos_mixed, out=csum_km[1:])
            sum_km = csum_km[rel_e] - csum_km[rel_s]
            # Exact sum_{j=0}^{H-1} j * mix(item_j) mod 2^64, independent of `base`
            pos_hash = sum_km - rel_s.astype(np.uint64) * sum_hash

        sigs["first_item"][c0:c1] = first_it
        sigs["mid_item"][c0:c1] = mid_it
        sigs["last_item"][c0:c1] = last_it
        sigs["sum_hash"][c0:c1] = sum_hash
        sigs["pos_hash"][c0:c1] = pos_hash

    return keep_feeds, keep_eff_lens.astype(np.int16), keep_uids, sigs, n_raw_feeds


def _signature_dtype() -> np.dtype:
    return np.dtype(
        [
            ("user_id", np.int64),
            ("eff_len", np.int32),
            ("first_item", np.int64),
            ("mid_item", np.int64),
            ("last_item", np.int64),
            ("sum_hash", np.uint64),
            ("pos_hash", np.uint64),
        ]
    )


def deduplicate_history_feeds(
    data_dir: str | Path,
    splits: Sequence[str] = ("train", "test"),
    min_len: int = 2,
    max_len: int = DEFAULT_MAX_LEN,
    dedup: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, DedupStats]:
    """Build deduplicated `(split_idx, feed_idx, eff_len)` index across history splits.

    `user_id == 0` guard:
    - Feeds are NEVER collapsed solely by `user_id == 0`.
    - Every feed's dedup key includes the full order-sensitive sequence fingerprint
      `(eff_len, first_item, mid_item, last_item, sum_hash, pos_hash)` alongside `user_id`.
    - Consequently, distinct anonymous histories (`user_id == 0`) are always preserved,
      while bit-identical repeated history snapshots are deduplicated.
    """
    root = Path(data_dir)
    all_split_idx: List[np.ndarray] = []
    all_feed_idx: List[np.ndarray] = []
    all_eff_lens: List[np.ndarray] = []
    all_uids: List[np.ndarray] = []
    all_sigs: List[np.ndarray] = []

    per_split_raw: Dict[str, int] = {}
    per_split_after_min: Dict[str, int] = {}
    total_raw = 0

    for sp_i, sp_name in enumerate(splits):
        sp_dir = root / sp_name
        feeds, eff_lens, uids, sigs, n_raw = _compute_split_fingerprints(
            sp_dir,
            min_len=min_len,
            max_len=max_len,
        )
        per_split_raw[sp_name] = int(n_raw)
        per_split_after_min[sp_name] = int(len(feeds))
        total_raw += int(n_raw)

        if len(feeds) > 0:
            all_split_idx.append(np.full(len(feeds), sp_i, dtype=np.uint8))
            all_feed_idx.append(feeds)
            all_eff_lens.append(eff_lens)
            all_uids.append(uids)
            all_sigs.append(sigs)

    if not all_feed_idx:
        empty_stats = DedupStats(
            per_split_raw_feeds=per_split_raw,
            per_split_after_min_len=per_split_after_min,
            total_raw_feeds=total_raw,
            total_after_min_len=0,
            total_after_dedup=0,
            known_user_before_dedup=0,
            known_user_after_dedup=0,
            anon_user_before_dedup=0,
            anon_user_after_dedup=0,
            dedup_removed=0,
            dedup_keep_ratio=1.0,
        )
        return (
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int16),
            empty_stats,
        )

    split_idx = np.concatenate(all_split_idx)
    feed_idx = np.concatenate(all_feed_idx)
    eff_lens = np.concatenate(all_eff_lens)
    uids = np.concatenate(all_uids)
    sigs = np.concatenate(all_sigs)

    n_before = len(feed_idx)
    anon_before = int(np.sum(uids == 0))
    known_before = int(n_before - anon_before)

    if dedup:
        _, unique_pos = np.unique(sigs, return_index=True)
        unique_pos.sort()
        split_idx = split_idx[unique_pos]
        feed_idx = feed_idx[unique_pos]
        eff_lens = eff_lens[unique_pos]
        uids_kept = uids[unique_pos]
    else:
        uids_kept = uids

    n_after = len(feed_idx)
    anon_after = int(np.sum(uids_kept == 0))
    known_after = int(n_after - anon_after)

    stats = DedupStats(
        per_split_raw_feeds=per_split_raw,
        per_split_after_min_len=per_split_after_min,
        total_raw_feeds=total_raw,
        total_after_min_len=n_before,
        total_after_dedup=n_after,
        known_user_before_dedup=known_before,
        known_user_after_dedup=known_after,
        anon_user_before_dedup=anon_before,
        anon_user_after_dedup=anon_after,
        dedup_removed=n_before - n_after,
        dedup_keep_ratio=float(n_after) / float(max(1, n_before)),
    )
    return split_idx, feed_idx, eff_lens, stats


class HistoryPretrainDataset(Dataset):
    """Multi-split history-only dataset returning chronological `old -> new` sequences."""

    def __init__(
        self,
        data_dir: str | Path,
        splits: Sequence[str],
        split_idx: np.ndarray,
        feed_idx: np.ndarray,
        eff_lens: np.ndarray,
        max_len: int = DEFAULT_MAX_LEN,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.splits = tuple(splits)
        self.split_dirs = [self.data_dir / sp for sp in self.splits]
        self.split_idx = np.asarray(split_idx, dtype=np.uint8)
        self.feed_idx = np.asarray(feed_idx, dtype=np.int32)
        self.eff_lens = np.asarray(eff_lens, dtype=np.int16)
        self.max_len = int(max_len)
        self._mmaps: Optional[List[Dict[str, np.ndarray]]] = None

    def _ensure_open(self) -> List[Dict[str, np.ndarray]]:
        if self._mmaps is None:
            opened: List[Dict[str, np.ndarray]] = []
            for sp_dir in self.split_dirs:
                opened.append(
                    {
                        "hist_indptr": _open_allowed_memmap(sp_dir, "hist_indptr.npy"),
                        "hist_item_id": _open_allowed_memmap(sp_dir, "hist_item_id.npy"),
                        "hist_cat_id": _open_allowed_memmap(sp_dir, "hist_cat_id.npy"),
                        "hist_emb_idx": _open_allowed_memmap(sp_dir, "hist_emb_idx.npy"),
                        "hist_event_type": _open_allowed_memmap(sp_dir, "hist_event_type.npy"),
                        "hist_source": _open_allowed_memmap(sp_dir, "hist_source.npy"),
                        "item_emb_fp16": _open_allowed_memmap(sp_dir, "item_emb_fp16.npy"),
                    }
                )
            self._mmaps = opened
        return self._mmaps

    def __len__(self) -> int:
        return int(len(self.feed_idx))

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray | int]:
        mmaps = self._ensure_open()
        sp_i = int(self.split_idx[idx])
        f_i = int(self.feed_idx[idx])
        mm = mmaps[sp_i]

        s = int(mm["hist_indptr"][f_i])
        e = int(mm["hist_indptr"][f_i + 1])
        h_len = min(e - s, self.max_len)

        if h_len <= 0:
            return {
                "length": 0,
                "hist_emb": np.zeros((0, EMB_DIM), dtype=np.float32),
                "hist_emb_valid": np.zeros((0,), dtype=np.float32),
                "hist_cat": np.zeros((0,), dtype=np.int64),
                "hist_et": np.zeros((0,), dtype=np.int64),
                "hist_src": np.zeros((0,), dtype=np.int64),
                "hist_age_pos": np.zeros((0,), dtype=np.int64),
                "hist_item_id": np.zeros((0,), dtype=np.int64),
            }

        end_keep = s + h_len
        # Raw memmap is newest-to-oldest [s .. s+H-1]; reverse to chronological old -> new.
        item_ids = np.asarray(mm["hist_item_id"][s:end_keep][::-1], dtype=np.int64)
        cat_ids = np.clip(
            np.asarray(mm["hist_cat_id"][s:end_keep][::-1], dtype=np.int64),
            0,
            CAT_VOCAB - 1,
        )
        et_ids = np.clip(
            np.asarray(mm["hist_event_type"][s:end_keep][::-1], dtype=np.int64),
            0,
            ET_VOCAB - 1,
        )
        src_ids = np.clip(
            np.asarray(mm["hist_source"][s:end_keep][::-1], dtype=np.int64),
            0,
            SRC_VOCAB - 1,
        )
        emb_idx = np.asarray(mm["hist_emb_idx"][s:end_keep][::-1], dtype=np.int64)

        item_emb_tbl = mm["item_emb_fp16"]
        n_vocab = int(item_emb_tbl.shape[0])
        emb_valid_bool = (emb_idx >= 0) & (emb_idx < n_vocab)

        hist_emb = np.zeros((h_len, EMB_DIM), dtype=np.float32)
        valid_pos = np.flatnonzero(emb_valid_bool)
        if len(valid_pos) > 0:
            vecs = np.asarray(item_emb_tbl[emb_idx[valid_pos]], dtype=np.float32)
            finite_rows = np.all(np.isfinite(vecs), axis=1)
            if not np.all(finite_rows):
                vecs[~finite_rows] = 0.0
                emb_valid_bool[valid_pos[~finite_rows]] = False
            hist_emb[valid_pos] = vecs

        # age_pos: 0 = newest at index H-1, H-1 = oldest at index 0
        age_pos = np.arange(h_len - 1, -1, -1, dtype=np.int64)

        return {
            "length": h_len,
            "hist_emb": hist_emb,
            "hist_emb_valid": emb_valid_bool.astype(np.float32),
            "hist_cat": cat_ids,
            "hist_et": et_ids,
            "hist_src": src_ids,
            "hist_age_pos": age_pos,
            "hist_item_id": item_ids,
        }


def collate_history_batch(batch: List[Dict[str, np.ndarray | int]]) -> Dict[str, torch.Tensor]:
    """Right-pad variable-length chronological histories to `L >= 1`."""
    bsz = len(batch)
    lengths = [int(item["length"]) for item in batch]
    max_l = max(1, max(lengths))

    hist_emb = np.zeros((bsz, max_l, EMB_DIM), dtype=np.float32)
    hist_emb_valid = np.zeros((bsz, max_l), dtype=np.float32)
    hist_cat = np.zeros((bsz, max_l), dtype=np.int64)
    hist_et = np.zeros((bsz, max_l), dtype=np.int64)
    hist_src = np.zeros((bsz, max_l), dtype=np.int64)
    hist_age_pos = np.zeros((bsz, max_l), dtype=np.int64)
    hist_valid = np.zeros((bsz, max_l), dtype=np.bool_)
    hist_item_id = np.full((bsz, max_l), -1, dtype=np.int64)

    for i, item in enumerate(batch):
        h_len = lengths[i]
        if h_len <= 0:
            continue
        hist_emb[i, :h_len] = item["hist_emb"]
        hist_emb_valid[i, :h_len] = item["hist_emb_valid"]
        hist_cat[i, :h_len] = item["hist_cat"]
        hist_et[i, :h_len] = item["hist_et"]
        hist_src[i, :h_len] = item["hist_src"]
        hist_age_pos[i, :h_len] = item["hist_age_pos"]
        hist_valid[i, :h_len] = True
        hist_item_id[i, :h_len] = item["hist_item_id"]

    return {
        "hist_emb": torch.from_numpy(hist_emb),
        "hist_emb_valid": torch.from_numpy(hist_emb_valid),
        "hist_cat": torch.from_numpy(hist_cat),
        "hist_et": torch.from_numpy(hist_et),
        "hist_src": torch.from_numpy(hist_src),
        "hist_age_pos": torch.from_numpy(hist_age_pos),
        "hist_valid": torch.from_numpy(hist_valid),
        "hist_item_id": torch.from_numpy(hist_item_id),
        "lengths": torch.tensor(lengths, dtype=torch.int64),
    }


class LengthBucketedDistributedSampler(Sampler[List[int]]):
    """Length-bucketed DDP batch sampler with synchronized sequence lengths across ranks.

    Groups indices into length-sorted super-batches of size `num_replicas * batch_size`,
    shuffles the super-batch order every epoch, and slices each rank's local batch
    from the same super-batch so all DDP ranks process nearly identical sequence lengths
    at every step.
    """

    def __init__(
        self,
        lengths: np.ndarray,
        batch_size: int,
        num_replicas: int = 1,
        rank: int = 0,
        shuffle: bool = True,
        drop_last: bool = True,
        seed: int = 951,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if num_replicas <= 0:
            raise ValueError(f"num_replicas must be positive, got {num_replicas}")
        if not (0 <= rank < num_replicas):
            raise ValueError(f"rank ({rank}) must be in [0, {num_replicas})")

        self.lengths = np.asarray(lengths, dtype=np.float64)
        self.batch_size = int(batch_size)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0

        self.super_batch_size = self.batch_size * self.num_replicas
        n = len(self.lengths)
        if n == 0:
            self.num_batches = 0
        elif self.drop_last and n >= self.super_batch_size:
            self.num_batches = n // self.super_batch_size
        else:
            self.num_batches = max(1, (n + self.super_batch_size - 1) // self.super_batch_size)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        n = len(self.lengths)
        if n == 0 or self.num_batches == 0:
            return iter([])

        rng = np.random.default_rng(self.seed + self.epoch * 10007)
        if self.shuffle:
            # Random tie-breaking within identical lengths, fresh every epoch
            sort_keys = self.lengths + rng.random(n) * 0.99
            order = np.argsort(sort_keys, kind="mergesort")
        else:
            order = np.argsort(self.lengths, kind="mergesort")

        total_needed = self.num_batches * self.super_batch_size
        if len(order) < total_needed:
            pad = np.resize(order, total_needed - len(order))
            order = np.concatenate([order, pad])
        else:
            order = order[:total_needed]

        super_batches = order.reshape(self.num_batches, self.super_batch_size)
        if self.shuffle:
            sb_perm = rng.permutation(self.num_batches)
            super_batches = super_batches[sb_perm]

        start_col = self.rank * self.batch_size
        end_col = start_col + self.batch_size
        local_batches = super_batches[:, start_col:end_col]

        return (row.tolist() for row in local_batches)


class ValHistoryEvalDataset(Dataset):
    """Held-out `val` history evaluation dataset (label-free, last-event prediction).

    Selects `val` feeds with `H >= 2` whose newest event (raw index `0`, chronological
    index `H - 1`) has a valid non-zero item embedding (`hist_emb_idx >= 0`).
    Returns the strictly causal prefix `0 .. H-2` (chronological `old -> new`,
    with `age_pos = H-1 .. 1`) and the held-out newest event target (`H - 1`).
    """

    def __init__(
        self,
        val_dir: str | Path,
        max_len: int = DEFAULT_MAX_LEN,
    ) -> None:
        self.val_dir = Path(val_dir)
        self.max_len = int(max_len)
        self._mm: Optional[Dict[str, np.ndarray]] = None

        hist_indptr = np.asarray(_open_allowed_memmap(self.val_dir, "hist_indptr.npy"), dtype=np.int64)
        hist_emb_idx = _open_allowed_memmap(self.val_dir, "hist_emb_idx.npy")
        item_emb_fp16 = _open_allowed_memmap(self.val_dir, "item_emb_fp16.npy")
        n_vocab = int(item_emb_fp16.shape[0])

        starts = hist_indptr[:-1]
        ends = hist_indptr[1:]
        lengths = ends - starts

        eligible_len = np.flatnonzero(lengths >= 2)
        if len(eligible_len) == 0:
            self.feed_idx = np.empty(0, dtype=np.int32)
            self.total_val_feeds = int(len(starts))
            return

        newest_pos = starts[eligible_len]
        newest_eidx = np.asarray(hist_emb_idx[newest_pos], dtype=np.int64)
        valid_eidx_mask = (newest_eidx >= 0) & (newest_eidx < n_vocab)
        cand_feeds = eligible_len[valid_eidx_mask]
        cand_eidx = newest_eidx[valid_eidx_mask]

        if len(cand_feeds) > 0:
            tgt_vecs = np.asarray(item_emb_fp16[cand_eidx], dtype=np.float32)
            norms = np.linalg.norm(tgt_vecs, axis=1)
            ok = np.isfinite(norms) & (norms > 1e-6)
            cand_feeds = cand_feeds[ok]

        self.feed_idx = cand_feeds.astype(np.int32)
        self.total_val_feeds = int(len(starts))

    def _ensure_open(self) -> Dict[str, np.ndarray]:
        if self._mm is None:
            self._mm = {
                "hist_indptr": _open_allowed_memmap(self.val_dir, "hist_indptr.npy"),
                "hist_item_id": _open_allowed_memmap(self.val_dir, "hist_item_id.npy"),
                "hist_cat_id": _open_allowed_memmap(self.val_dir, "hist_cat_id.npy"),
                "hist_emb_idx": _open_allowed_memmap(self.val_dir, "hist_emb_idx.npy"),
                "hist_event_type": _open_allowed_memmap(self.val_dir, "hist_event_type.npy"),
                "hist_source": _open_allowed_memmap(self.val_dir, "hist_source.npy"),
                "item_emb_fp16": _open_allowed_memmap(self.val_dir, "item_emb_fp16.npy"),
            }
        return self._mm

    def __len__(self) -> int:
        return int(len(self.feed_idx))

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray | int]:
        mm = self._ensure_open()
        f_i = int(self.feed_idx[idx])
        s = int(mm["hist_indptr"][f_i])
        e = int(mm["hist_indptr"][f_i + 1])

        h_total = min(e - s, self.max_len)
        h_pref = h_total - 1  # >= 1

        item_emb_tbl = mm["item_emb_fp16"]
        n_vocab = int(item_emb_tbl.shape[0])

        # Target is raw index `s` (chronological H-1, newest event)
        tgt_eidx = int(mm["hist_emb_idx"][s])
        tgt_emb = np.asarray(item_emb_tbl[tgt_eidx], dtype=np.float32)
        tgt_norm = float(np.linalg.norm(tgt_emb))
        if tgt_norm > 1e-6:
            tgt_emb = tgt_emb / tgt_norm
        tgt_item_id = int(mm["hist_item_id"][s])
        tgt_cat = int(np.clip(int(mm["hist_cat_id"][s]), 0, CAT_VOCAB - 1))
        tgt_et = int(np.clip(int(mm["hist_event_type"][s]), 0, ET_VOCAB - 1))

        # Prefix is raw slice [s+1 : s+h_total], reversed to chronological old -> new
        p_start = s + 1
        p_end = s + h_total
        cat_ids = np.clip(
            np.asarray(mm["hist_cat_id"][p_start:p_end][::-1], dtype=np.int64),
            0,
            CAT_VOCAB - 1,
        )
        et_ids = np.clip(
            np.asarray(mm["hist_event_type"][p_start:p_end][::-1], dtype=np.int64),
            0,
            ET_VOCAB - 1,
        )
        src_ids = np.clip(
            np.asarray(mm["hist_source"][p_start:p_end][::-1], dtype=np.int64),
            0,
            SRC_VOCAB - 1,
        )
        emb_idx = np.asarray(mm["hist_emb_idx"][p_start:p_end][::-1], dtype=np.int64)
        emb_valid_bool = (emb_idx >= 0) & (emb_idx < n_vocab)

        hist_emb = np.zeros((h_pref, EMB_DIM), dtype=np.float32)
        valid_pos = np.flatnonzero(emb_valid_bool)
        if len(valid_pos) > 0:
            vecs = np.asarray(item_emb_tbl[emb_idx[valid_pos]], dtype=np.float32)
            finite_rows = np.all(np.isfinite(vecs), axis=1)
            if not np.all(finite_rows):
                vecs[~finite_rows] = 0.0
                emb_valid_bool[valid_pos[~finite_rows]] = False
            hist_emb[valid_pos] = vecs

        # age_pos for prefix 0..H-2 matches causal training positions [H-1, H-2, ..., 1]
        age_pos = np.arange(h_total - 1, 0, -1, dtype=np.int64)

        return {
            "length": h_pref,
            "hist_emb": hist_emb,
            "hist_emb_valid": emb_valid_bool.astype(np.float32),
            "hist_cat": cat_ids,
            "hist_et": et_ids,
            "hist_src": src_ids,
            "hist_age_pos": age_pos,
            "target_emb": tgt_emb,
            "target_item_id": tgt_item_id,
            "target_cat": tgt_cat,
            "target_et": tgt_et,
        }


def collate_val_eval_batch(batch: List[Dict[str, np.ndarray | int]]) -> Dict[str, torch.Tensor]:
    """Collate prefix sequences and held-out last-event targets for `val` evaluation."""
    bsz = len(batch)
    lengths = [int(item["length"]) for item in batch]
    max_l = max(1, max(lengths))

    hist_emb = np.zeros((bsz, max_l, EMB_DIM), dtype=np.float32)
    hist_emb_valid = np.zeros((bsz, max_l), dtype=np.float32)
    hist_cat = np.zeros((bsz, max_l), dtype=np.int64)
    hist_et = np.zeros((bsz, max_l), dtype=np.int64)
    hist_src = np.zeros((bsz, max_l), dtype=np.int64)
    hist_age_pos = np.zeros((bsz, max_l), dtype=np.int64)
    hist_valid = np.zeros((bsz, max_l), dtype=np.bool_)

    target_emb = np.zeros((bsz, EMB_DIM), dtype=np.float32)
    target_item_id = np.zeros((bsz,), dtype=np.int64)
    target_cat = np.zeros((bsz,), dtype=np.int64)
    target_et = np.zeros((bsz,), dtype=np.int64)

    for i, item in enumerate(batch):
        h_pref = lengths[i]
        hist_emb[i, :h_pref] = item["hist_emb"]
        hist_emb_valid[i, :h_pref] = item["hist_emb_valid"]
        hist_cat[i, :h_pref] = item["hist_cat"]
        hist_et[i, :h_pref] = item["hist_et"]
        hist_src[i, :h_pref] = item["hist_src"]
        hist_age_pos[i, :h_pref] = item["hist_age_pos"]
        hist_valid[i, :h_pref] = True

        target_emb[i] = item["target_emb"]
        target_item_id[i] = int(item["target_item_id"])
        target_cat[i] = int(item["target_cat"])
        target_et[i] = int(item["target_et"])

    return {
        "hist_emb": torch.from_numpy(hist_emb),
        "hist_emb_valid": torch.from_numpy(hist_emb_valid),
        "hist_cat": torch.from_numpy(hist_cat),
        "hist_et": torch.from_numpy(hist_et),
        "hist_src": torch.from_numpy(hist_src),
        "hist_age_pos": torch.from_numpy(hist_age_pos),
        "hist_valid": torch.from_numpy(hist_valid),
        "lengths": torch.tensor(lengths, dtype=torch.int64),
        "target_emb": torch.from_numpy(target_emb),
        "target_item_id": torch.from_numpy(target_item_id),
        "target_cat": torch.from_numpy(target_cat),
        "target_et": torch.from_numpy(target_et),
    }


def build_val_candidate_pool(
    val_dir: str | Path,
    pool_size: int = 4096,
    seed: int = 951,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a deterministic pool of up to `pool_size` unique valid `val` history items.

    Uses strictly `val/hist_item_id.npy`, `val/hist_emb_idx.npy`, and `val/item_emb_fp16.npy`.
    Returns `(pool_embs [P, 128] float32 L2-normalized, pool_item_ids [P] int64)`.
    """
    vdir = Path(val_dir)
    hist_item_id = np.asarray(_open_allowed_memmap(vdir, "hist_item_id.npy"), dtype=np.int64)
    hist_emb_idx = np.asarray(_open_allowed_memmap(vdir, "hist_emb_idx.npy"), dtype=np.int64)
    item_emb_fp16 = _open_allowed_memmap(vdir, "item_emb_fp16.npy")
    n_vocab = int(item_emb_fp16.shape[0])

    valid_mask = (hist_emb_idx >= 0) & (hist_emb_idx < n_vocab)
    v_items = hist_item_id[valid_mask]
    v_eidx = hist_emb_idx[valid_mask]

    if len(v_items) == 0:
        return np.zeros((0, EMB_DIM), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    uniq_items, first_pos = np.unique(v_items, return_index=True)
    uniq_eidx = v_eidx[first_pos]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq_items))
    # Over-sample slightly in case any entry has zero/non-finite norm
    take_n = min(len(perm), max(pool_size + 256, pool_size))
    sel = perm[:take_n]

    cand_items = uniq_items[sel]
    cand_eidx = uniq_eidx[sel]
    vecs = np.asarray(item_emb_fp16[cand_eidx], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1)
    good = np.isfinite(norms) & (norms > 1e-6)

    vecs = vecs[good]
    norms = norms[good]
    cand_items = cand_items[good]

    if len(cand_items) > pool_size:
        vecs = vecs[:pool_size]
        norms = norms[:pool_size]
        cand_items = cand_items[:pool_size]

    pool_embs = (vecs / norms[:, None]).astype(np.float32, copy=False)
    return pool_embs, cand_items.astype(np.int64, copy=False)
