"""Memmap Dataset, Length-Bucketed DDP Sampler, and Collation for Track C (`tC_hstu_ranker`).

Invariants:
- `NUMPY_MADVISE_HUGEPAGE=0` enforced before opening memmaps.
- STRICT VAL LOCK: for `split == "val"`, ONLY `cand_target_early_only.npy` is opened.
- History events are reversed from raw `new -> old` (`0..H-1`) into chronological
  `old -> new` order (`age_pos = H-1..0`, with `0` = newest at `H-1`).
- Missing embeddings (`emb_idx == -1`) are strictly masked to zeros without indexing `-1`.
- Empty histories (`H == 0`) are right-padded to `L >= 1` with `hist_valid` all `False`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

try:
    from src.eval_ndcg import ValMeta, assert_early_only
except ImportError:
    from eval_ndcg import ValMeta, assert_early_only


MAX_HIST_LEN = 256
MAX_POS = 299
PAD_POS_IDX = 300
CAT_VOCAB = 64
ET_VOCAB = 16
SRC_VOCAB = 32


def load_val_meta(
    memmap_dir: Path,
    feed_indices: Optional[np.ndarray] = None,
) -> ValMeta:
    """Load `val_meta.npz` + `val/cand_target_early_only.npy` and verify late lock."""
    os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    memmap_dir = Path(memmap_dir)
    val_dir = memmap_dir / "val"
    npz = np.load(memmap_dir / "val_meta.npz")

    feed_indptr = np.asarray(np.load(val_dir / "feed_indptr.npy", mmap_mode="r"), dtype=np.int64)
    item_id = np.asarray(np.load(val_dir / "cand_item_id.npy", mmap_mode="r"), dtype=np.int64)
    # STRICT INVARIANT: ONLY open cand_target_early_only.npy
    target = np.asarray(np.load(val_dir / "cand_target_early_only.npy", mmap_mode="r"), dtype=np.int8)

    early_mask = np.asarray(npz["early_mask"], dtype=np.bool_)
    is_w4 = np.asarray(npz["is_w4"], dtype=np.bool_)
    is_w4_clean = np.asarray(npz["is_w4_clean"], dtype=np.bool_)
    d36_fold = np.asarray(npz["d36_fold"], dtype=np.int8)

    if feed_indices is not None:
        sel = np.asarray(feed_indices, dtype=np.int64)
        new_indptr = np.zeros(len(sel) + 1, dtype=np.int64)
        item_parts: List[np.ndarray] = []
        target_parts: List[np.ndarray] = []
        ptr = 0
        for i, f in enumerate(sel):
            s, e = int(feed_indptr[f]), int(feed_indptr[f + 1])
            item_parts.append(item_id[s:e])
            target_parts.append(target[s:e])
            ptr += e - s
            new_indptr[i + 1] = ptr
        feed_indptr = new_indptr
        item_id = np.concatenate(item_parts) if item_parts else np.empty(0, dtype=np.int64)
        target = np.concatenate(target_parts) if target_parts else np.empty(0, dtype=np.int8)
        early_mask = early_mask[sel]
        is_w4 = is_w4[sel]
        is_w4_clean = is_w4_clean[sel]
        d36_fold = d36_fold[sel]

    meta = ValMeta(
        feed_indptr=feed_indptr,
        item_id=item_id,
        target=target,
        early_mask=early_mask,
        is_w4=is_w4,
        is_w4_clean=is_w4_clean,
        d36_fold=d36_fold,
    )
    assert_early_only(meta)
    return meta


class AvitoMemmapDataset(Dataset):
    """Feed-level read-only memmap dataset with lazy worker file opening."""

    def __init__(
        self,
        memmap_dir: Path,
        split: str,
        feed_indices: Optional[Sequence[int]] = None,
        max_hist_len: int = MAX_HIST_LEN,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split!r}")
        os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

        self.memmap_dir = Path(memmap_dir)
        self.split = split
        self.split_dir = self.memmap_dir / split
        self.max_hist_len = int(max_hist_len)

        # Read lightweight index metadata for length bucketing & sizing
        feed_indptr = np.load(self.split_dir / "feed_indptr.npy", mmap_mode="r")
        hist_indptr = np.load(self.split_dir / "hist_indptr.npy", mmap_mode="r")
        self.total_split_feeds = int(len(feed_indptr) - 1)
        self.total_split_cands = int(feed_indptr[-1])

        if feed_indices is None:
            self.feed_indices = np.arange(self.total_split_feeds, dtype=np.int64)
        else:
            self.feed_indices = np.asarray(feed_indices, dtype=np.int64)

        all_feed_lens = np.diff(feed_indptr)
        all_hist_lens = np.minimum(np.diff(hist_indptr), self.max_hist_len)
        self.feed_lens = all_feed_lens[self.feed_indices].astype(np.int32, copy=True)
        self.hist_lens = all_hist_lens[self.feed_indices].astype(np.int32, copy=True)

        # Lazily opened per-worker memmaps
        self._opened = False
        self._feed_indptr = None
        self._hist_indptr = None
        self._user_id = None
        self._user_emb = None
        self._item_emb = None
        self._n_item_emb = 0
        self._cand_cat = None
        self._cand_eidx = None
        self._cand_f15 = None
        self._cand_pos = None
        self._cand_target = None
        self._hist_cat = None
        self._hist_et = None
        self._hist_src = None
        self._hist_eidx = None

    def _ensure_open(self) -> None:
        if self._opened:
            return
        os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
        d = self.split_dir
        self._feed_indptr = np.load(d / "feed_indptr.npy", mmap_mode="r")
        self._hist_indptr = np.load(d / "hist_indptr.npy", mmap_mode="r")
        self._user_id = np.load(d / "user_id.npy", mmap_mode="r")
        self._user_emb = np.load(d / "user_emb_fp16.npy", mmap_mode="r")
        self._item_emb = np.load(d / "item_emb_fp16.npy", mmap_mode="r")
        self._n_item_emb = int(self._item_emb.shape[0])

        self._cand_cat = np.load(d / "cand_cat_id.npy", mmap_mode="r")
        self._cand_eidx = np.load(d / "cand_emb_idx.npy", mmap_mode="r")
        self._cand_f15 = np.load(d / "cand_f1_f5.npy", mmap_mode="r")

        if self.split == "train":
            self._cand_pos = np.load(d / "cand_pos.npy", mmap_mode="r")
            self._cand_target = np.load(d / "cand_target.npy", mmap_mode="r")
        elif self.split == "val":
            self._cand_pos = None
            # STRICT LOCK: ONLY early-only targets; late 6,880 val feeds are zeroed.
            self._cand_target = np.load(d / "cand_target_early_only.npy", mmap_mode="r")
        else:
            self._cand_pos = None
            self._cand_target = None

        self._hist_cat = np.load(d / "hist_cat_id.npy", mmap_mode="r")
        self._hist_et = np.load(d / "hist_event_type.npy", mmap_mode="r")
        self._hist_src = np.load(d / "hist_source.npy", mmap_mode="r")
        self._hist_eidx = np.load(d / "hist_emb_idx.npy", mmap_mode="r")
        self._opened = True

    def __len__(self) -> int:
        return int(len(self.feed_indices))

    def __getitem__(self, idx: int) -> Dict[str, object]:
        self._ensure_open()
        f = int(self.feed_indices[idx])

        cs = int(self._feed_indptr[f])
        ce = int(self._feed_indptr[f + 1])
        m = ce - cs

        # Candidates
        c_eidx = np.asarray(self._cand_eidx[cs:ce], dtype=np.int64)
        c_emb_valid = (c_eidx >= 0) & (c_eidx < self._n_item_emb)
        c_emb = np.zeros((m, 128), dtype=np.float16)
        if np.any(c_emb_valid):
            c_emb[c_emb_valid] = self._item_emb[c_eidx[c_emb_valid]]

        c_cat = np.clip(np.asarray(self._cand_cat[cs:ce], dtype=np.int64), 0, CAT_VOCAB - 1)
        c_f15 = np.array(self._cand_f15[cs:ce], dtype=np.float32, copy=True)

        # User
        uid = int(self._user_id[f])
        is_anon = 1.0 if uid == 0 else 0.0
        u_emb = np.array(self._user_emb[f], dtype=np.float16, copy=True)

        # History: raw memmap is newest -> oldest (`0..H-1`).
        # Take most recent `min(H, max_hist_len)` events and reverse to chronological `old -> new`.
        hs = int(self._hist_indptr[f])
        he_raw = int(self._hist_indptr[f + 1])
        he = min(he_raw, hs + self.max_hist_len)
        h = he - hs

        if h > 0:
            h_eidx = np.asarray(self._hist_eidx[hs:he], dtype=np.int64)[::-1].copy()
            h_emb_valid = (h_eidx >= 0) & (h_eidx < self._n_item_emb)
            h_emb = np.zeros((h, 128), dtype=np.float16)
            if np.any(h_emb_valid):
                h_emb[h_emb_valid] = self._item_emb[h_eidx[h_emb_valid]]

            h_cat = np.clip(
                np.asarray(self._hist_cat[hs:he], dtype=np.int64)[::-1].copy(),
                0,
                CAT_VOCAB - 1,
            )
            h_et = np.clip(
                np.asarray(self._hist_et[hs:he], dtype=np.int64)[::-1].copy(),
                0,
                ET_VOCAB - 1,
            )
            h_src = np.clip(
                np.asarray(self._hist_src[hs:he], dtype=np.int64)[::-1].copy(),
                0,
                SRC_VOCAB - 1,
            )
            # Chronological: oldest at index 0 has age_pos = h - 1; newest at index h - 1 has age_pos = 0
            h_age_pos = np.arange(h - 1, -1, -1, dtype=np.int64)
            h_emb_valid_f = h_emb_valid.astype(np.float32)
        else:
            h_emb = np.zeros((0, 128), dtype=np.float16)
            h_emb_valid_f = np.zeros((0,), dtype=np.float32)
            h_cat = np.zeros((0,), dtype=np.int64)
            h_et = np.zeros((0,), dtype=np.int64)
            h_src = np.zeros((0,), dtype=np.int64)
            h_age_pos = np.zeros((0,), dtype=np.int64)

        sample: Dict[str, object] = {
            "feed_idx": f,
            "cand_len": m,
            "hist_len": h,
            "is_anon_user": is_anon,
            "user_emb": u_emb,
            "cand_emb": c_emb,
            "cand_emb_valid": c_emb_valid.astype(np.float32),
            "cand_cat": c_cat,
            "cand_f1_f5": c_f15,
            "hist_emb": h_emb,
            "hist_emb_valid": h_emb_valid_f,
            "hist_cat": h_cat,
            "hist_et": h_et,
            "hist_src": h_src,
            "hist_age_pos": h_age_pos,
        }
        if self._cand_pos is not None:
            sample["cand_pos"] = np.clip(
                np.asarray(self._cand_pos[cs:ce], dtype=np.int64), 0, MAX_POS
            )
        if self._cand_target is not None:
            sample["cand_target"] = np.array(
                self._cand_target[cs:ce], dtype=np.float32, copy=True
            )
        return sample


def collate_feeds(batch: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
    """Pad variable-length feeds (`M in [5, 300]`, `H in [0, 256]`) into dense tensors.

    Guarantees `L_max >= 1` so `H == 0` feeds always have well-formed tensors with
    `hist_valid` all `False`.
    """
    bsz = len(batch)
    m_max = max(1, max(int(x["cand_len"]) for x in batch))
    h_max = max(1, max(int(x["hist_len"]) for x in batch))

    has_pos = "cand_pos" in batch[0]
    has_target = "cand_target" in batch[0]

    feed_idx = torch.empty((bsz,), dtype=torch.int64)
    cand_len = torch.empty((bsz,), dtype=torch.int64)
    hist_len = torch.empty((bsz,), dtype=torch.int64)
    is_anon_user = torch.empty((bsz,), dtype=torch.float32)
    user_emb = torch.zeros((bsz, 128), dtype=torch.float16)

    cand_emb = torch.zeros((bsz, m_max, 128), dtype=torch.float16)
    cand_emb_valid = torch.zeros((bsz, m_max), dtype=torch.float32)
    cand_cat = torch.zeros((bsz, m_max), dtype=torch.int64)
    cand_f1_f5 = torch.zeros((bsz, m_max, 5), dtype=torch.float32)
    cand_valid = torch.zeros((bsz, m_max), dtype=torch.bool)

    hist_emb = torch.zeros((bsz, h_max, 128), dtype=torch.float16)
    hist_emb_valid = torch.zeros((bsz, h_max), dtype=torch.float32)
    hist_cat = torch.zeros((bsz, h_max), dtype=torch.int64)
    hist_et = torch.zeros((bsz, h_max), dtype=torch.int64)
    hist_src = torch.zeros((bsz, h_max), dtype=torch.int64)
    hist_age_pos = torch.zeros((bsz, h_max), dtype=torch.int64)
    hist_valid = torch.zeros((bsz, h_max), dtype=torch.bool)

    cand_pos = torch.full((bsz, m_max), PAD_POS_IDX, dtype=torch.int64) if has_pos else None
    cand_target = torch.zeros((bsz, m_max), dtype=torch.float32) if has_target else None

    for b, item in enumerate(batch):
        m = int(item["cand_len"])
        h = int(item["hist_len"])

        feed_idx[b] = int(item["feed_idx"])
        cand_len[b] = m
        hist_len[b] = h
        is_anon_user[b] = float(item["is_anon_user"])
        user_emb[b] = torch.from_numpy(item["user_emb"])

        if m > 0:
            cand_emb[b, :m] = torch.from_numpy(item["cand_emb"])
            cand_emb_valid[b, :m] = torch.from_numpy(item["cand_emb_valid"])
            cand_cat[b, :m] = torch.from_numpy(item["cand_cat"])
            cand_f1_f5[b, :m] = torch.from_numpy(item["cand_f1_f5"])
            cand_valid[b, :m] = True
            if cand_pos is not None:
                cand_pos[b, :m] = torch.from_numpy(item["cand_pos"])
            if cand_target is not None:
                cand_target[b, :m] = torch.from_numpy(item["cand_target"])

        if h > 0:
            hist_emb[b, :h] = torch.from_numpy(item["hist_emb"])
            hist_emb_valid[b, :h] = torch.from_numpy(item["hist_emb_valid"])
            hist_cat[b, :h] = torch.from_numpy(item["hist_cat"])
            hist_et[b, :h] = torch.from_numpy(item["hist_et"])
            hist_src[b, :h] = torch.from_numpy(item["hist_src"])
            hist_age_pos[b, :h] = torch.from_numpy(item["hist_age_pos"])
            hist_valid[b, :h] = True

    out: Dict[str, torch.Tensor] = {
        "feed_idx": feed_idx,
        "cand_len": cand_len,
        "hist_len": hist_len,
        "is_anon_user": is_anon_user,
        "user_emb": user_emb,
        "cand_emb": cand_emb,
        "cand_emb_valid": cand_emb_valid,
        "cand_cat": cand_cat,
        "cand_f1_f5": cand_f1_f5,
        "cand_valid": cand_valid,
        "hist_emb": hist_emb,
        "hist_emb_valid": hist_emb_valid,
        "hist_cat": hist_cat,
        "hist_et": hist_et,
        "hist_src": hist_src,
        "hist_age_pos": hist_age_pos,
        "hist_valid": hist_valid,
    }
    if cand_pos is not None:
        out["cand_pos"] = cand_pos
    if cand_target is not None:
        out["cand_target"] = cand_target
    return out


class LengthBucketedDDPBatchSampler(Sampler[List[int]]):
    """Length-bucketed DDP batch sampler minimizing padding and inter-rank stragglers.

    In training (`shuffle=True`):
      1. Shuffles all feed indices and chunks them into megabatches.
      2. Sorts each megabatch by `(M, H)` cost so similarly sized feeds batch together.
      3. Slices into global steps of `batch_size * world_size` and assigns feeds
         round-robin (`rank::world_size`) so all DDP ranks receive matched shapes.
      4. Shuffles global step order across the epoch to prevent length-curriculum drift.

    In eval (`shuffle=False, drop_last=False`):
      1. Sorts all feeds descending by `(M, H)` cost.
      2. Shards disjointly across ranks (`rank::world_size`) with zero drops/duplicates.
    """

    def __init__(
        self,
        feed_lens: np.ndarray,
        hist_lens: np.ndarray,
        batch_size: int,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 951,
        shuffle: bool = True,
        drop_last: bool = True,
        megabatch_mult: int = 32,
    ) -> None:
        self.feed_lens = np.asarray(feed_lens, dtype=np.int64)
        self.hist_lens = np.asarray(hist_lens, dtype=np.int64)
        self.cost = self.feed_lens * 512 + self.hist_lens
        self.n = int(len(self.feed_lens))
        self.batch_size = int(max(1, batch_size))
        self.rank = int(rank)
        self.world_size = int(max(1, world_size))
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.megabatch_mult = int(max(1, megabatch_mult))
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        if self.n == 0:
            return 0
        if self.shuffle:
            global_bs = self.batch_size * self.world_size
            if self.n < global_bs:
                return 1
            if self.drop_last:
                return self.n // global_bs
            return (self.n + global_bs - 1) // global_bs
        # Eval mode: disjoint shard per rank
        rank_count = (self.n - self.rank + self.world_size - 1) // self.world_size
        if rank_count <= 0:
            return 0
        return (rank_count + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[List[int]]:
        if self.n == 0:
            return

        if not self.shuffle:
            order = np.argsort(-self.cost, kind="mergesort")
            rank_indices = order[self.rank :: self.world_size]
            for start in range(0, len(rank_indices), self.batch_size):
                yield rank_indices[start : start + self.batch_size].tolist()
            return

        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        global_bs = self.batch_size * self.world_size
        perm = rng.permutation(self.n)

        if self.n < global_bs:
            # Tiny dataset fallback: pad deterministically to 1 full global step
            pad_idx = rng.integers(0, self.n, size=global_bs - self.n)
            full = np.concatenate([perm, perm[pad_idx]])
            order = full[np.argsort(self.cost[full], kind="mergesort")]
            yield order[self.rank :: self.world_size].tolist()
            return

        if self.drop_last:
            n_usable = (self.n // global_bs) * global_bs
            usable = perm[:n_usable]
        else:
            rem = self.n % global_bs
            if rem != 0:
                usable = np.concatenate([perm, perm[: global_bs - rem]])
            else:
                usable = perm

        megabatch_size = global_bs * self.megabatch_mult
        global_steps: List[np.ndarray] = []
        for mb_start in range(0, len(usable), megabatch_size):
            mb = usable[mb_start : mb_start + megabatch_size]
            mb_sorted = mb[np.argsort(self.cost[mb], kind="mergesort")]
            for st in range(0, len(mb_sorted), global_bs):
                global_steps.append(mb_sorted[st : st + global_bs])

        step_order = rng.permutation(len(global_steps))
        for si in step_order:
            step = global_steps[int(si)]
            yield step[self.rank :: self.world_size].tolist()
