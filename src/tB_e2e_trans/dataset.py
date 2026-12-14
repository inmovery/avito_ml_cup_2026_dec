"""Memmap dataset, length-bucketed DDP samplers, and permutation-invariant candidate feature prep for Track B.

Strict invariants:
- Variant A storage: item/user embeddings in float16, cand_f1_f5 in float32.
- Late validation lock: for split == 'val', STRICTLY ONLY opens 'cand_target_early_only.npy'.
  NEVER touches locked late validation labels.
- History order: reversed from raw newest-first (0..H-1) into chronological old -> new order
  (oldest at index 0 with age_pos=H-1, newest at index H-1 with age_pos=0, right-padded to L >= 1).
- H == 0 and emb_idx == -1 safety: zeroed embeddings with explicit validity flags; L >= 1 always.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")


def compute_cand_feed_features(
    cand_f1_f5: torch.Tensor,
    cand_valid: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Compute strictly permutation-invariant per-feed features from cand_f1_f5 in float32.

    All reductions (mean, std, tie-safe mid-rank percentile, exact median of f4) are computed
    strictly over valid candidates (cand_valid == True) and masked to 0 on padded slots.
    Tie-safe mid-rank guarantees exact permutation invariance even when ties occur (e.g. f2 == 0).

    Args:
        cand_f1_f5: ``[B, M, 5]`` float tensor of raw f1..f5 candidate features.
        cand_valid: ``[B, M]`` bool tensor indicating non-padded candidates.

    Returns:
        Dictionary of float32 tensors:
            - ``f_raw``: ``[B, M, 5]``
            - ``f_z``: ``[B, M, 5]`` per-feed z-score clamped to ``[-10, 10]``
            - ``f_pct``: ``[B, M, 5]`` tie-safe per-feed mid-rank percentile in ``[0, 1]``
            - ``f4_minus_med``: ``[B, M, 1]`` ``f4 - feed_med_f4``
            - ``f4_times_f5``: ``[B, M, 1]`` ``f4 * f5``
            - ``f1_times_f4``: ``[B, M, 1]`` ``f1 * f4``
            - ``f2_is_zero``: ``[B, M, 1]`` exact indicator ``(f2 == 0.0)``
            - ``feed_len``: ``[B]`` float valid candidate count per feed
    """
    amp_dev = "cuda" if cand_f1_f5.device.type == "cuda" else "cpu"
    with torch.amp.autocast(device_type=amp_dev, enabled=False):
        valid = cand_valid.bool()
        valid_f = valid.float()  # [B, M]
        valid_f3 = valid_f.unsqueeze(-1)  # [B, M, 1]
        cnt = valid_f.sum(dim=1)  # [B]
        cnt_safe = cnt.clamp_min(1.0)

        f_raw = cand_f1_f5.float() * valid_f3  # [B, M, 5]

        # 1. Per-feed z-score strictly over valid candidates
        mean = f_raw.sum(dim=1, keepdim=True) / cnt_safe[:, None, None]  # [B, 1, 5]
        diff = (cand_f1_f5.float() - mean) * valid_f3
        var = (diff * diff).sum(dim=1, keepdim=True) / cnt_safe[:, None, None]
        std = torch.sqrt(var + 1e-6)
        f_z = (diff / std).clamp(-10.0, 10.0) * valid_f3  # [B, M, 5]

        # 2. Exact tie-safe mid-rank percentile via sorted sequence + searchsorted
        # Shape [B, 5, M]: fill padded slots with +inf so valid values occupy 0..M_b-1 after sort.
        f_t = cand_f1_f5.float().transpose(1, 2).contiguous()  # [B, 5, M]
        v_t = valid[:, None, :].expand_as(f_t)
        f_for_sort = torch.where(v_t, f_t, torch.full_like(f_t, float("inf")))
        sorted_vals, _ = torch.sort(f_for_sort, dim=-1)  # [B, 5, M]
        # Replace padded query values with 0.0 (finite) so searchsorted never searches for +inf.
        f_query = torch.where(v_t, f_t, torch.zeros_like(f_t))
        left = torch.searchsorted(sorted_vals, f_query, side="left").float()
        right = torch.searchsorted(sorted_vals, f_query, side="right").float()
        mid_rank = 0.5 * (left + right - 1.0)
        denom = (cnt - 1.0).clamp_min(1.0)[:, None, None]
        f_pct = (mid_rank / denom).transpose(1, 2).contiguous() * valid_f3  # [B, M, 5]

        # 3. Exact median of f4 (column index 3) from already-sorted f4 valid prefix
        cnt_long = valid.long().sum(dim=1, keepdim=True)  # [B, 1]
        lo_idx = ((cnt_long - 1) // 2).clamp_min(0)
        hi_idx = (cnt_long // 2).clamp_min(0)
        s_f4 = sorted_vals[:, 3, :]  # [B, M]
        # Guard against empty feed (impossible in Avito M>=5, safe for synthetic tests)
        lo_val = s_f4.gather(1, lo_idx)
        hi_val = s_f4.gather(1, hi_idx)
        med_f4 = torch.where(cnt_long > 0, 0.5 * (lo_val + hi_val), torch.zeros_like(lo_val))  # [B, 1]

        f1 = f_raw[..., 0:1]
        f2 = f_raw[..., 1:2]
        f4 = f_raw[..., 3:4]
        f5 = f_raw[..., 4:5]

        f4_minus_med = (f4 - med_f4.unsqueeze(-1)) * valid_f3
        f4_times_f5 = (f4 * f5) * valid_f3
        f1_times_f4 = (f1 * f4) * valid_f3
        f2_is_zero = ((f2 == 0.0) & valid.unsqueeze(-1)).float()

        return {
            "f_raw": f_raw,
            "f_z": f_z,
            "f_pct": f_pct,
            "f4_minus_med": f4_minus_med,
            "f4_times_f5": f4_times_f5,
            "f1_times_f4": f1_times_f4,
            "f2_is_zero": f2_is_zero,
            "feed_len": cnt,
        }


class AvitoMemmapFeedDataset(Dataset):
    """Feed-level memmap dataset for Avito v2 (train / val / test).

    Opens large memmaps lazily per worker process so multi-worker PyTorch DataLoaders
    avoid pickling or sharing file handles across workers.
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        max_hist_len: int = 256,
        max_feeds: int = 0,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split!r}")
        self.data_dir = Path(data_dir)
        self.split = split
        self.split_dir = self.data_dir / split
        self.max_hist_len = int(max_hist_len)

        feed_indptr_mm = np.load(self.split_dir / "feed_indptr.npy", mmap_mode="r")
        total_feeds = int(len(feed_indptr_mm) - 1)
        self.n_feeds = min(total_feeds, int(max_feeds)) if max_feeds > 0 else total_feeds
        self.feed_indptr = np.asarray(feed_indptr_mm[: self.n_feeds + 1], dtype=np.int64)
        self.feed_lens = np.diff(self.feed_indptr).astype(np.int32)
        self.n_cand_rows = int(self.feed_indptr[-1])
        del feed_indptr_mm

        hist_indptr_mm = np.load(self.split_dir / "hist_indptr.npy", mmap_mode="r")
        self.hist_indptr = np.asarray(hist_indptr_mm[: self.n_feeds + 1], dtype=np.int64)
        del hist_indptr_mm

        self.has_pos = split == "train"
        self.has_target = split in ("train", "val")

        # Worker-local lazily opened memmaps
        self._opened = False
        self._user_id: Optional[np.ndarray] = None
        self._user_emb_fp16: Optional[np.ndarray] = None
        self._item_emb_fp16: Optional[np.ndarray] = None
        self._cand_cat_id: Optional[np.ndarray] = None
        self._cand_emb_idx: Optional[np.ndarray] = None
        self._cand_f1_f5: Optional[np.ndarray] = None
        self._cand_pos: Optional[np.ndarray] = None
        self._cand_target: Optional[np.ndarray] = None
        self._hist_cat_id: Optional[np.ndarray] = None
        self._hist_emb_idx: Optional[np.ndarray] = None
        self._hist_event_type: Optional[np.ndarray] = None
        self._hist_source: Optional[np.ndarray] = None
        self._n_item_emb: int = 0

    def _ensure_open(self) -> None:
        if self._opened:
            return
        d = self.split_dir
        self._user_id = np.load(d / "user_id.npy", mmap_mode="r")
        self._user_emb_fp16 = np.load(d / "user_emb_fp16.npy", mmap_mode="r")
        self._item_emb_fp16 = np.load(d / "item_emb_fp16.npy", mmap_mode="r")
        self._n_item_emb = int(self._item_emb_fp16.shape[0])

        self._cand_cat_id = np.load(d / "cand_cat_id.npy", mmap_mode="r")
        self._cand_emb_idx = np.load(d / "cand_emb_idx.npy", mmap_mode="r")
        self._cand_f1_f5 = np.load(d / "cand_f1_f5.npy", mmap_mode="r")

        if self.has_pos:
            self._cand_pos = np.load(d / "cand_pos.npy", mmap_mode="r")
        if self.split == "train":
            self._cand_target = np.load(d / "cand_target.npy", mmap_mode="r")
        elif self.split == "val":
            # STRICT LATE-VAL LOCK: ONLY open cand_target_early_only.npy!
            self._cand_target = np.load(d / "cand_target_early_only.npy", mmap_mode="r")

        self._hist_cat_id = np.load(d / "hist_cat_id.npy", mmap_mode="r")
        self._hist_emb_idx = np.load(d / "hist_emb_idx.npy", mmap_mode="r")
        self._hist_event_type = np.load(d / "hist_event_type.npy", mmap_mode="r")
        self._hist_source = np.load(d / "hist_source.npy", mmap_mode="r")
        self._opened = True

    def __len__(self) -> int:
        return self.n_feeds

    def __getitem__(self, idx: int) -> Dict[str, object]:
        self._ensure_open()
        f = int(idx)

        # ---- Candidates ----
        cs = int(self.feed_indptr[f])
        ce = int(self.feed_indptr[f + 1])
        m = ce - cs

        c_eidx = np.asarray(self._cand_emb_idx[cs:ce], dtype=np.int32)
        c_emb_valid = (c_eidx >= 0) & (c_eidx < self._n_item_emb)
        if m > 0:
            c_safe_eidx = np.where(c_emb_valid, c_eidx, 0)
            c_emb = np.array(self._item_emb_fp16[c_safe_eidx], dtype=np.float16, copy=True)
            if not np.all(c_emb_valid):
                c_emb[~c_emb_valid] = 0.0
        else:
            c_emb = np.zeros((0, 128), dtype=np.float16)

        c_cat = np.ascontiguousarray(np.clip(np.asarray(self._cand_cat_id[cs:ce], dtype=np.int64), 0, 63))
        c_f15 = np.array(self._cand_f1_f5[cs:ce], dtype=np.float32, copy=True)

        u_emb = np.array(self._user_emb_fp16[f], dtype=np.float16, copy=True)
        is_anon = float(int(self._user_id[f]) == 0)

        # ---- History (reverse raw newest-first 0..H-1 -> chronological old -> new) ----
        hs = int(self.hist_indptr[f])
        he = int(self.hist_indptr[f + 1])
        h_raw = he - hs
        h = min(h_raw, self.max_hist_len)

        if h > 0:
            # Take most recent h events [hs : hs + h], then reverse so oldest is 0 and newest is h-1.
            h_eidx = np.ascontiguousarray(np.asarray(self._hist_emb_idx[hs : hs + h], dtype=np.int32)[::-1])
            h_emb_valid = (h_eidx >= 0) & (h_eidx < self._n_item_emb)
            h_safe_eidx = np.where(h_emb_valid, h_eidx, 0)
            h_emb = np.array(self._item_emb_fp16[h_safe_eidx], dtype=np.float16, copy=True)
            if not np.all(h_emb_valid):
                h_emb[~h_emb_valid] = 0.0

            h_cat = np.ascontiguousarray(
                np.clip(np.asarray(self._hist_cat_id[hs : hs + h], dtype=np.int64)[::-1], 0, 63)
            )
            h_et = np.ascontiguousarray(
                np.clip(np.asarray(self._hist_event_type[hs : hs + h], dtype=np.int64)[::-1], 0, 15)
            )
            h_src = np.ascontiguousarray(
                np.clip(np.asarray(self._hist_source[hs : hs + h], dtype=np.int64)[::-1], 0, 31)
            )
            # age_pos: 0 = newest at index h-1, h-1 = oldest at index 0
            h_age_pos = np.arange(h - 1, -1, -1, dtype=np.int64)
        else:
            h_emb = np.zeros((0, 128), dtype=np.float16)
            h_emb_valid = np.zeros((0,), dtype=np.bool_)
            h_cat = np.zeros((0,), dtype=np.int64)
            h_et = np.zeros((0,), dtype=np.int64)
            h_src = np.zeros((0,), dtype=np.int64)
            h_age_pos = np.zeros((0,), dtype=np.int64)

        sample: Dict[str, object] = {
            "feed_idx": f,
            "cand_start": cs,
            "cand_len": m,
            "hist_len": h,
            "user_emb": u_emb,
            "is_anon_user": is_anon,
            "cand_emb": c_emb,
            "cand_emb_valid": np.ascontiguousarray(c_emb_valid, dtype=np.float32),
            "cand_cat": c_cat,
            "cand_f1_f5": c_f15,
            "hist_emb": h_emb,
            "hist_emb_valid": np.ascontiguousarray(h_emb_valid, dtype=np.float32),
            "hist_cat": h_cat,
            "hist_et": h_et,
            "hist_src": h_src,
            "hist_age_pos": h_age_pos,
        }
        if self.has_pos and self._cand_pos is not None:
            sample["cand_pos"] = np.array(self._cand_pos[cs:ce], dtype=np.int64, copy=True)
        if self.has_target and self._cand_target is not None:
            sample["cand_target"] = np.array(self._cand_target[cs:ce], dtype=np.float32, copy=True)
        return sample


def collate_feeds(batch: Sequence[Dict[str, object]]) -> Dict[str, torch.Tensor]:
    """Right-pad candidate lists to M_max and chronological history sequences to L_max >= 1."""
    bsz = len(batch)
    m_max = max(1, max(int(item["cand_len"]) for item in batch))
    l_max = max(1, max(int(item["hist_len"]) for item in batch))

    feed_idx = torch.empty((bsz,), dtype=torch.int64)
    cand_start = torch.empty((bsz,), dtype=torch.int64)
    cand_len = torch.empty((bsz,), dtype=torch.int64)
    hist_len = torch.empty((bsz,), dtype=torch.int64)
    user_emb = torch.zeros((bsz, 128), dtype=torch.float16)
    is_anon_user = torch.zeros((bsz,), dtype=torch.float32)

    cand_emb = torch.zeros((bsz, m_max, 128), dtype=torch.float16)
    cand_emb_valid = torch.zeros((bsz, m_max), dtype=torch.float32)
    cand_cat = torch.zeros((bsz, m_max), dtype=torch.int64)
    cand_f1_f5 = torch.zeros((bsz, m_max, 5), dtype=torch.float32)
    cand_valid = torch.zeros((bsz, m_max), dtype=torch.bool)

    hist_emb = torch.zeros((bsz, l_max, 128), dtype=torch.float16)
    hist_emb_valid = torch.zeros((bsz, l_max), dtype=torch.float32)
    hist_cat = torch.zeros((bsz, l_max), dtype=torch.int64)
    hist_et = torch.zeros((bsz, l_max), dtype=torch.int64)
    hist_src = torch.zeros((bsz, l_max), dtype=torch.int64)
    hist_age_pos = torch.zeros((bsz, l_max), dtype=torch.int64)
    hist_valid = torch.zeros((bsz, l_max), dtype=torch.bool)

    has_pos = "cand_pos" in batch[0]
    has_target = "cand_target" in batch[0]
    cand_pos = torch.zeros((bsz, m_max), dtype=torch.int64) if has_pos else None
    cand_target = torch.zeros((bsz, m_max), dtype=torch.float32) if has_target else None

    for i, item in enumerate(batch):
        m = int(item["cand_len"])
        h = int(item["hist_len"])
        feed_idx[i] = int(item["feed_idx"])
        cand_start[i] = int(item["cand_start"])
        cand_len[i] = m
        hist_len[i] = h
        user_emb[i] = torch.from_numpy(item["user_emb"])
        is_anon_user[i] = float(item["is_anon_user"])

        if m > 0:
            cand_emb[i, :m] = torch.from_numpy(item["cand_emb"])
            cand_emb_valid[i, :m] = torch.from_numpy(item["cand_emb_valid"])
            cand_cat[i, :m] = torch.from_numpy(item["cand_cat"])
            cand_f1_f5[i, :m] = torch.from_numpy(item["cand_f1_f5"])
            cand_valid[i, :m] = True
            if cand_pos is not None:
                cand_pos[i, :m] = torch.from_numpy(item["cand_pos"])
            if cand_target is not None:
                cand_target[i, :m] = torch.from_numpy(item["cand_target"])

        if h > 0:
            hist_emb[i, :h] = torch.from_numpy(item["hist_emb"])
            hist_emb_valid[i, :h] = torch.from_numpy(item["hist_emb_valid"])
            hist_cat[i, :h] = torch.from_numpy(item["hist_cat"])
            hist_et[i, :h] = torch.from_numpy(item["hist_et"])
            hist_src[i, :h] = torch.from_numpy(item["hist_src"])
            hist_age_pos[i, :h] = torch.from_numpy(item["hist_age_pos"])
            hist_valid[i, :h] = True

    out: Dict[str, torch.Tensor] = {
        "feed_idx": feed_idx,
        "cand_start": cand_start,
        "cand_len": cand_len,
        "hist_len": hist_len,
        "user_emb": user_emb,
        "is_anon_user": is_anon_user,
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


class LengthBucketedDistributedBatchSampler(Sampler[List[int]]):
    """Length-bucketed DDP batch sampler minimizing candidate padding while balancing step lengths across ranks.

    Within each epoch:
      1. Randomly permutes all feed indices.
      2. Groups indices into mega-pools of ``batch_size * world_size * pool_mult`` feeds.
      3. Sorts each mega-pool by candidate length ``M`` and slices into batches of ``batch_size``.
      4. Groups ``world_size`` length-adjacent batches into a super-batch so all DDP ranks process
         nearly identical ``M`` on every training step (minimizing DDP barrier stragglers).
      5. Shuffles super-batches globally so SGD sees unbiased length mixtures throughout the epoch.
    """

    def __init__(
        self,
        lengths: np.ndarray,
        batch_size: int,
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 951,
        pool_mult: int = 32,
        drop_last: bool = True,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if num_replicas <= 0 or not (0 <= rank < num_replicas):
            raise ValueError(f"Invalid rank={rank} for num_replicas={num_replicas}")

        self.lengths = np.asarray(lengths, dtype=np.int32)
        self.n_samples = int(len(self.lengths))
        self.batch_size = int(batch_size)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.pool_mult = max(1, int(pool_mult))
        self.drop_last = bool(drop_last)
        self.epoch = 0

        self._num_steps = self._compute_num_steps()

    def _compute_num_steps(self) -> int:
        if self.n_samples == 0:
            return 0
        super_size = self.batch_size * self.num_replicas
        if self.num_replicas == 1:
            if self.drop_last and self.n_samples >= self.batch_size:
                return self.n_samples // self.batch_size
            return int(math.ceil(self.n_samples / self.batch_size))
        if self.drop_last and self.n_samples >= super_size:
            return self.n_samples // super_size
        return max(1, int(math.ceil(self.n_samples / super_size)))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self._num_steps

    def __iter__(self) -> Iterator[List[int]]:
        if self.n_samples == 0:
            return iter([])

        rng = np.random.default_rng(self.seed + 1000003 * self.epoch)
        perm = rng.permutation(self.n_samples)

        super_size = self.batch_size * self.num_replicas
        if self.num_replicas == 1:
            n_target = (
                (self.n_samples // self.batch_size) * self.batch_size
                if (self.drop_last and self.n_samples >= self.batch_size)
                else self.n_samples
            )
            perm = perm[:n_target]
            pool_size = max(self.batch_size, self.batch_size * self.pool_mult)
            batches: List[List[int]] = []
            for start in range(0, len(perm), pool_size):
                chunk = perm[start : start + pool_size]
                order = np.argsort(self.lengths[chunk], kind="mergesort")
                sorted_chunk = chunk[order]
                for b_start in range(0, len(sorted_chunk), self.batch_size):
                    batches.append(sorted_chunk[b_start : b_start + self.batch_size].tolist())
            batch_order = rng.permutation(len(batches))
            return iter([batches[int(i)] for i in batch_order])

        # Multi-replica DDP path: exact same number of steps across all ranks.
        if self.drop_last and self.n_samples >= super_size:
            n_target = (self.n_samples // super_size) * super_size
            work_idx = perm[:n_target]
        else:
            n_target = self._num_steps * super_size
            if n_target > self.n_samples:
                pad = rng.choice(perm, size=n_target - self.n_samples, replace=(n_target - self.n_samples > self.n_samples))
                work_idx = np.concatenate([perm, pad])
            else:
                work_idx = perm[:n_target]

        pool_size = super_size * self.pool_mult
        super_batches: List[List[List[int]]] = []
        for start in range(0, len(work_idx), pool_size):
            chunk = work_idx[start : start + pool_size]
            order = np.argsort(self.lengths[chunk], kind="mergesort")
            sorted_chunk = chunk[order]
            for sb_start in range(0, len(sorted_chunk), super_size):
                sb = sorted_chunk[sb_start : sb_start + super_size]
                rank_batches = [
                    sb[r * self.batch_size : (r + 1) * self.batch_size].tolist()
                    for r in range(self.num_replicas)
                ]
                super_batches.append(rank_batches)

        sb_order = rng.permutation(len(super_batches))
        rank_stream: List[List[int]] = []
        for sb_idx in sb_order:
            # Randomize which rank gets which batch inside the length-matched super-batch
            r_perm = rng.permutation(self.num_replicas)
            rank_stream.append(super_batches[int(sb_idx)][int(r_perm[self.rank])])
        return iter(rank_stream)


class InferenceLengthBucketedBatchSampler(Sampler[List[int]]):
    """Deterministic, non-overlapping length-bucketed batch sampler for val/test inference.

    Every feed index in ``0..N-1`` is yielded on STRICTLY ONE rank with zero drops and zero
    duplicates. Sorts descending by feed length so peak CUDA memory is allocated immediately.
    """

    def __init__(
        self,
        lengths: np.ndarray,
        batch_size: int,
        num_replicas: int = 1,
        rank: int = 0,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if num_replicas <= 0 or not (0 <= rank < num_replicas):
            raise ValueError(f"Invalid rank={rank} for num_replicas={num_replicas}")

        lengths = np.asarray(lengths, dtype=np.int32)
        order = np.argsort(-lengths, kind="mergesort")
        all_batches = [
            order[s : s + batch_size].tolist()
            for s in range(0, len(order), batch_size)
        ]
        # Strided assignment balances work across all ranks while keeping strict disjointness.
        self._rank_batches: List[List[int]] = [
            all_batches[i] for i in range(rank, len(all_batches), num_replicas)
        ]

    def __len__(self) -> int:
        return len(self._rank_batches)

    def __iter__(self) -> Iterator[List[int]]:
        return iter(self._rank_batches)
