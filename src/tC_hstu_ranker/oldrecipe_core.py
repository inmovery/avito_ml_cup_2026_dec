"""Old winning training recipe for the v2 neural families (T-C v2 and T-B v2).

What is ported from the public package ``avito_ranker`` (Copyright (c) 2026 Avito ML Cup 2026
team, MIT License, see ``avito_ranker_repo/LICENSE``; ``training/loss.py``, ``training/cooldown.py``,
``training/train.py``, ``data/loader.py::plan_batches``, ``model/inputs.py``, ``model/dense.py``):

* main loss: softmax cross-entropy of the scores of a feed toward ``clicks / n_clicks``, or toward
  the distillation target ``(1 - w) * clicks / n_clicks + w * softmax(teacher)``; summed over the
  feeds of the batch and divided by the constant ``max_feeds`` (feeds without a click give 0);
* auxiliary loss: a second head ("position head") on the final candidate token learns the production
  display order, target ``softmax(-position / T)``, each feed weighted by ``1 - p_random``; weight
  0.5 until the cooldown, then annealed with the learning rate to 0.1;
* Muon for the hidden matrices + AdamW for the rest, LR 2e-3, wd 0.02, 500 warmup steps, constant,
  then 1 - sqrt cooldown to 3% over the last 20% of the steps (``oldrecipe_optim``);
* in the cooldown, with probability 0.02 a step trains on a batch of exploration feeds
  (``p_random > 0.5`` and at least 50 candidates) instead of the regular batch;
* batches of feeds of similar size: feeds bucketed by size rounded up to 16, a bucket of padded
  size ``m`` cut into batches of ``min(max_feeds, max_candidates // m)`` feeds;
* domain embedding: train feeds mix a "production order" row and a "random order" row with weights
  ``1 - p`` and ``p``; val and test feeds use the random-order row;
* extra per-candidate inputs from ``<dir>/<split>/<name>.npy`` with the fixed scalings of the old
  ``model_full.toml`` (log_count / clip_5 / clip_10 / presence), optional within-feed rank and
  z-score, then a z-standardisation measured once on train batches and stored in the checkpoint;
  they enter through an MLP added to the candidate token and a linear ("wide") term of the score.

The v2 backbone (HSTU + DCNv2 + SetRank of T-C, or the E2E transformer of T-B) is used unchanged:
:class:`OldRecipeRanker` wraps it and attaches to it through two module hooks given by a
:class:`FamilyAdapter` (one adds a vector to the candidate representation, the other captures the
input of the relevance head, from which the position head scores).
"""
from __future__ import annotations

import copy
import fnmatch
import json
import math
import os
import random
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Sampler

try:
    from src.eval_ndcg import compute_feed_ndcg, count_float32_ties, evaluate_predictions
    from src.tC_hstu_ranker.dataset import AvitoMemmapDataset, collate_feeds, load_val_meta
    from src.tC_hstu_ranker.oldrecipe_optim import (
        Schedule,
        build_optimizers,
        position_weight,
        set_learning_rate,
    )
except ImportError:  # pragma: no cover - flat-layout fallback
    from eval_ndcg import compute_feed_ndcg, count_float32_ties, evaluate_predictions  # type: ignore
    from dataset import AvitoMemmapDataset, collate_feeds, load_val_meta  # type: ignore
    from oldrecipe_optim import Schedule, build_optimizers, position_weight, set_learning_rate  # type: ignore

PADDING_LOGIT = -1e4
SIZE_STEP = 16
N_ROWS = {"val": 1_389_971, "test": 2_904_806}   # rows of the full v2 splits (flat order)


# =============================================================================== losses (old package)
def distillation_target(clicks: Tensor, teacher_scores: Tensor, mask: Tensor, teacher_weight: float) -> Tensor:
    """Target ``(1 - w) * clicks / n_clicks + w * softmax(teacher)`` per feed; all-zero for feeds without a click."""
    teacher = torch.softmax(teacher_scores.float().masked_fill(~mask, PADDING_LOGIT), 1) * mask
    n_clicks = clicks.sum(1, keepdim=True)
    return (1 - teacher_weight) * clicks / n_clicks.clamp_min(1) + teacher_weight * teacher * (n_clicks > 0)


def listwise_loss(scores: Tensor, target: Tensor, mask: Tensor, max_feeds: int) -> Tensor:
    """Softmax CE of each feed toward ``target / target.sum()``, summed over feeds and divided by ``max_feeds``."""
    log_p = torch.log_softmax(scores.float().masked_fill(~mask, PADDING_LOGIT), dim=1)
    mass = target.sum(1)
    has_target = (mass > 0).float()
    per_feed = -(target * log_p).sum(1) / mass.clamp_min(1)
    return (per_feed * has_target).sum() / max_feeds


def production_order_target(positions: Tensor, mask: Tensor, temperature: float) -> Tensor:
    """``softmax(-position / temperature)`` over the real candidates of each feed."""
    return torch.softmax((-positions.float() / temperature).masked_fill(~mask, PADDING_LOGIT), 1) * mask


def production_order_loss(position_scores: Tensor, positions: Tensor, mask: Tensor, feed_weight: Tensor,
                          temperature: float, weight: float) -> Tensor:
    """``weight`` x feed-weighted mean of the listwise CE toward the production order (``feed_weight = 1 - p``)."""
    target = production_order_target(positions, mask, temperature)
    log_p = torch.log_softmax(position_scores.float().masked_fill(~mask, PADDING_LOGIT), 1)
    per_feed = -(target * log_p).sum(1)
    return weight * (per_feed * feed_weight).sum() / feed_weight.sum().clamp_min(1e-6)


# =============================================================================== batches (old package)
def plan_batches(feed_sizes: np.ndarray, feed_ids: np.ndarray, max_candidates: int, max_feeds: int,
                 shuffle: bool = False, rng: Optional[np.random.Generator] = None,
                 size_step: int = SIZE_STEP) -> List[np.ndarray]:
    """Cut ``feed_ids`` into batches of feeds of similar size (padded size rounded up to ``size_step``)."""
    if shuffle and rng is None:
        raise ValueError("shuffle needs a random generator (rng)")
    feed_ids = np.asarray(feed_ids, dtype=np.int64)
    if len(feed_ids) == 0:
        return []
    padded = (feed_sizes[feed_ids] + size_step - 1) // size_step * size_step
    batches: List[np.ndarray] = []
    for size in np.unique(padded):
        bucket = feed_ids[padded == size]
        if shuffle:
            bucket = rng.permutation(bucket)
        per_batch = int(max(1, min(max_feeds, max_candidates // max(1, int(size)))))
        batches += [bucket[i:i + per_batch] for i in range(0, len(bucket), per_batch)]
    if shuffle:
        order = rng.permutation(len(batches))
        batches = [batches[k] for k in order]
    return batches


def read_exploration_probability(path: Optional[Path], feed_sizes: np.ndarray, min_feed_size: int = 50,
                                 feed_ids: Optional[np.ndarray] = None) -> np.ndarray:
    """Per-train-feed probability of random display order, float32; 0 where unknown (NaN) or under ``min_feed_size``.

    Accepts the old package's ``train_prandom.npz`` (keys ``fidx``, ``p_random``) or a plain per-feed
    ``.npy`` in v2 train feed order (e.g. ``/data/old/feat/train_prandom.npy``). ``feed_sizes`` covers
    the feeds actually used (``feed_ids`` selects them from the stored array; default: the first ones).
    """
    n = len(feed_sizes)
    if path is None:
        return np.zeros(n, dtype=np.float32)
    path = Path(path)
    if path.suffix == ".npz":
        stored = np.load(path)
        if not np.array_equal(stored["fidx"], np.arange(len(stored["fidx"]))):
            raise ValueError(f"{path}: fidx is not 0..N-1 (not in train feed order)")
        values = stored["p_random"]
    else:
        values = np.load(path, mmap_mode="r")
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    values = values[np.asarray(feed_ids, dtype=np.int64)] if feed_ids is not None else values[:n]
    if len(values) != n:
        raise ValueError(f"{path}: {len(values)} probabilities for {n} train feeds")
    prob = np.nan_to_num(values.copy(), nan=0.0).clip(0.0, 1.0).astype(np.float32)
    prob[np.asarray(feed_sizes) < min_feed_size] = 0.0
    return prob


def exploration_pool(feeds: np.ndarray, probability: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Training feeds that were probably shown in random order."""
    return feeds[probability[feeds] > threshold]


class RunBatchSampler(Sampler[List[int]]):
    """All optimiser steps of a run (every epoch), with exploration batches replacing regular ones in the cooldown.

    * epoch plans: ``plan_batches(shuffle=True)`` drawn one after the other from ``default_rng(seed)``;
    * which cooldown steps are replaced: ``default_rng(seed + 1).random(total) < probability`` on steps
      ``>= cooldown_start`` (drawn up front, so the main process knows ``explore_flags[step]``);
    * the exploration pool is cut like the regular feeds and reshuffled (``default_rng(seed + 2)``)
      whenever it is used up.
    """

    def __init__(self, feed_sizes: np.ndarray, feeds: np.ndarray, pool: np.ndarray, epochs: float,
                 max_candidates: int, max_feeds: int, seed: int, exploration_probability: float,
                 size_step: int = SIZE_STEP, max_steps: Optional[int] = None) -> None:
        self.feed_sizes = np.asarray(feed_sizes, dtype=np.int64)
        self.feeds = np.asarray(feeds, dtype=np.int64)
        self.pool = np.asarray(pool, dtype=np.int64)
        self.epochs = float(epochs)
        self.max_candidates, self.max_feeds, self.size_step = int(max_candidates), int(max_feeds), int(size_step)
        self.seed = int(seed)
        self.exploration_probability = float(exploration_probability)
        self.steps_per_epoch = len(plan_batches(self.feed_sizes, self.feeds, self.max_candidates,
                                                self.max_feeds, size_step=self.size_step))
        total = int(self.steps_per_epoch * self.epochs)
        if max_steps is not None and max_steps > 0:
            total = min(total, int(max_steps))
        self.total = max(1, total)
        self.explore_flags = np.zeros(self.total, dtype=bool)
        self.used = 0

    def configure(self, cooldown_start: int) -> None:
        draws = np.random.default_rng(self.seed + 1).random(self.total)
        steps = np.arange(self.total)
        self.explore_flags = (steps >= cooldown_start) & (draws < self.exploration_probability) & (len(self.pool) > 0)

    def __len__(self) -> int:
        return self.total

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(self.seed)
        pool_rng = np.random.default_rng(self.seed + 2)
        pool_plan: List[np.ndarray] = []
        pos = 0
        step = 0
        for _ in range(int(math.ceil(self.epochs))):
            plan = plan_batches(self.feed_sizes, self.feeds, self.max_candidates, self.max_feeds,
                                shuffle=True, rng=rng, size_step=self.size_step)
            for batch in plan:
                if step >= self.total:
                    return
                if self.explore_flags[step]:
                    if pos >= len(pool_plan):
                        pool_plan = plan_batches(self.feed_sizes, self.pool, self.max_candidates, self.max_feeds,
                                                 shuffle=True, rng=pool_rng, size_step=self.size_step)
                        pos = 0
                    batch = pool_plan[pos]
                    pos += 1
                    self.used += 1
                yield batch.tolist()
                step += 1


# =============================================================================== extra input columns
SCALINGS = ("log_count", "clip_5", "clip_10", "presence", "signed_log", "none")


@dataclass(frozen=True)
class ExtraColumn:
    """One per-candidate input ``<root>/<split>/<name>.npy`` (float32, flat row order) and its fixed scaling.

    ``scaling`` (as in the old ``model_full.toml``): ``log_count`` = log1p(max(x, 0)); ``clip_5`` /
    ``clip_10`` = clip to that range; ``presence`` = 1 where the value is not NaN; plus ``signed_log`` =
    sign(x) * log1p(|x|) and ``none``. NaN -> 0 after scaling. ``rank_and_z`` adds the within-feed
    percentile rank and z-score (computed in the model); ``keep_raw = False`` keeps only those two.
    """

    name: str
    root: str
    scaling: str = "clip_10"
    rank_and_z: bool = False
    keep_raw: bool = True

    def __post_init__(self) -> None:
        if self.scaling not in SCALINGS:
            raise ValueError(f"extra {self.name!r}: unknown scaling {self.scaling!r}, expected one of {SCALINGS}")
        if not self.keep_raw and not self.rank_and_z:
            raise ValueError(f"extra {self.name!r} would not enter the model at all")

    def path(self, split: str) -> Path:
        return Path(self.root) / split / f"{self.name}.npy"

    def scale(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        if self.scaling == "presence":
            return (~np.isnan(values)).astype(np.float32)
        if self.scaling == "clip_5":
            values = np.clip(values, -5, 5)
        elif self.scaling == "clip_10":
            values = np.clip(values, -10, 10)
        elif self.scaling == "log_count":
            values = np.log1p(np.maximum(values, 0))
        elif self.scaling == "signed_log":
            values = np.sign(values) * np.log1p(np.abs(values))
        else:
            values = np.clip(np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
        return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    def to_row(self) -> Dict[str, Any]:
        return dict(name=self.name, root=self.root, scaling=self.scaling, rank_and_z=self.rank_and_z,
                    keep_raw=self.keep_raw)


def resolve_extras(entries: Sequence[Dict[str, Any]], dirs: Dict[str, str],
                   splits: Sequence[str] = ("train", "val", "test")) -> List[ExtraColumn]:
    """Turn recipe ``[[extras]]`` entries into columns; ``glob`` entries expand over ``<root>/train/*.npy``.

    ``dir`` is a key of ``[extra_dirs]`` (overridable on the command line) or a path. Every column must
    exist for every split in ``splits``.
    """
    columns: List[ExtraColumn] = []
    for entry in entries:
        entry = dict(entry)
        root = str(dirs.get(entry.get("dir", ""), entry.get("dir", "")))
        if not root:
            raise ValueError(f"extra entry {entry}: no dir")
        opts = dict(scaling=entry.get("scaling", "clip_10"), rank_and_z=bool(entry.get("rank_and_z", False)),
                    keep_raw=bool(entry.get("keep_raw", True)))
        if "glob" in entry:
            train_dir = Path(root) / "train"
            names = sorted(p.stem for p in train_dir.glob("*.npy") if fnmatch.fnmatch(p.stem, entry["glob"]))
            exclude = entry.get("exclude", [])
            names = [n for n in names if not any(fnmatch.fnmatch(n, x) for x in exclude)]
            if not names and not entry.get("optional", False):
                raise FileNotFoundError(f"no file matches {entry['glob']!r} in {train_dir}")
            columns += [ExtraColumn(n, root, **opts) for n in names]
        else:
            columns.append(ExtraColumn(entry["name"], root, **opts))
    keys = [(c.name, c.scaling) for c in columns]
    if len(set(keys)) != len(keys):
        raise ValueError("an extra column is listed twice")
    for c in columns:
        for split in splits:
            if not c.path(split).exists():
                raise FileNotFoundError(f"extra column {c.name!r}: missing {c.path(split)}")
    return columns


# =============================================================================== dataset
class OldRecipeDataset(Dataset):
    """T-C memmap dataset plus extras ``[M, K]``, teacher scores ``[M]`` and ``p_random`` for each feed.

    Indices are feed ids of the split (the base dataset is opened over all feeds).
    """

    def __init__(self, memmap_dir: Path, split: str, extras: Sequence[ExtraColumn] = (),
                 teacher_path: Optional[Path] = None, p_random: Optional[np.ndarray] = None,
                 max_hist_len: int = 256) -> None:
        self.base = AvitoMemmapDataset(memmap_dir=memmap_dir, split=split, max_hist_len=max_hist_len)
        self.split = split
        self.memmap_dir = Path(memmap_dir)
        self.extras = list(extras)
        self.teacher_path = Path(teacher_path) if teacher_path else None
        self.p_random = p_random
        indptr = np.load(self.memmap_dir / split / "feed_indptr.npy", mmap_mode="r")
        self.feed_indptr = np.asarray(indptr, dtype=np.int64)
        self.n_rows = int(self.feed_indptr[-1])
        self.feed_sizes = np.diff(self.feed_indptr)
        for c in self.extras:
            arr = np.load(c.path(split), mmap_mode="r")
            if arr.shape[0] != self.n_rows:
                raise ValueError(f"extra {c.path(split)}: {arr.shape[0]:,} rows, split {split} has {self.n_rows:,}")
        if self.teacher_path is not None:
            arr = np.load(self.teacher_path, mmap_mode="r")
            if arr.shape != (self.n_rows,):
                raise ValueError(f"teacher {self.teacher_path}: shape {arr.shape}, expected ({self.n_rows:,},)")
        self._extra_mm: Optional[List[np.ndarray]] = None
        self._teacher_mm: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self.base)

    def _open(self) -> None:
        if self._extra_mm is None:
            self._extra_mm = [np.load(c.path(self.split), mmap_mode="r") for c in self.extras]
            if self.teacher_path is not None:
                self._teacher_mm = np.load(self.teacher_path, mmap_mode="r")

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        self._open()
        sample = self.base[idx]
        f = int(sample["feed_idx"])
        cs, ce = int(self.feed_indptr[f]), int(self.feed_indptr[f + 1])
        sample["cand_row_start"] = cs
        if self.extras:
            sample["extra"] = np.stack([c.scale(mm[cs:ce]) for c, mm in zip(self.extras, self._extra_mm)], 1)
        if self._teacher_mm is not None:
            sample["teacher"] = np.array(self._teacher_mm[cs:ce], dtype=np.float32, copy=True)
        if self.p_random is not None:
            sample["p_random"] = float(self.p_random[f])
        return sample


def collate_oldrecipe(samples: List[Dict[str, Any]]) -> Dict[str, Tensor]:
    out = collate_feeds(samples)
    bsz, m_max = out["cand_valid"].shape
    out["cand_row_start"] = torch.tensor([int(s["cand_row_start"]) for s in samples], dtype=torch.int64)
    if "extra" in samples[0]:
        k = samples[0]["extra"].shape[1]
        extra = torch.zeros((bsz, m_max, k), dtype=torch.float32)
        for b, s in enumerate(samples):
            m = s["extra"].shape[0]
            extra[b, :m] = torch.from_numpy(s["extra"])
        out["extra"] = extra
    if "teacher" in samples[0]:
        teacher = torch.zeros((bsz, m_max), dtype=torch.float32)
        for b, s in enumerate(samples):
            teacher[b, :len(s["teacher"])] = torch.from_numpy(s["teacher"])
        out["teacher"] = teacher
    if "p_random" in samples[0]:
        out["p_random"] = torch.tensor([float(s["p_random"]) for s in samples], dtype=torch.float32)
    return out


# =============================================================================== model wrapper
@dataclass
class FamilyAdapter:
    """How the wrapper attaches to a v2 backbone.

    ``forward_rel(base, batch)``: float32 relevance scores ``[B, M]`` with the position tower off;
    ``inject_module(base)``: a submodule whose output ``[B, M, inject_dim]`` is the candidate
    representation (the wrapper adds extras + domain to it); ``head_module(base)``: the relevance
    head, whose first input ``[B, M, head_dim]`` is the final candidate token (the position head
    reads it).
    """

    name: str
    build_base: Callable[[Dict[str, Any]], nn.Module]
    forward_rel: Callable[[nn.Module, Dict[str, Tensor]], Tensor]
    inject_module: Callable[[nn.Module], nn.Module]
    inject_dim: Callable[[nn.Module], int]
    head_module: Callable[[nn.Module], nn.Module]
    head_dim: Callable[[nn.Module], int]


def _zscore(x: Tensor, weight: Tensor, count: Tensor) -> Tensor:
    mean = (x * weight).sum(1, keepdim=True) / count
    variance = (((x - mean) * weight) ** 2).sum(1, keepdim=True) / count
    return (x - mean) / (variance.sqrt() + 1e-4)


def _percentile_rank(x: Tensor, mask: Tensor, count: Tensor) -> Tensor:
    mine = x[:, :, None]
    other = x[:, None, :]
    real = mask[:, None, :]
    below = ((other < mine) & real).sum(-1).float()
    equal = ((other == mine) & real).sum(-1).float() - 1.0
    return (below + 0.5 * equal) / (count - 1).clamp_min(1)


class OldRecipeRanker(nn.Module):
    """v2 backbone + extras MLP / wide term + domain embedding + production-position head."""

    def __init__(self, base: nn.Module, adapter: FamilyAdapter, extras: Sequence[ExtraColumn] = (),
                 wrapper_cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        cfg = dict(wrapper_cfg or {})
        self.base = base
        self.adapter = adapter
        self.extra_names = [c.name for c in extras]
        self.raw_idx = [i for i, c in enumerate(extras) if c.keep_raw]
        self.rank_idx = [i for i, c in enumerate(extras) if c.rank_and_z]
        self.n_dense = len(self.raw_idx) + 2 * len(self.rank_idx)
        d_inj = int(adapter.inject_dim(base))
        d_head = int(adapter.head_dim(base))
        self.register_buffer("dense_mean", torch.zeros(max(1, self.n_dense)))
        self.register_buffer("dense_std", torch.ones(max(1, self.n_dense)))
        if self.n_dense:
            hidden = int(cfg.get("extra_hidden", 2 * d_inj))
            self.extra_mlp: Optional[nn.Module] = nn.Sequential(
                nn.Linear(self.n_dense, hidden), nn.GELU(), nn.Linear(hidden, d_inj))
            self.wide: Optional[nn.Module] = nn.Linear(self.n_dense, 1)
            nn.init.zeros_(self.wide.weight)
            nn.init.zeros_(self.wide.bias)
        else:
            self.extra_mlp = None
            self.wide = None
        self.domain: Optional[nn.Embedding] = None
        if bool(cfg.get("domain_embedding", True)):
            self.domain = nn.Embedding(2, d_inj)  # 0 = production order, 1 = random order (val/test)
            nn.init.normal_(self.domain.weight, std=0.02)
        pos_hidden = int(min(d_head, int(cfg.get("position_head_hidden", 768))))
        self.position_head = nn.Sequential(nn.LayerNorm(d_head), nn.Linear(d_head, pos_hidden), nn.GELU(),
                                           nn.Linear(pos_hidden, 1))
        self._inject: Optional[Tensor] = None
        self._head_in: Optional[Tensor] = None
        adapter.inject_module(base).register_forward_hook(self._inject_hook)
        adapter.head_module(base).register_forward_pre_hook(self._capture_hook)

    # -- hooks -------------------------------------------------------------------------------
    def _inject_hook(self, module: nn.Module, args: Tuple[Any, ...], output: Tensor) -> Optional[Tensor]:
        if self._inject is None:
            return None
        return output + self._inject.to(output.dtype)

    def _capture_hook(self, module: nn.Module, args: Tuple[Any, ...]) -> None:
        self._head_in = args[0]
        return None

    # -- extras ------------------------------------------------------------------------------
    def extra_block(self, extra: Tensor, valid: Tensor) -> Tensor:
        """Raw dense block ``[B, M, n_dense]`` (float32, not standardised) from scaled extras ``[B, M, K]``."""
        with torch.autocast(device_type=extra.device.type, enabled=False):
            extra = extra.float()
            weight = valid.float()
            count = weight.sum(1, keepdim=True).clamp_min(1)
            cols = [extra[..., self.raw_idx]] if self.raw_idx else []
            rel = []
            for j in self.rank_idx:
                rel += [_percentile_rank(extra[..., j], valid, count), _zscore(extra[..., j], weight, count)]
            if rel:
                cols.append(torch.stack(rel, -1))
            block = torch.cat(cols, -1)
            return torch.nan_to_num(block, nan=0.0, posinf=0.0, neginf=0.0)

    def standardised(self, block: Tensor, valid: Tensor) -> Tensor:
        dense = ((block - self.dense_mean[: self.n_dense]) / self.dense_std[: self.n_dense]).clamp(-6, 6)
        return dense * valid[..., None].float()

    def set_dense_scaling(self, mean: Tensor, std: Tensor) -> None:
        self.dense_mean[: self.n_dense].copy_(mean)
        self.dense_std[: self.n_dense].copy_(std.clamp_min(1e-3))

    # -- forward -----------------------------------------------------------------------------
    def forward(self, batch: Dict[str, Tensor], with_position_scores: bool = False):
        valid = batch["cand_valid"].bool()
        bsz = valid.shape[0]
        dense = None
        inject = None
        if self.n_dense:
            with torch.autocast(device_type=valid.device.type, enabled=False):
                dense = self.standardised(self.extra_block(batch["extra"], valid), valid)
            inject = self.extra_mlp(dense)
        if self.domain is not None:
            mix = batch.get("domain_mix")
            if mix is None:
                dvec = self.domain.weight[1].unsqueeze(0).expand(bsz, -1)
            else:
                dvec = mix.float() @ self.domain.weight
            dvec = dvec[:, None, :]
            inject = dvec if inject is None else inject + dvec.to(inject.dtype)
        if inject is not None:
            inject = inject * valid[..., None].to(inject.dtype)
        self._inject, self._head_in = inject, None
        try:
            rel = self.adapter.forward_rel(self.base, batch)
        finally:
            self._inject = None
        head_in, self._head_in = self._head_in, None
        with torch.autocast(device_type=valid.device.type, enabled=False):
            score = rel.float()
            if dense is not None:
                score = score + self.wide(dense).squeeze(-1)
            score = score * valid.float()
            if not with_position_scores:
                return score
            if head_in is None:
                raise RuntimeError("the relevance head was not called; check the FamilyAdapter.head_module")
            pos = self.position_head(head_in.float()).squeeze(-1)
            return score, pos


@torch.no_grad()
def dense_statistics(model: OldRecipeRanker, dataset: OldRecipeDataset, feeds: np.ndarray, max_candidates: int,
                     max_feeds: int, n_batches: int = 40, num_workers: int = 0, seed: int = 0) -> Tuple[Tensor, Tensor]:
    """Mean / std of every dense column over the real candidates of ``n_batches`` shuffled train batches."""
    plan = plan_batches(dataset.feed_sizes, feeds, max_candidates, max_feeds, shuffle=True,
                        rng=np.random.default_rng(seed))[:n_batches]
    loader = DataLoader(dataset, batch_sampler=[b.tolist() for b in plan], collate_fn=collate_oldrecipe,
                        num_workers=num_workers)
    total = total_sq = None
    n_rows = 0
    for batch in loader:
        valid = batch["cand_valid"].bool()
        rows = model.extra_block(batch["extra"], valid)[valid].double()
        total = rows.sum(0) if total is None else total + rows.sum(0)
        total_sq = (rows ** 2).sum(0) if total_sq is None else total_sq + (rows ** 2).sum(0)
        n_rows += rows.shape[0]
    mean = total / max(1, n_rows)
    std = (total_sq / max(1, n_rows) - mean ** 2).clamp_min(0).sqrt()
    return mean.float(), std.float()


# =============================================================================== recipe
DEFAULT_RECIPE: Dict[str, Any] = {
    "family": "",
    "name": "",
    "model": {},
    "wrapper": {"domain_embedding": True, "position_head_hidden": 768},
    "targets": {"teacher": "", "teacher_weight": 0.0, "position_weight": 0.5, "position_weight_end": 0.1,
                "position_temperature": 10.0},
    "schedule": {"epochs": 10, "learning_rate": 2e-3, "weight_decay": 0.02, "warmup_steps": 500,
                 "cooldown_fraction": 0.2, "final_lr_fraction": 0.03, "exploration_probability": 0.02,
                 "exploration_threshold": 0.5, "exploration_min_feed_size": 50, "grad_clip": 1.0,
                 "ema_decay": 0.0, "keep": "last"},
    "batches": {"max_candidates": 16384, "max_feeds": 256, "size_step": 16, "eval_max_candidates": 32768,
                "eval_max_feeds": 512, "num_workers": 8, "dense_stat_batches": 40},
    "data": {"memmap_dir": "data/memmap", "exploration": "", "max_hist_len": 256},
    "eval": {"eval_every": 5000, "eval_feeds": 0, "log_every": 200},
    "extra_dirs": {},
    "extras": [],
}


def _deep_merge(base: Dict[str, Any], upd: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_recipe(path: Path, extras_files: Sequence[Path] = ()) -> Dict[str, Any]:
    """Read a recipe TOML (merged over :data:`DEFAULT_RECIPE`); ``extras_files`` append ``[[extras]]`` / ``[extra_dirs]``."""
    with Path(path).open("rb") as fh:
        recipe = _deep_merge(DEFAULT_RECIPE, tomllib.load(fh))
    if not recipe["name"]:
        recipe["name"] = Path(path).stem
    for ef in extras_files:
        with Path(ef).open("rb") as fh:
            table = tomllib.load(fh)
        recipe["extra_dirs"] = {**table.get("extra_dirs", {}), **recipe["extra_dirs"]}
        recipe["extras"] = list(recipe["extras"]) + list(table.get("extras", []))
    tw = float(recipe["targets"]["teacher_weight"])
    if not 0.0 <= tw < 1.0:
        raise ValueError("teacher_weight must lie in [0, 1)")
    return recipe


# =============================================================================== run
def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _to_device(batch: Dict[str, Tensor], device: torch.device) -> Dict[str, Tensor]:
    nb = device.type == "cuda"
    return {k: v.to(device, non_blocking=nb) for k, v in batch.items()}


class RunLog:
    def __init__(self, file: Optional[Path]) -> None:
        self.file = file
        if file is not None:
            file.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, line: str) -> None:
        print(line, flush=True)
        if self.file is not None:
            with self.file.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")


@torch.inference_mode()
def predict_feeds(model: OldRecipeRanker, dataset: OldRecipeDataset, feed_ids: np.ndarray, device: torch.device,
                  max_candidates: int, max_feeds: int, num_workers: int = 4, size_step: int = SIZE_STEP,
                  amp: bool = True) -> np.ndarray:
    """Float32 scores of the candidates of ``feed_ids``, concatenated in that order (= flat order for 0..N-1)."""
    feed_ids = np.asarray(feed_ids, dtype=np.int64)
    sizes = dataset.feed_sizes[feed_ids]
    start = np.full(len(dataset.feed_sizes), -1, dtype=np.int64)
    start[feed_ids] = np.concatenate([[0], np.cumsum(sizes)[:-1]]) if len(sizes) else []
    out = np.full(int(sizes.sum()), np.nan, dtype=np.float32)
    plan = plan_batches(dataset.feed_sizes, feed_ids, max_candidates, max_feeds, size_step=size_step)
    loader = DataLoader(dataset, batch_sampler=[b.tolist() for b in plan], collate_fn=collate_oldrecipe,
                        num_workers=num_workers, pin_memory=device.type == "cuda")
    was_training = model.training
    model.eval()
    use_amp = bool(amp and device.type == "cuda" and torch.cuda.is_bf16_supported())
    for batch in loader:
        feed_idx = batch["feed_idx"].numpy()
        lens = batch["cand_len"].numpy()
        batch.pop("p_random", None)
        batch.pop("teacher", None)
        b = _to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            scores = model(b).float().cpu().numpy()
        for i, f in enumerate(feed_idx):
            s = int(start[int(f)])
            out[s:s + int(lens[i])] = scores[i, :int(lens[i])]
    model.train(was_training)
    if not np.all(np.isfinite(out)):
        raise RuntimeError("non-finite or missing predictions")
    return out


def early_val_ndcg(model: OldRecipeRanker, val_ds: OldRecipeDataset, memmap_dir: Path, early_ids: np.ndarray,
                   device: torch.device, max_candidates: int, max_feeds: int, num_workers: int) -> float:
    meta = load_val_meta(memmap_dir, feed_indices=early_ids)
    scores = predict_feeds(model, val_ds, early_ids, device, max_candidates, max_feeds, num_workers)
    return float(np.nanmean(compute_feed_ndcg(scores, meta.target, meta.item_id, meta.feed_indptr)))


class TailEMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items() if v.is_floating_point()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1 - self.decay)

    def state_dict_for(self, model: nn.Module) -> Dict[str, Tensor]:
        sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for k, v in self.shadow.items():
            sd[k] = v.to(sd[k].dtype)
        return sd


@dataclass
class RunArgs:
    memmap_dir: Path
    out_dir: Path
    seed: int = 951
    tag: str = ""
    teacher: Optional[str] = None           # None = recipe value; "" or "none" = no teacher
    teacher_weight: Optional[float] = None
    exploration: Optional[str] = None
    extra_dirs: Optional[Dict[str, str]] = None
    epochs: Optional[float] = None
    lr: Optional[float] = None
    max_train_feeds: int = 0
    max_val_feeds: int = 0
    max_test_feeds: int = 0
    max_steps: int = 0
    dry_run_steps: int = 0
    skip_test: bool = False
    num_workers: Optional[int] = None
    device: str = ""
    max_candidates: Optional[int] = None
    max_feeds: Optional[int] = None


def _resolve(recipe: Dict[str, Any], a: RunArgs) -> Dict[str, Any]:
    r = copy.deepcopy(recipe)
    if a.teacher is not None:
        r["targets"]["teacher"] = "" if a.teacher.lower() in ("", "none") else a.teacher
    if a.teacher_weight is not None:
        r["targets"]["teacher_weight"] = float(a.teacher_weight)
    if not r["targets"]["teacher"]:
        r["targets"]["teacher_weight"] = 0.0
    if r["targets"]["teacher_weight"] > 0 and not r["targets"]["teacher"]:
        raise ValueError("teacher_weight > 0 needs a teacher file")
    if a.exploration is not None:
        r["data"]["exploration"] = a.exploration
    if a.extra_dirs:
        r["extra_dirs"] = {**r["extra_dirs"], **a.extra_dirs}
    if a.epochs is not None:
        r["schedule"]["epochs"] = float(a.epochs)
    if a.lr is not None:
        r["schedule"]["learning_rate"] = float(a.lr)
    if a.num_workers is not None:
        r["batches"]["num_workers"] = int(a.num_workers)
    if a.max_candidates is not None:
        r["batches"]["max_candidates"] = int(a.max_candidates)
    if a.max_feeds is not None:
        r["batches"]["max_feeds"] = int(a.max_feeds)
    r["data"]["memmap_dir"] = str(a.memmap_dir)
    return r


def build_model(adapter: FamilyAdapter, recipe: Dict[str, Any], extras: Sequence[ExtraColumn]) -> OldRecipeRanker:
    return OldRecipeRanker(adapter.build_base(dict(recipe["model"])), adapter, extras, recipe["wrapper"])


def _break_ties(scores: np.ndarray, memmap_dir: Path, split: str, n_feeds: int) -> Tuple[np.ndarray, int]:
    try:
        from src.tC_hstu_ranker.train import break_exact_float32_ties
    except ImportError:  # pragma: no cover
        from train import break_exact_float32_ties  # type: ignore
    indptr = np.asarray(np.load(memmap_dir / split / "feed_indptr.npy", mmap_mode="r")[: n_feeds + 1], dtype=np.int64)
    items = np.asarray(np.load(memmap_dir / split / "cand_item_id.npy", mmap_mode="r")[: indptr[-1]], dtype=np.int64)
    return break_exact_float32_ties(scores, items, indptr)


def run_training(adapter: FamilyAdapter, recipe_in: Dict[str, Any], a: RunArgs) -> Dict[str, Any]:
    """Train one seed on one device; write checkpoint, log, val/test predictions; return a summary dict."""
    os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    recipe = _resolve(recipe_in, a)
    sch, bat, tgt, ev = recipe["schedule"], recipe["batches"], recipe["targets"], recipe["eval"]
    memmap_dir = Path(a.memmap_dir)
    name = f"{recipe['name']}{('_' + a.tag) if a.tag else ''}_s{a.seed}"
    out_dir = Path(a.out_dir)
    files = {
        "checkpoint": out_dir / "checkpoints" / f"{name}.pt",
        "log": out_dir / "logs" / f"{name}.log",
        "val": out_dir / "predictions" / f"{name}_val.npy",
        "test": out_dir / "predictions" / f"{name}_test.npy",
        "report": out_dir / "reports" / f"{name}_val_report.json",
    }
    log = RunLog(None if a.dry_run_steps else files["log"])
    device = torch.device(a.device) if a.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    _seed_all(a.seed)
    log(f"==== {time.ctime()} run {name} family={adapter.name} device={device}")
    log("recipe: " + json.dumps(recipe, ensure_ascii=False, default=str))

    splits = ("train", "val") if a.skip_test else ("train", "val", "test")
    extras = resolve_extras(recipe["extras"], recipe["extra_dirs"], splits)
    log(f"extra inputs ({len(extras)}): {[f'{c.name}:{c.scaling}' + (':rz' if c.rank_and_z else '') for c in extras]}")

    # ---- train feeds, exploration probability, teacher
    full_sizes = np.diff(np.asarray(np.load(memmap_dir / "train" / "feed_indptr.npy", mmap_mode="r"), dtype=np.int64))
    n_train = len(full_sizes) if a.max_train_feeds <= 0 else min(a.max_train_feeds, len(full_sizes))
    feeds = np.arange(n_train, dtype=np.int64)
    expl_path = recipe["data"]["exploration"] or None
    if expl_path is None:
        log("WARNING: no exploration-probability file: p = 0 for every feed, no exploration batches")
    p_all = np.zeros(len(full_sizes), dtype=np.float32)
    p_all[:n_train] = read_exploration_probability(expl_path, full_sizes[:n_train],
                                                   int(sch["exploration_min_feed_size"]))
    pool = exploration_pool(feeds, p_all, float(sch["exploration_threshold"]))
    teacher_path = Path(tgt["teacher"]) if tgt["teacher"] else None
    train_ds = OldRecipeDataset(memmap_dir, "train", extras, teacher_path, p_all, recipe["data"]["max_hist_len"])
    log(f"train feeds {n_train:,}, rows {int(full_sizes[:n_train].sum()):,}; p_random mean {p_all[:n_train].mean():.4f}, "
        f"exploration pool {len(pool):,} feeds; teacher {teacher_path} weight {tgt['teacher_weight']}")

    sampler = RunBatchSampler(full_sizes, feeds, pool, float(sch["epochs"]), int(bat["max_candidates"]),
                              int(bat["max_feeds"]), a.seed, float(sch["exploration_probability"]),
                              int(bat["size_step"]), max_steps=a.max_steps or None)
    total = sampler.total
    schedule = Schedule.from_fraction(total, float(sch["learning_rate"]), int(sch["warmup_steps"]),
                                      float(sch["cooldown_fraction"]), float(sch["final_lr_fraction"]))
    sampler.configure(schedule.cooldown_start)
    log(f"steps/epoch {sampler.steps_per_epoch:,}, total steps {total:,}, warmup {schedule.warmup_steps}, "
        f"cooldown from {schedule.cooldown_start:,}, planned exploration batches {int(sampler.explore_flags.sum())}")

    # ---- model, dense scaling, optimisers
    model = build_model(adapter, recipe, extras)
    if model.n_dense:
        mean, std = dense_statistics(model, train_ds, feeds, int(bat["max_candidates"]), int(bat["max_feeds"]),
                                     int(bat["dense_stat_batches"]), num_workers=min(4, int(bat["num_workers"])))
        model.set_dense_scaling(mean, std)
    model.to(device)
    optimizers = build_optimizers(model, float(sch["learning_rate"]), float(sch["weight_decay"]))
    n_params = sum(p.numel() for p in model.parameters())
    muon_params = optimizers[1].param_groups[0]["params"] if len(optimizers) > 1 else []
    log(f"params {n_params / 1e6:.2f}M; muon {len(muon_params)} matrices "
        f"{sum(p.numel() for p in muon_params) / 1e6:.2f}M ({type(optimizers[-1]).__name__})")
    ema = TailEMA(model, float(sch["ema_decay"])) if float(sch["ema_decay"]) > 0 else None

    val_ds = OldRecipeDataset(memmap_dir, "val", extras, None, None, recipe["data"]["max_hist_len"])
    vm = np.load(memmap_dir / "val_meta.npz")
    n_val = len(val_ds) if a.max_val_feeds <= 0 else min(a.max_val_feeds, len(val_ds))
    early_ids = np.flatnonzero(np.asarray(vm["early_mask"], dtype=bool)[:n_val]).astype(np.int64)
    if int(ev["eval_feeds"]) > 0:
        early_ids = early_ids[: int(ev["eval_feeds"])]
    nw = int(bat["num_workers"])
    eval_kw = dict(max_candidates=int(bat["eval_max_candidates"]), max_feeds=int(bat["eval_max_feeds"]), num_workers=nw)

    loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_oldrecipe, num_workers=nw,
                        pin_memory=device.type == "cuda", prefetch_factor=4 if nw > 0 else None,
                        persistent_workers=False)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    max_feeds = int(bat["max_feeds"])
    tw = float(tgt["teacher_weight"])
    acc = torch.zeros(3, device=device)
    n_acc = 0
    feeds_seen = 0
    curve: List[Dict[str, float]] = []
    started = t_mark = time.time()
    step_mark = 0
    model.train()
    for step, batch in enumerate(loader):
        lr = schedule.learning_rate(step)
        set_learning_rate(optimizers, lr)
        w_pos = position_weight(schedule, step, float(tgt["position_weight"]), float(tgt["position_weight_end"]))
        b = _to_device(batch, device)
        mask = b["cand_valid"].bool()
        p = b["p_random"]
        if model.domain is not None:
            b["domain_mix"] = torch.stack([1 - p, p], 1)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            scores, pos_scores = model(b, with_position_scores=True)
        target = b["cand_target"].float().clamp_min(0) * mask
        if tw > 0:
            target = distillation_target(target, b["teacher"], mask, tw)
        main = listwise_loss(scores, target, mask, max_feeds)
        pos_loss = production_order_loss(pos_scores, b["cand_pos"], mask, 1 - p, float(tgt["position_temperature"]),
                                         w_pos) if w_pos > 0 else main.new_zeros(())
        loss = main + pos_loss
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(sch["grad_clip"]))
        for opt in optimizers:
            opt.step()
        if ema is not None and schedule.in_cooldown(step):
            ema.update(model)
        feeds_seen += int(mask.shape[0])
        acc += torch.stack([loss.detach(), main.detach(), pos_loss.detach()]).float()
        n_acc += 1
        if step % 10 == 0 and not bool(torch.isfinite(acc).all()):   # one host sync every 10 steps
            raise RuntimeError(f"non-finite loss by step {step}: main={main.item()} pos={pos_loss.item()}")
        last = step == total - 1
        if (step + 1) % int(ev["log_every"]) == 0 or last or step == 0:
            means = (acc / max(1, n_acc)).tolist()
            acc.zero_()
            n_acc = 0
            el = time.time() - started
            mem = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
            eta_h = el / (step + 1) * (total - step - 1) / 3600
            log(f"step {step + 1}/{total} loss {means[0]:.4f} (main {means[1]:.4f} pos {means[2]:.4f}) "
                f"lr {lr:.2e} w_pos {w_pos:.3f} expl {sampler.used} | {feeds_seen / el:.0f} feeds/s "
                f"peak {mem:.1f} GiB | {el / 60:.1f} min, eta {eta_h:.2f} h")
        if a.dry_run_steps and step + 1 == min(20, a.dry_run_steps - 1):
            t_mark, step_mark = time.time(), step + 1   # skip start-up (workers, kernel selection)
        if a.dry_run_steps and step + 1 >= a.dry_run_steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            el = time.time() - t_mark
            per_epoch_h = el / max(1, step + 1 - step_mark) * sampler.steps_per_epoch / 3600
            mem = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
            log(f"DRY RUN: {step + 1} steps in {el:.0f} s -> {per_epoch_h:.2f} h/epoch, "
                f"{per_epoch_h * float(sch['epochs']):.1f} h for {sch['epochs']} epochs; peak {mem:.1f} GiB")
            return {"dry_run": True, "hours_per_epoch": per_epoch_h, "peak_gib": mem}
        if int(ev["eval_every"]) > 0 and ((step + 1) % int(ev["eval_every"]) == 0) and not last and len(early_ids):
            v = early_val_ndcg(model, val_ds, memmap_dir, early_ids, device, **eval_kw)
            curve.append({"step": step + 1, "val_early_ndcg": v})
            log(f"step {step + 1} early-val NDCG {v:.5f} ({len(early_ids)} feeds)")
    train_minutes = (time.time() - started) / 60
    log(f"training done: {total} steps, {sampler.used} exploration batches, {train_minutes:.1f} min")

    # ---- save, predict, evaluate
    files["checkpoint"].parent.mkdir(parents=True, exist_ok=True)
    variants = {"last": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
    if ema is not None:
        variants["ema"] = {k: v.cpu() for k, v in ema.state_dict_for(model).items()}
    keep = sch["keep"] if sch["keep"] in variants else "last"
    torch.save({"family": adapter.name, "name": name, "seed": a.seed, "recipe": recipe,
                "extras": [c.to_row() for c in extras], "state_dict": variants[keep],
                "ema_state_dict": variants.get("ema"), "kept": keep, "curve": curve}, files["checkpoint"])
    summary: Dict[str, Any] = {"name": name, "total_steps": total, "train_minutes": round(train_minutes, 1),
                               "exploration_batches": sampler.used, "kept": keep, "curve": curve,
                               "files": {k: str(v) for k, v in files.items()}}
    reports = {}
    for vname, sd in variants.items():
        model.load_state_dict(sd)
        suffix = "" if vname == keep else f"_{vname}"
        val_ids = np.arange(n_val, dtype=np.int64)
        vs = predict_feeds(model, val_ds, val_ids, device, **eval_kw)
        if a.max_val_feeds <= 0 and len(vs) != N_ROWS["val"] and val_ds.n_rows == N_ROWS["val"]:
            raise RuntimeError(f"val predictions: {len(vs)} rows")
        vs, raw_ties = _break_ties(vs, memmap_dir, "val", n_val)
        meta = load_val_meta(memmap_dir, feed_indices=val_ids if a.max_val_feeds > 0 else None)
        rep = evaluate_predictions(vs, meta)
        rep["raw_ties_float32"] = int(raw_ties)
        reports[vname] = rep
        vpath = files["val"].with_name(files["val"].stem + suffix + ".npy")
        vpath.parent.mkdir(parents=True, exist_ok=True)
        np.save(vpath, vs.astype(np.float32))
        log(f"[{vname}] val early NDCG W1 {rep['slices']['W1']['mean']:.5f} ± {rep['slices']['W1']['se']:.5f} | "
            f"W4 {rep['slices']['W4']['mean']:.5f} | raw ties {raw_ties} -> {vpath} ({len(vs):,} rows)")
        if not a.skip_test:
            test_ds = OldRecipeDataset(memmap_dir, "test", extras, None, None, recipe["data"]["max_hist_len"])
            n_test = len(test_ds) if a.max_test_feeds <= 0 else min(a.max_test_feeds, len(test_ds))
            ts = predict_feeds(model, test_ds, np.arange(n_test, dtype=np.int64), device, **eval_kw)
            if a.max_test_feeds <= 0 and test_ds.n_rows == N_ROWS["test"] and len(ts) != N_ROWS["test"]:
                raise RuntimeError(f"test predictions: {len(ts)} rows")
            ts, t_ties = _break_ties(ts, memmap_dir, "test", n_test)
            tpath = files["test"].with_name(files["test"].stem + suffix + ".npy")
            np.save(tpath, ts.astype(np.float32))
            log(f"[{vname}] test predictions -> {tpath} ({len(ts):,} rows, raw ties {t_ties})")
    model.load_state_dict(variants[keep])
    summary["val_early_ndcg"] = {k: r["slices"]["W1"]["mean"] for k, r in reports.items()}
    files["report"].parent.mkdir(parents=True, exist_ok=True)
    with files["report"].open("w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "reports": reports}, fh, ensure_ascii=False, indent=2, default=str)
    log(f"done: {json.dumps(summary['val_early_ndcg'])}; report {files['report']}")
    log("CHAIN_DONE")
    return summary


def load_for_inference(adapter: FamilyAdapter, checkpoint: Path, extra_dirs: Optional[Dict[str, str]] = None,
                       use_ema: bool = False) -> Tuple[OldRecipeRanker, Dict[str, Any], List[ExtraColumn]]:
    """Rebuild the wrapped model from a checkpoint written by :func:`run_training` (``extra_dirs`` remaps roots)."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    remap = extra_dirs or {}
    extras = []
    for row in ck["extras"]:
        row = dict(row)
        for old, new in remap.items():
            if row["root"] == old:
                row["root"] = new
        extras.append(ExtraColumn(**row))
    model = build_model(adapter, ck["recipe"], extras)
    model.load_state_dict(ck["ema_state_dict"] if use_ema and ck.get("ema_state_dict") else ck["state_dict"])
    return model, ck, extras


# =============================================================================== CLI
def add_cli_args(parser) -> None:
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--extras", type=Path, action="append", default=[], help="TOML with [[extras]] (repeatable)")
    parser.add_argument("--extra-dir", action="append", default=[], help="KEY=PATH root for extras (repeatable)")
    parser.add_argument("--memmap-dir", type=Path, default=Path("data/memmap"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/oldrecipe"))
    parser.add_argument("--seed", type=int, default=951)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--teacher", type=str, default=None, help="teacher .npy (per train row); 'none' = clicks only")
    parser.add_argument("--teacher-weight", type=float, default=None)
    parser.add_argument("--prandom", type=str, default=None, help="train_prandom .npz/.npy (per train feed)")
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--max-feeds", type=int, default=None)
    parser.add_argument("--max-train-feeds", type=int, default=0)
    parser.add_argument("--max-val-feeds", type=int, default=0)
    parser.add_argument("--max-test-feeds", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--dry-run-steps", type=int, default=0, help="measure speed / memory over N steps and exit")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default="")


def run_args_from_cli(ns) -> RunArgs:
    dirs = {}
    for item in ns.extra_dir:
        key, _, val = item.partition("=")
        if not val:
            raise ValueError(f"--extra-dir expects KEY=PATH, got {item!r}")
        dirs[key] = val
    return RunArgs(memmap_dir=ns.memmap_dir, out_dir=ns.out_dir, seed=ns.seed, tag=ns.tag, teacher=ns.teacher,
                   teacher_weight=ns.teacher_weight, exploration=ns.prandom, extra_dirs=dirs, epochs=ns.epochs,
                   lr=ns.lr, max_train_feeds=ns.max_train_feeds, max_val_feeds=ns.max_val_feeds,
                   max_test_feeds=ns.max_test_feeds, max_steps=ns.max_steps, dry_run_steps=ns.dry_run_steps,
                   skip_test=ns.skip_test, num_workers=ns.num_workers, device=ns.device,
                   max_candidates=ns.max_candidates, max_feeds=ns.max_feeds)
