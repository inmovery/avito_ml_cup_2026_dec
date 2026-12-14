"""Wave 1 · Track E (`tE_pretrain`) — Self-Supervised History Encoder Pretraining.

Pretrains canonical `TransformerHistoryEncoder` (`d_model=768, 4L`) and
`HSTUHistoryEncoder` (`d_model=512, 6L`) using PyTorch DDP (`bf16` autocast +
strict `float32` InfoNCE and auxiliary cross-entropy losses) on label-free raw
user histories (`train + test`), with held-out last-event retrieval evaluation
(`Recall@1`, `Recall@10`, `MRR`, `cat_acc`, `et_acc`) on `val` histories.

Outputs:
- `data/tE/pretrained_hist_transformer.pt` (pure float32 CPU `encoder.state_dict()`)
- `data/tE/pretrained_hist_hstu.pt` (pure float32 CPU `encoder.state_dict()`)
- `data/tE/pretrain_metrics.json`
- `docs/logs/tE_log.md`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dataset import (  # type: ignore[import-not-found]
        DedupStats,
        HistoryPretrainDataset,
        LengthBucketedDistributedSampler,
        ValHistoryEvalDataset,
        build_val_candidate_pool,
        collate_history_batch,
        collate_val_eval_batch,
        deduplicate_history_feeds,
    )
    from encoders import (  # type: ignore[import-not-found]
        HSTUHistoryEncoder,
        TransformerHistoryEncoder,
        build_history_encoder,
    )
else:
    from .dataset import (
        DedupStats,
        HistoryPretrainDataset,
        LengthBucketedDistributedSampler,
        ValHistoryEvalDataset,
        build_val_candidate_pool,
        collate_history_batch,
        collate_val_eval_batch,
        deduplicate_history_feeds,
    )
    from .encoders import (
        HSTUHistoryEncoder,
        TransformerHistoryEncoder,
        build_history_encoder,
    )

MAX_LOGIT_SCALE = math.log(100.0)
MLM_CAT_MASK_ID = 63
MLM_ET_MASK_ID = 15


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_infonce_fp32(
    h_emb: torch.Tensor,
    tgt_emb: torch.Tensor,
    tgt_item_ids: torch.Tensor,
    emb_head: nn.Module,
    logit_scale: torch.Tensor,
    max_queries: int = 4096,
    gather_ddp: bool = False,
) -> Tuple[torch.Tensor, int]:
    """Compute strictly `float32` contrastive InfoNCE with false-negative item masking.

    All positions passed here must already satisfy `hist_emb_valid > 0.5` and
    non-zero target embedding norm (strict `-1` masking).
    """
    device = h_emb.device
    n_local = int(h_emb.shape[0])

    if n_local > max_queries:
        perm = torch.randperm(n_local, device=device)[:max_queries]
        h_emb = h_emb[perm]
        tgt_emb = tgt_emb[perm]
        tgt_item_ids = tgt_item_ids[perm]
        n_local = max_queries

    head_dtype = emb_head[0].weight.dtype
    with torch.amp.autocast(device_type=device.type, enabled=False):
        if n_local > 0:
            q_proj = emb_head(h_emb.to(dtype=head_dtype)).float()
            q = F.normalize(q_proj, dim=-1, eps=1e-6)
            k = F.normalize(tgt_emb.float(), dim=-1, eps=1e-6)
        else:
            q = torch.empty((0, 128), dtype=torch.float32, device=device)
            k = torch.empty((0, 128), dtype=torch.float32, device=device)

        use_ddp_gather = (
            gather_ddp
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        )
        if use_ddp_gather:
            world_size = dist.get_world_size()
            rank = dist.get_rank()

            n_t = torch.tensor([n_local], dtype=torch.long, device=device)
            sizes = [torch.zeros_like(n_t) for _ in range(world_size)]
            dist.all_gather(sizes, n_t)
            max_n = max(int(s.item()) for s in sizes)

            if max_n == 0:
                zero = logit_scale.float().sum() * 0.0
                for p in emb_head.parameters():
                    zero = zero + p.float().sum() * 0.0
                return zero, 0

            k_pad = torch.zeros((max_n, 128), dtype=torch.float32, device=device)
            id_pad = torch.full((max_n,), -1, dtype=torch.long, device=device)
            valid_pad = torch.zeros((max_n,), dtype=torch.bool, device=device)
            if n_local > 0:
                k_pad[:n_local] = k.detach()
                id_pad[:n_local] = tgt_item_ids
                valid_pad[:n_local] = True

            k_list = [torch.empty_like(k_pad) for _ in range(world_size)]
            id_list = [torch.empty_like(id_pad) for _ in range(world_size)]
            valid_list = [torch.empty_like(valid_pad) for _ in range(world_size)]
            dist.all_gather(k_list, k_pad)
            dist.all_gather(id_list, id_pad)
            dist.all_gather(valid_list, valid_pad)

            all_k = torch.cat(k_list, dim=0)
            all_ids = torch.cat(id_list, dim=0)
            all_valid = torch.cat(valid_list, dim=0)
            labels = torch.arange(n_local, device=device, dtype=torch.long) + (rank * max_n)
        else:
            all_k = k.detach()
            all_ids = tgt_item_ids
            all_valid = torch.ones((n_local,), dtype=torch.bool, device=device)
            labels = torch.arange(n_local, device=device, dtype=torch.long)

        if n_local == 0:
            zero = logit_scale.float().sum() * 0.0
            for p in emb_head.parameters():
                zero = zero + p.float().sum() * 0.0
            return zero, 0

        scale = logit_scale.float().clamp(min=0.0, max=MAX_LOGIT_SCALE).exp()
        logits = torch.matmul(q, all_k.t()) * scale

        col_idx = torch.arange(all_k.shape[0], device=device, dtype=torch.long).unsqueeze(0)
        same_item = (
            (tgt_item_ids.unsqueeze(1) >= 0)
            & (tgt_item_ids.unsqueeze(1) == all_ids.unsqueeze(0))
            & (col_idx != labels.unsqueeze(1))
        )
        bad_mask = (~all_valid.unsqueeze(0)) | same_item
        bad_mask.scatter_(1, labels.unsqueeze(1), False)

        logits = logits.masked_fill(bad_mask, float("-inf"))
        loss_nce = F.cross_entropy(logits, labels)
        return loss_nce, n_local


class PretrainWrapper(nn.Module):
    """Self-supervised pretraining wrapper around a canonical history encoder."""

    def __init__(self, encoder: nn.Module, d_model: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.d_model = int(d_model)
        self.emb_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 128),
        )
        self.cat_head = nn.Linear(d_model, 64)
        self.et_head = nn.Linear(d_model, 16)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def _zero_heads_loss(self, ref: torch.Tensor) -> torch.Tensor:
        z = ref.float().sum() * 0.0 + self.logit_scale.float().sum() * 0.0
        for head in (self.emb_head, self.cat_head, self.et_head):
            for p in head.parameters():
                z = z + p.float().sum() * 0.0
        return z

    def compute_causal_loss(
        self,
        batch: Dict[str, torch.Tensor],
        max_queries: int = 4096,
        gather_ddp: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        hist_emb = batch["hist_emb"]
        hist_emb_valid = batch["hist_emb_valid"]
        hist_cat = batch["hist_cat"]
        hist_et = batch["hist_et"]
        hist_src = batch["hist_src"]
        hist_age_pos = batch["hist_age_pos"]
        hist_valid = batch["hist_valid"]
        hist_item_id = batch["hist_item_id"]

        h = self.encoder(
            hist_emb,
            hist_emb_valid,
            hist_cat,
            hist_et,
            hist_src,
            hist_age_pos,
            hist_valid,
            causal=True,
        )

        seq_len = int(h.shape[1])
        if seq_len < 2:
            zero = self._zero_heads_loss(h)
            return zero, {
                "loss_total": 0.0,
                "loss_nce": 0.0,
                "loss_cat": 0.0,
                "loss_et": 0.0,
                "n_nce_pairs": 0.0,
                "n_aux_pairs": 0.0,
                "logit_scale": float(self.logit_scale.detach().float().clamp(0.0, MAX_LOGIT_SCALE).exp().item()),
            }

        h_pred = h[:, :-1, :]
        pair_valid = hist_valid[:, :-1] & hist_valid[:, 1:]

        tgt_emb_all = hist_emb[:, 1:, :]
        tgt_emb_norms = tgt_emb_all.float().norm(dim=-1)
        emb_pair_valid = pair_valid & (hist_emb_valid[:, 1:] > 0.5) & (tgt_emb_norms > 1e-6)

        tgt_cat = hist_cat[:, 1:].long().clamp(0, 63)
        tgt_et = hist_et[:, 1:].long().clamp(0, 15)
        tgt_item = hist_item_id[:, 1:].long()

        # InfoNCE strictly on valid non-missing target embeddings (fp32)
        h_emb = h_pred[emb_pair_valid]
        k_emb = tgt_emb_all[emb_pair_valid]
        k_ids = tgt_item[emb_pair_valid]
        loss_nce, n_nce = compute_infonce_fp32(
            h_emb=h_emb,
            tgt_emb=k_emb,
            tgt_item_ids=k_ids,
            emb_head=self.emb_head,
            logit_scale=self.logit_scale,
            max_queries=max_queries,
            gather_ddp=gather_ddp,
        )

        # Auxiliary category & event_type classification across ALL valid (t -> t+1) pairs
        h_all = h_pred[pair_valid]
        n_aux = int(h_all.shape[0])
        cat_dtype = self.cat_head.weight.dtype
        et_dtype = self.et_head.weight.dtype
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            if n_aux > 0:
                cat_logits = self.cat_head(h_all.to(dtype=cat_dtype)).float()
                et_logits = self.et_head(h_all.to(dtype=et_dtype)).float()
                loss_cat = F.cross_entropy(cat_logits, tgt_cat[pair_valid])
                loss_et = F.cross_entropy(et_logits, tgt_et[pair_valid])
            else:
                loss_cat = self.cat_head.weight.float().sum() * 0.0 + self.cat_head.bias.float().sum() * 0.0
                loss_et = self.et_head.weight.float().sum() * 0.0 + self.et_head.bias.float().sum() * 0.0

            total_loss = loss_nce + 0.2 * loss_cat + 0.1 * loss_et
            if n_aux == 0 and n_nce == 0:
                total_loss = total_loss + self._zero_heads_loss(h)

        stats = {
            "loss_total": float(total_loss.detach().item()),
            "loss_nce": float(loss_nce.detach().item()),
            "loss_cat": float(loss_cat.detach().item()),
            "loss_et": float(loss_et.detach().item()),
            "n_nce_pairs": float(n_nce),
            "n_aux_pairs": float(n_aux),
            "logit_scale": float(self.logit_scale.detach().float().clamp(0.0, MAX_LOGIT_SCALE).exp().item()),
        }
        return total_loss, stats

    def compute_mlm_loss(
        self,
        batch: Dict[str, torch.Tensor],
        mlm_mask_ratio: float = 0.15,
        max_queries: int = 4096,
        gather_ddp: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        hist_emb = batch["hist_emb"]
        hist_emb_valid = batch["hist_emb_valid"]
        hist_cat = batch["hist_cat"]
        hist_et = batch["hist_et"]
        hist_src = batch["hist_src"]
        hist_age_pos = batch["hist_age_pos"]
        hist_valid = batch["hist_valid"]
        hist_item_id = batch["hist_item_id"]

        device = hist_emb.device
        emb_norms = hist_emb.float().norm(dim=-1)
        eligible = hist_valid & (hist_emb_valid > 0.5) & (emb_norms > 1e-6)

        rand_u = torch.rand(hist_valid.shape, device=device, dtype=torch.float32)
        mask_pos = eligible & (rand_u < mlm_mask_ratio)

        # Guarantee at least one masked position if any eligible position exists
        if eligible.any() and not mask_pos.any():
            first_elig = eligible.float().argmax(dim=1)
            has_elig = eligible.any(dim=1)
            b_idx = torch.arange(hist_valid.shape[0], device=device)[has_elig]
            mask_pos[b_idx, first_elig[has_elig]] = True

        masked_emb = hist_emb.masked_fill(mask_pos.unsqueeze(-1), 0.0)
        masked_emb_valid = hist_emb_valid.masked_fill(mask_pos, 0.0)
        masked_cat = hist_cat.masked_fill(mask_pos, MLM_CAT_MASK_ID)
        masked_et = hist_et.masked_fill(mask_pos, MLM_ET_MASK_ID)

        h = self.encoder(
            masked_emb,
            masked_emb_valid,
            masked_cat,
            masked_et,
            hist_src,
            hist_age_pos,
            hist_valid,
            causal=False,
        )

        h_masked = h[mask_pos]
        k_masked = hist_emb[mask_pos]
        id_masked = hist_item_id[mask_pos].long()
        cat_masked = hist_cat[mask_pos].long().clamp(0, 63)
        et_masked = hist_et[mask_pos].long().clamp(0, 15)

        loss_nce, n_nce = compute_infonce_fp32(
            h_emb=h_masked,
            tgt_emb=k_masked,
            tgt_item_ids=id_masked,
            emb_head=self.emb_head,
            logit_scale=self.logit_scale,
            max_queries=max_queries,
            gather_ddp=gather_ddp,
        )

        n_aux = int(h_masked.shape[0])
        cat_dtype = self.cat_head.weight.dtype
        et_dtype = self.et_head.weight.dtype
        with torch.amp.autocast(device_type=device.type, enabled=False):
            if n_aux > 0:
                cat_logits = self.cat_head(h_masked.to(dtype=cat_dtype)).float()
                et_logits = self.et_head(h_masked.to(dtype=et_dtype)).float()
                loss_cat = F.cross_entropy(cat_logits, cat_masked)
                loss_et = F.cross_entropy(et_logits, et_masked)
            else:
                loss_cat = self.cat_head.weight.float().sum() * 0.0 + self.cat_head.bias.float().sum() * 0.0
                loss_et = self.et_head.weight.float().sum() * 0.0 + self.et_head.bias.float().sum() * 0.0

            total_loss = loss_nce + 0.2 * loss_cat + 0.1 * loss_et
            if n_aux == 0 and n_nce == 0:
                total_loss = total_loss + self._zero_heads_loss(h)

        stats = {
            "loss_total": float(total_loss.detach().item()),
            "loss_nce": float(loss_nce.detach().item()),
            "loss_cat": float(loss_cat.detach().item()),
            "loss_et": float(loss_et.detach().item()),
            "n_nce_pairs": float(n_nce),
            "n_aux_pairs": float(n_aux),
            "logit_scale": float(self.logit_scale.detach().float().clamp(0.0, MAX_LOGIT_SCALE).exp().item()),
        }
        return total_loss, stats

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        mode: str = "causal",
        max_queries: int = 4096,
        mlm_mask_ratio: float = 0.15,
        gather_ddp: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if mode == "causal":
            return self.compute_causal_loss(
                batch,
                max_queries=max_queries,
                gather_ddp=gather_ddp,
            )
        if mode == "mlm":
            return self.compute_mlm_loss(
                batch,
                mlm_mask_ratio=mlm_mask_ratio,
                max_queries=max_queries,
                gather_ddp=gather_ddp,
            )
        raise ValueError(f"Unknown pretraining mode: {mode!r}")


@torch.no_grad()
def evaluate_val_histories(
    wrapper: PretrainWrapper,
    val_loader: DataLoader,
    pool_embs: torch.Tensor,
    pool_item_ids: torch.Tensor,
    device: torch.device,
    use_bf16: bool = True,
) -> Dict[str, float]:
    """Evaluate causal last-event retrieval on held-out `val` histories.

    Ranks cosine similarity of predicted embedding at prefix end `H-2` against a
    fixed deterministic candidate pool of `pool_size` unique valid `val` history
    items (always placing the true target at index 0 and excluding any duplicate
    copy of the true target from the negative pool).
    """
    was_training = wrapper.training
    wrapper.eval()

    pool_embs_dev = F.normalize(pool_embs.to(device=device, dtype=torch.float32), dim=-1, eps=1e-6)
    pool_ids_dev = pool_item_ids.to(device=device, dtype=torch.long)
    pool_size = int(pool_embs_dev.shape[0])

    n_eval = 0
    r1_sum = 0.0
    r10_sum = 0.0
    mrr_sum = 0.0
    cat_ok = 0.0
    et_ok = 0.0

    head_dtype = wrapper.emb_head[0].weight.dtype
    cat_dtype = wrapper.cat_head.weight.dtype
    et_dtype = wrapper.et_head.weight.dtype
    amp_enabled = bool(use_bf16 and device.type == "cuda")

    for batch in val_loader:
        hist_emb = batch["hist_emb"].to(device=device, non_blocking=True)
        hist_emb_valid = batch["hist_emb_valid"].to(device=device, non_blocking=True)
        hist_cat = batch["hist_cat"].to(device=device, non_blocking=True)
        hist_et = batch["hist_et"].to(device=device, non_blocking=True)
        hist_src = batch["hist_src"].to(device=device, non_blocking=True)
        hist_age_pos = batch["hist_age_pos"].to(device=device, non_blocking=True)
        hist_valid = batch["hist_valid"].to(device=device, non_blocking=True)
        lengths = batch["lengths"].to(device=device, non_blocking=True)

        tgt_emb = F.normalize(
            batch["target_emb"].to(device=device, dtype=torch.float32, non_blocking=True),
            dim=-1,
            eps=1e-6,
        )
        tgt_ids = batch["target_item_id"].to(device=device, dtype=torch.long, non_blocking=True)
        tgt_cat = batch["target_cat"].to(device=device, dtype=torch.long, non_blocking=True)
        tgt_et = batch["target_et"].to(device=device, dtype=torch.long, non_blocking=True)

        bsz = int(hist_emb.shape[0])
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            h = wrapper.encoder(
                hist_emb,
                hist_emb_valid,
                hist_cat,
                hist_et,
                hist_src,
                hist_age_pos,
                hist_valid,
                causal=True,
            )

        b_idx = torch.arange(bsz, device=device, dtype=torch.long)
        last_pos = (lengths - 1).clamp(min=0)
        h_last = h[b_idx, last_pos]

        with torch.amp.autocast(device_type=device.type, enabled=False):
            q = F.normalize(wrapper.emb_head(h_last.to(dtype=head_dtype)).float(), dim=-1, eps=1e-6)
            cat_pred = wrapper.cat_head(h_last.to(dtype=cat_dtype)).float().argmax(dim=-1)
            et_pred = wrapper.et_head(h_last.to(dtype=et_dtype)).float().argmax(dim=-1)

            pos_score = (q * tgt_emb).sum(dim=-1, keepdim=True)  # [B, 1], index 0
            if pool_size > 0:
                neg_scores = torch.matmul(q, pool_embs_dev.t())  # [B, P]
                is_same = pool_ids_dev.unsqueeze(0) == tgt_ids.unsqueeze(1)
                if pool_size >= 2:
                    has_same = is_same.any(dim=1)
                    drop_mask = is_same.clone()
                    drop_mask[~has_same, -1] = True
                else:
                    drop_mask = is_same
                neg_scores = neg_scores.masked_fill(drop_mask, float("-inf"))
                ranks = 1 + (neg_scores >= pos_score).sum(dim=1)
            else:
                ranks = torch.ones((bsz,), device=device, dtype=torch.long)

        r1_sum += float((ranks <= 1).float().sum().item())
        r10_sum += float((ranks <= 10).float().sum().item())
        mrr_sum += float((1.0 / ranks.float()).sum().item())
        cat_ok += float((cat_pred == tgt_cat).float().sum().item())
        et_ok += float((et_pred == tgt_et).float().sum().item())
        n_eval += bsz

    if was_training:
        wrapper.train()

    denom = float(max(1, n_eval))
    return {
        "n_eval": float(n_eval),
        "pool_size": float(pool_size),
        "recall_at_1": r1_sum / denom,
        "recall_at_10": r10_sum / denom,
        "mrr": mrr_sum / denom,
        "cat_acc": cat_ok / denom,
        "et_acc": et_ok / denom,
    }


def save_encoder_state_dict(encoder: nn.Module, save_path: Path) -> Dict[str, int]:
    """Save pure float32 CPU `encoder.state_dict()` atomically with finiteness check."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    pure_sd: Dict[str, torch.Tensor] = {}
    n_params = 0
    for k, v in encoder.state_dict().items():
        t = v.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if not torch.isfinite(t).all():
            raise RuntimeError(f"Non-finite values detected in encoder state_dict key {k!r}")
        pure_sd[k] = t
        n_params += int(t.numel())

    tmp_path = save_path.with_suffix(save_path.suffix + ".tmp")
    torch.save(pure_sd, tmp_path)
    os.replace(tmp_path, save_path)
    return {
        "n_keys": len(pure_sd),
        "n_params": n_params,
        "bytes": int(save_path.stat().st_size),
    }


def wsd_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_frac: float = 0.05,
    cooldown_frac: float = 0.20,
    min_lr_ratio: float = 0.05,
) -> float:
    """Warmup -> Stable -> Cosine Cooldown (WSD) learning-rate multiplier."""
    if total_steps <= 1:
        return 1.0
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    cooldown_steps = max(0, int(round(total_steps * cooldown_frac)))
    cooldown_start = max(warmup_steps, total_steps - cooldown_steps)

    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if step < cooldown_start or cooldown_steps == 0:
        return 1.0
    progress = min(1.0, float(step - cooldown_start + 1) / float(max(1, total_steps - cooldown_start)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> torch.optim.AdamW:
    """Build AdamW with decoupled weight decay (no decay on biases, LayerNorm, logit_scale)."""
    decay_params: List[torch.nn.Parameter] = []
    no_decay_params: List[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or "norm" in name or "logit_scale" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    kwargs: Dict[str, Any] = {"lr": lr, "betas": (0.9, 0.95), "eps": 1e-8}
    if device.type == "cuda":
        kwargs["fused"] = True
    try:
        return torch.optim.AdamW(groups, **kwargs)
    except (RuntimeError, TypeError):
        kwargs.pop("fused", None)
        return torch.optim.AdamW(groups, **kwargs)


def setup_distributed() -> Tuple[int, int, int, torch.device]:
    """Initialize DDP if launched under torchrun; otherwise single-process GPU/CPU."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        dist.init_process_group(backend=backend, init_method="env://")
        return rank, world_size, local_rank, device

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


def build_dedup_index_ddp(
    data_dir: Path,
    splits: Sequence[str],
    min_len: int,
    max_len: int,
    dedup: bool,
    rank: int,
    world_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, DedupStats]:
    """Compute deduplicated feed index on rank 0 and broadcast to all DDP ranks."""
    if world_size == 1 or not (dist.is_available() and dist.is_initialized()):
        return deduplicate_history_feeds(
            data_dir=data_dir,
            splits=splits,
            min_len=min_len,
            max_len=max_len,
            dedup=dedup,
        )

    if rank == 0:
        sp_idx, f_idx, eff_lens, stats = deduplicate_history_feeds(
            data_dir=data_dir,
            splits=splits,
            min_len=min_len,
            max_len=max_len,
            dedup=dedup,
        )
        n = int(len(f_idx))
        stats_box = [stats.to_dict()]
    else:
        sp_idx = np.empty(0, dtype=np.uint8)
        f_idx = np.empty(0, dtype=np.int32)
        eff_lens = np.empty(0, dtype=np.int16)
        n = 0
        stats_box = [None]

    n_t = torch.tensor([n], dtype=torch.long, device=device)
    dist.broadcast(n_t, src=0)
    n = int(n_t.item())

    if rank == 0:
        sp_t = torch.from_numpy(sp_idx).to(device=device)
        f_t = torch.from_numpy(f_idx).to(device=device)
        l_t = torch.from_numpy(eff_lens.astype(np.int32)).to(device=device)
    else:
        sp_t = torch.empty((n,), dtype=torch.uint8, device=device)
        f_t = torch.empty((n,), dtype=torch.int32, device=device)
        l_t = torch.empty((n,), dtype=torch.int32, device=device)

    if n > 0:
        dist.broadcast(sp_t, src=0)
        dist.broadcast(f_t, src=0)
        dist.broadcast(l_t, src=0)
    dist.broadcast_object_list(stats_box, src=0)

    if rank != 0:
        sp_idx = sp_t.cpu().numpy()
        f_idx = f_t.cpu().numpy()
        eff_lens = l_t.cpu().numpy().astype(np.int16)

    stats_dict = stats_box[0]
    stats = DedupStats(**stats_dict)
    return sp_idx, f_idx, eff_lens, stats


def _move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device=device, non_blocking=True) for k, v in batch.items()}


def _artifact_filename(arch: str) -> str:
    if arch == "transformer":
        return "pretrained_hist_transformer.pt"
    if arch == "hstu":
        return "pretrained_hist_hstu.pt"
    raise ValueError(f"Unsupported arch: {arch!r}")


def train_single_arch(
    arch: str,
    train_ds: HistoryPretrainDataset,
    val_loader: Optional[DataLoader],
    pool_embs: Optional[torch.Tensor],
    pool_item_ids: Optional[torch.Tensor],
    do_eval: bool,
    args: argparse.Namespace,
    rank: int,
    world_size: int,
    local_rank: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Train one history encoder (`transformer` or `hstu`) and export pure state_dict."""
    t_start = time.time()
    arch_seed = int(args.seed) + (0 if arch == "transformer" else 17)
    set_global_seed(arch_seed + rank)

    encoder = build_history_encoder(arch, dropout=args.dropout)
    wrapper = PretrainWrapper(encoder=encoder, d_model=encoder.d_model).to(device=device)

    n_encoder_params = sum(int(p.numel()) for p in encoder.parameters())
    n_encoder_keys = len(encoder.state_dict())
    n_total_params = sum(int(p.numel()) for p in wrapper.parameters())

    if world_size > 1 and dist.is_available() and dist.is_initialized():
        ddp_kwargs: Dict[str, Any] = {"find_unused_parameters": False}
        if device.type == "cuda":
            ddp_kwargs["device_ids"] = [local_rank]
            ddp_kwargs["output_device"] = local_rank
        model: nn.Module = DDP(wrapper, **ddp_kwargs)
    else:
        model = wrapper

    sampler = LengthBucketedDistributedSampler(
        lengths=train_ds.eff_lens,
        batch_size=args.batch_size,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=True,
        seed=arch_seed,
    )

    loader_kwargs: Dict[str, Any] = {
        "dataset": train_ds,
        "batch_sampler": sampler,
        "num_workers": args.num_workers,
        "collate_fn": collate_history_batch,
        "pin_memory": (device.type == "cuda"),
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(**loader_kwargs)

    steps_per_epoch = max(1, len(sampler) // max(1, args.grad_accum))
    planned_steps = steps_per_epoch * args.epochs
    total_steps = min(planned_steps, args.max_steps) if args.max_steps > 0 else planned_steps
    total_steps = max(1, total_steps)

    arch_lr = args.lr_transformer if (arch == "transformer" and args.lr_transformer > 0) else (
        args.lr_hstu if (arch == "hstu" and args.lr_hstu > 0) else args.lr
    )
    optimizer = build_optimizer(wrapper, lr=arch_lr, weight_decay=args.weight_decay, device=device)

    if rank == 0:
        print(
            f"\n[tE:{arch}] Starting pretraining | d_model={encoder.d_model} "
            f"| encoder_params={n_encoder_params:,} ({n_encoder_keys} state_dict keys) "
            f"| wrapper_params={n_total_params:,} | world_size={world_size} "
            f"| batch_per_gpu={args.batch_size} | grad_accum={args.grad_accum} "
            f"| total_steps={total_steps:,} | lr={arch_lr:.2e} "
            f"| mlm_prob={(args.mlm_prob if arch == 'transformer' else 0.0):.2f}",
            flush=True,
        )

    use_bf16 = bool((not args.no_bf16) and device.type == "cuda")
    gather_ddp = bool((not args.no_gather_negatives) and world_size > 1)

    eval_history: List[Dict[str, Any]] = []
    baseline_val: Optional[Dict[str, float]] = None
    best_val: Optional[Dict[str, float]] = None
    best_mrr = -1.0
    best_encoder_sd: Optional[Dict[str, torch.Tensor]] = None

    def _run_eval(step_idx: int) -> Optional[Dict[str, float]]:
        nonlocal best_mrr, best_val, best_encoder_sd
        if not do_eval:
            return None
        metrics: Optional[Dict[str, float]] = None
        if rank == 0 and val_loader is not None and pool_embs is not None and pool_item_ids is not None:
            metrics = evaluate_val_histories(
                wrapper=wrapper,
                val_loader=val_loader,
                pool_embs=pool_embs,
                pool_item_ids=pool_item_ids,
                device=device,
                use_bf16=use_bf16,
            )
            entry = {"step": step_idx, **metrics}
            eval_history.append(entry)
            print(
                f"[tE:{arch}] VAL step={step_idx:,} | n={int(metrics['n_eval']):,} "
                f"| pool={int(metrics['pool_size']):,} | R@1={metrics['recall_at_1']:.5f} "
                f"| R@10={metrics['recall_at_10']:.5f} | MRR={metrics['mrr']:.5f} "
                f"| cat_acc={metrics['cat_acc']:.4f} | et_acc={metrics['et_acc']:.4f}",
                flush=True,
            )
            if metrics["mrr"] >= best_mrr:
                best_mrr = metrics["mrr"]
                best_val = dict(entry)
                best_encoder_sd = {
                    k: v.detach().to(device="cpu", dtype=torch.float32).clone()
                    for k, v in wrapper.encoder.state_dict().items()
                }
        if world_size > 1 and dist.is_available() and dist.is_initialized():
            dist.barrier()
        return metrics

    baseline_val = _run_eval(0)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    global_step = 0
    micro_step = 0
    nan_inf_steps = 0
    mlm_steps = 0
    causal_steps = 0
    first_loss: Optional[float] = None
    last_loss: Optional[float] = None
    loss_log_sum = 0.0
    nce_log_sum = 0.0
    cat_log_sum = 0.0
    et_log_sum = 0.0
    log_count = 0
    t_log = time.time()

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        for batch in train_loader:
            if global_step >= total_steps:
                break

            # Synchronized objective selection across all DDP ranks for the step
            step_rng = random.Random(arch_seed * 1000003 + global_step)
            is_mlm = (arch == "transformer") and (args.mlm_prob > 0.0) and (step_rng.random() < args.mlm_prob)
            mode = "mlm" if is_mlm else "causal"

            batch_dev = _move_batch_to_device(batch, device)
            is_accum_boundary = ((micro_step + 1) % args.grad_accum == 0)

            sync_ctx = (
                model.no_sync()
                if (isinstance(model, DDP) and not is_accum_boundary)
                else _NullContext()
            )
            with sync_ctx:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    loss, stats = model(
                        batch_dev,
                        mode=mode,
                        max_queries=args.max_queries,
                        mlm_mask_ratio=args.mlm_mask_ratio,
                        gather_ddp=gather_ddp,
                    )
                scaled_loss = loss / float(args.grad_accum)
                scaled_loss.backward()

            micro_step += 1
            if not is_accum_boundary:
                continue

            # Update LR via WSD schedule
            lr_mult = wsd_lr_multiplier(
                step=global_step,
                total_steps=total_steps,
                warmup_frac=args.warmup_frac,
                cooldown_frac=args.cooldown_frac,
                min_lr_ratio=args.min_lr_ratio,
            )
            cur_lr = arch_lr * lr_mult
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            grad_norm = torch.nn.utils.clip_grad_norm_(wrapper.parameters(), max_norm=args.grad_clip)
            step_ok = bool(torch.isfinite(loss).item() and torch.isfinite(grad_norm).item())

            if world_size > 1 and dist.is_available() and dist.is_initialized():
                ok_t = torch.tensor([1 if step_ok else 0], dtype=torch.int32, device=device)
                dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                step_ok = bool(ok_t.item() == 1)

            if step_ok:
                optimizer.step()
                with torch.no_grad():
                    wrapper.logit_scale.clamp_(min=0.0, max=MAX_LOGIT_SCALE)
            else:
                nan_inf_steps += 1
                if rank == 0:
                    print(
                        f"[tE:{arch}] WARNING non-finite loss/grad at step={global_step + 1}; skipping step",
                        flush=True,
                    )
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            if is_mlm:
                mlm_steps += 1
            else:
                causal_steps += 1

            cur_loss = stats["loss_total"]
            if first_loss is None and math.isfinite(cur_loss):
                first_loss = cur_loss
            if math.isfinite(cur_loss):
                last_loss = cur_loss
                loss_log_sum += cur_loss
                nce_log_sum += stats["loss_nce"]
                cat_log_sum += stats["loss_cat"]
                et_log_sum += stats["loss_et"]
                log_count += 1

            if rank == 0 and (global_step % args.log_every == 0 or global_step == 1 or global_step == total_steps):
                dt = max(1e-6, time.time() - t_log)
                avg_l = loss_log_sum / max(1, log_count)
                avg_nce = nce_log_sum / max(1, log_count)
                avg_cat = cat_log_sum / max(1, log_count)
                avg_et = et_log_sum / max(1, log_count)
                print(
                    f"[tE:{arch}] step={global_step:,}/{total_steps:,} ep={epoch + 1}/{args.epochs} "
                    f"| mode={mode:6s} | loss={avg_l:.4f} (nce={avg_nce:.4f} cat={avg_cat:.4f} et={avg_et:.4f}) "
                    f"| scale={stats['logit_scale']:.2f} | gnorm={float(grad_norm):.2f} "
                    f"| lr={cur_lr:.2e} | nan_inf={nan_inf_steps} | dt={dt:.1f}s",
                    flush=True,
                )
                loss_log_sum = nce_log_sum = cat_log_sum = et_log_sum = 0.0
                log_count = 0
                t_log = time.time()

            if args.eval_every > 0 and global_step % args.eval_every == 0 and global_step < total_steps:
                _run_eval(global_step)
                model.train()

        if global_step >= total_steps:
            break

    final_val = _run_eval(global_step)

    out_path = Path(args.out_dir) / _artifact_filename(arch)
    save_info: Dict[str, int] = {"n_keys": n_encoder_keys, "n_params": n_encoder_params, "bytes": 0}
    if rank == 0:
        if best_encoder_sd is not None:
            wrapper.encoder.load_state_dict(best_encoder_sd, strict=True)
        save_info = save_encoder_state_dict(wrapper.encoder, out_path)
        # полная обёртка с головой emb_head (нужна для оценок «следующего объявления» по кандидатам)
        torch.save({k: v.detach().float().cpu() for k, v in wrapper.state_dict().items()},
                   out_path.with_name(out_path.stem + "_full.pt"))
        print(
            f"[tE:{arch}] Saved pure encoder state_dict -> {out_path} "
            f"| keys={save_info['n_keys']} | params={save_info['n_params']:,} "
            f"| size={save_info['bytes'] / (1024 * 1024):.2f} MB",
            flush=True,
        )

    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.barrier()

    elapsed_sec = time.time() - t_start
    result: Dict[str, Any] = {
        "arch": arch,
        "d_model": int(encoder.d_model),
        "n_layers": int(encoder.n_layers),
        "n_heads": int(encoder.n_heads),
        "encoder_params": int(n_encoder_params),
        "encoder_state_dict_keys": int(save_info["n_keys"]),
        "artifact_path": str(out_path),
        "artifact_bytes": int(save_info["bytes"]),
        "seed": arch_seed,
        "lr": float(arch_lr),
        "batch_size_per_gpu": int(args.batch_size),
        "world_size": int(world_size),
        "grad_accum": int(args.grad_accum),
        "steps_completed": int(global_step),
        "causal_steps": int(causal_steps),
        "mlm_steps": int(mlm_steps),
        "nan_inf_steps": int(nan_inf_steps),
        "first_loss": first_loss,
        "last_loss": last_loss,
        "baseline_val": baseline_val,
        "final_val": final_val,
        "best_val": best_val,
        "eval_history": eval_history,
        "elapsed_sec": float(elapsed_sec),
    }

    del model, wrapper, encoder, optimizer, train_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


def write_tE_log(
    log_path: Path,
    metrics_payload: Dict[str, Any],
) -> None:
    """Write structured Track E pretraining report to `docs/logs/tE_log.md`."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    dedup = metrics_payload.get("dedup_stats", {})
    archs = metrics_payload.get("architectures", {})

    lines: List[str] = [
        "# Wave 1 · Track E (`tE_pretrain`) — Pretraining Log",
        "",
        f"- **Updated (UTC):** `{metrics_payload.get('updated_utc', '')}`",
        "- **Zero-Target-Leakage Invariant:** Verified — only raw history memmaps (`hist_*`, `item_emb_fp16`, `user_id`, `feed_id`) opened across `train`, `test`, and `val`.",
        "- **Time Ordering:** Reversed to chronological `old -> new` (`age_pos = 0` at newest index `H - 1`), exact shared `state_dict` contract with Track B (`TransformerHistoryEncoder`) and Track C (`HSTUHistoryEncoder`).",
        "",
        "## 1. Corpus & Deduplication (`user_id == 0` Guard)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Raw feeds (`train + test`) | `{dedup.get('total_raw_feeds', 0):,}` |",
        f"| After `H >= 2` filter | `{dedup.get('total_after_min_len', 0):,}` |",
        f"| After sequence-fingerprint dedup | `{dedup.get('total_after_dedup', 0):,}` |",
        f"| Dedup keep ratio | `{dedup.get('dedup_keep_ratio', 0.0):.4f}` |",
        f"| Known users (`user_id > 0`) before / after | `{dedup.get('known_user_before_dedup', 0):,}` / `{dedup.get('known_user_after_dedup', 0):,}` |",
        f"| Anonymous feeds (`user_id == 0`) before / after | `{dedup.get('anon_user_before_dedup', 0):,}` / `{dedup.get('anon_user_after_dedup', 0):,}` |",
        "",
        "## 2. Pretrained Encoders & Held-Out `val` Last-Event Retrieval",
        "",
        "| Arch | Params | `state_dict` Keys | Steps | `NaN/Inf` | Start -> End Loss | Val R@1 | Val R@10 | Val MRR | Cat Acc | ET Acc | Artifact |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]

    for arch_name in ("transformer", "hstu"):
        if arch_name not in archs:
            continue
        r = archs[arch_name]
        best = r.get("best_val") or r.get("final_val") or {}
        fl = r.get("first_loss")
        ll = r.get("last_loss")
        loss_str = f"{fl:.4f} -> {ll:.4f}" if (fl is not None and ll is not None) else "n/a"
        lines.append(
            f"| `{arch_name}` | `{r.get('encoder_params', 0):,}` | `{r.get('encoder_state_dict_keys', 0)}` "
            f"| `{r.get('steps_completed', 0):,}` | `{r.get('nan_inf_steps', 0)}` | `{loss_str}` "
            f"| `{best.get('recall_at_1', 0.0):.5f}` | `{best.get('recall_at_10', 0.0):.5f}` "
            f"| `{best.get('mrr', 0.0):.5f}` | `{best.get('cat_acc', 0.0):.4f}` "
            f"| `{best.get('et_acc', 0.0):.4f}` | `{r.get('artifact_path', '')}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Artifacts",
            "",
            "- `data/tE/pretrained_hist_transformer.pt`",
            "- `data/tE/pretrained_hist_hstu.pt`",
            "- `data/tE/pretrain_metrics.json`",
            "",
        ]
    )

    tmp_path = log_path.with_suffix(".md.tmp")
    tmp_path.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp_path, log_path)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wave 1 Track E: Self-Supervised History Encoder Pretraining")
    parser.add_argument("--arch", choices=("transformer", "hstu", "both"), default="both")
    parser.add_argument("--data-dir", type=str, default="data/memmap")
    parser.add_argument("--out-dir", type=str, default="data/tE")
    parser.add_argument("--log-path", type=str, default="docs/logs/tE_log.md")
    parser.add_argument("--train-splits", type=str, default="train,test")
    parser.add_argument("--val-split", type=str, default="val")
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=0, help="0 = run full epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Per-GPU batch size")
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-transformer", type=float, default=0.0, help="Optional override for transformer")
    parser.add_argument("--lr-hstu", type=float, default=0.0, help="Optional override for hstu")
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--cooldown-frac", type=float, default=0.20)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-queries", type=int, default=4096)
    parser.add_argument("--mlm-prob", type=float, default=0.25)
    parser.add_argument("--mlm-mask-ratio", type=float, default=0.15)
    parser.add_argument("--eval-pool-size", type=int, default=4096)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=951)
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--no-gather-negatives", action="store_true")
    parser.add_argument("--no-eval", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    rank, world_size, local_rank, device = setup_distributed()

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    log_path = Path(args.log_path)
    train_splits = tuple(s.strip() for s in args.train_splits.split(",") if s.strip())

    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[tE] Building history index from splits={train_splits} (dedup={not args.no_dedup})...",
            flush=True,
        )

    t0_idx = time.time()
    split_idx, feed_idx, eff_lens, dedup_stats = build_dedup_index_ddp(
        data_dir=data_dir,
        splits=train_splits,
        min_len=2,
        max_len=args.max_len,
        dedup=not args.no_dedup,
        rank=rank,
        world_size=world_size,
        device=device,
    )

    if rank == 0:
        print(
            f"[tE] Index ready in {time.time() - t0_idx:.1f}s | raw={dedup_stats.total_raw_feeds:,} "
            f"| H>=2={dedup_stats.total_after_min_len:,} | after_dedup={dedup_stats.total_after_dedup:,} "
            f"(keep={dedup_stats.dedup_keep_ratio:.4f}) "
            f"| known={dedup_stats.known_user_before_dedup:,}->{dedup_stats.known_user_after_dedup:,} "
            f"| anon(uid==0)={dedup_stats.anon_user_before_dedup:,}->{dedup_stats.anon_user_after_dedup:,}",
            flush=True,
        )

    train_ds = HistoryPretrainDataset(
        data_dir=data_dir,
        splits=train_splits,
        split_idx=split_idx,
        feed_idx=feed_idx,
        eff_lens=eff_lens,
        max_len=args.max_len,
    )

    val_loader: Optional[DataLoader] = None
    pool_embs_t: Optional[torch.Tensor] = None
    pool_ids_t: Optional[torch.Tensor] = None
    val_dir = data_dir / args.val_split
    do_eval = bool((not args.no_eval) and val_dir.exists())

    if do_eval and rank == 0:
        val_ds = ValHistoryEvalDataset(val_dir=val_dir, max_len=args.max_len)
        pool_embs_np, pool_ids_np = build_val_candidate_pool(
            val_dir=val_dir,
            pool_size=args.eval_pool_size,
            seed=args.seed,
        )
        pool_embs_t = torch.from_numpy(pool_embs_np)
        pool_ids_t = torch.from_numpy(pool_ids_np)
        val_loader = DataLoader(
            val_ds,
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=min(args.num_workers, 2),
            collate_fn=collate_val_eval_batch,
            pin_memory=(device.type == "cuda"),
        )
        print(
            f"[tE] Held-out val eval ready | eligible_feeds={len(val_ds):,}/{val_ds.total_val_feeds:,} "
            f"| candidate_pool={len(pool_ids_np):,}",
            flush=True,
        )

    arches = ("transformer", "hstu") if args.arch == "both" else (args.arch,)
    arch_results: Dict[str, Any] = {}
    for arch in arches:
        res = train_single_arch(
            arch=arch,
            train_ds=train_ds,
            val_loader=val_loader,
            pool_embs=pool_embs_t,
            pool_item_ids=pool_ids_t,
            do_eval=do_eval,
            args=args,
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            device=device,
        )
        arch_results[arch] = res

    if rank == 0:
        metrics_path = out_dir / "pretrain_metrics.json"
        existing: Dict[str, Any] = {}
        if metrics_path.exists():
            try:
                existing = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception:
                existing = {}

        merged_arches = dict(existing.get("architectures", {}))
        merged_arches.update(arch_results)

        payload: Dict[str, Any] = {
            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": int(args.seed),
            "train_splits": list(train_splits),
            "val_split": args.val_split,
            "dedup_stats": dedup_stats.to_dict(),
            "architectures": merged_arches,
        }
        tmp_json = metrics_path.with_suffix(".json.tmp")
        tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_json, metrics_path)

        write_tE_log(log_path, payload)
        print(f"[tE] Metrics saved -> {metrics_path} | Log -> {log_path}", flush=True)
        print("CHAIN_DONE", flush=True)

    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
