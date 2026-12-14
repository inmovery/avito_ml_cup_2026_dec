"""Wave 1 · Track B (tB_e2e_trans) Training, Model Soups, Permutation TTA & Evaluation Script.

Features:
- PyTorch DDP (8x H100 / 4-8x B200) + seamless single-GPU and CPU execution.
- Native bf16 autocast backbone with explicit float32 logits, loss, EMA, Soup, and TTA (Variant A).
- Length-bucketed DDP sampling (minimizes candidate padding and matches step lengths across GPUs).
- AdamW with stronger weight decay on g_pos (0.05) vs f_rel/backbone (0.01).
- WSD learning rate schedule (5% warmup -> 75% stable -> 20% cosine/linear cooldown).
- Tail-EMA (decay=0.9998) over the last 30% of optimizer steps.
- 5 evenly-spaced cooldown checkpoints -> exact float32 soup_5 weight average.
- Deterministic Permutation TTA (default K=6) in float32 with g_pos strictly disabled.
- Strict early-val-only evaluation via src/eval_ndcg.py (NEVER opens cand_target_locked_full.npy).
- Wave 2 readiness: --pretrained-hist-path loads Track E TransformerHistoryEncoder with strict=True.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Ensure repo root is on sys.path for both `-m src.tB_e2e_trans.train` and direct script execution.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from src.eval_ndcg import (
    ValMeta,
    assert_early_only,
    count_float32_ties,
    evaluate_predictions,
    save_report,
)
from src.tB_e2e_trans.dataset import (
    AvitoMemmapFeedDataset,
    InferenceLengthBucketedBatchSampler,
    LengthBucketedDistributedBatchSampler,
    collate_feeds,
)
from src.tB_e2e_trans.model import (
    E2ESetRankTransformer,
    ListSoftmaxH1Loss,
    count_parameters,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def init_distributed() -> Tuple[int, int, int, torch.device]:
    """Initialize DDP if launched with torchrun; otherwise run on single GPU or CPU."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")

    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
        dist.barrier()

    return rank, local_rank, world_size, device


def ddp_barrier(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.barrier()


def cleanup_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def load_val_meta(data_dir: str | Path, max_val_feeds: int = 0) -> ValMeta:
    """Load ValMeta strictly using cand_target_early_only.npy and verify assert_early_only."""
    root = Path(data_dir)
    val_dir = root / "val"
    npz = np.load(root / "val_meta.npz")

    feed_indptr = np.asarray(np.load(val_dir / "feed_indptr.npy", mmap_mode="r"), dtype=np.int64)
    cand_item_id = np.asarray(np.load(val_dir / "cand_item_id.npy", mmap_mode="r"), dtype=np.int64)
    # STRICT LOCK: ONLY ever open cand_target_early_only.npy!
    cand_target = np.asarray(np.load(val_dir / "cand_target_early_only.npy", mmap_mode="r"), dtype=np.int8)

    early_mask = np.asarray(npz["early_mask"], dtype=np.bool_)
    is_w4 = np.asarray(npz["is_w4"], dtype=np.bool_)
    is_w4_clean = np.asarray(npz["is_w4_clean"], dtype=np.bool_)
    d36_fold = np.asarray(npz["d36_fold"], dtype=np.int8)

    if max_val_feeds > 0 and max_val_feeds < len(early_mask):
        n = int(max_val_feeds)
        feed_indptr = feed_indptr[: n + 1]
        n_rows = int(feed_indptr[-1])
        cand_item_id = cand_item_id[:n_rows]
        cand_target = cand_target[:n_rows]
        early_mask = early_mask[:n]
        is_w4 = is_w4[:n]
        is_w4_clean = is_w4_clean[:n]
        d36_fold = d36_fold[:n]

    meta = ValMeta(
        feed_indptr=feed_indptr,
        item_id=cand_item_id,
        target=cand_target,
        early_mask=early_mask,
        is_w4=is_w4,
        is_w4_clean=is_w4_clean,
        d36_fold=d36_fold,
    )
    assert_early_only(meta)
    return meta


def load_pretrained_hist_encoder(model: E2ESetRankTransformer, path: str | Path) -> None:
    """Load Track E pretrained TransformerHistoryEncoder weights with strict=True."""
    ckpt_path = Path(path)
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(ckpt_path, map_location="cpu")

    if isinstance(payload, dict):
        if "hist_encoder" in payload and isinstance(payload["hist_encoder"], dict):
            sd = payload["hist_encoder"]
        elif "state_dict" in payload and isinstance(payload["state_dict"], dict):
            sd = payload["state_dict"]
        elif "model" in payload and isinstance(payload["model"], dict):
            sd = payload["model"]
        else:
            sd = payload
    else:
        raise ValueError(f"Unsupported checkpoint payload type: {type(payload)}")

    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        key = k
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("hist_encoder."):
            key = key[len("hist_encoder.") :]
        cleaned[key] = v

    model.hist_encoder.load_state_dict(cleaned, strict=True)


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.01,
    pos_weight_decay: float = 0.05,
    betas: Tuple[float, float] = (0.9, 0.95),
) -> torch.optim.AdamW:
    """Build AdamW with separate stronger weight decay on g_pos vs f_rel/backbone."""
    main_decay: List[nn.Parameter] = []
    main_no_decay: List[nn.Parameter] = []
    pos_decay: List[nn.Parameter] = []
    pos_no_decay: List[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_pos = "pos_tower" in name
        is_no_decay = (param.ndim < 2) or name.endswith(".bias") or ("norm" in name.lower())
        if is_pos:
            if is_no_decay:
                pos_no_decay.append(param)
            else:
                pos_decay.append(param)
        else:
            if is_no_decay:
                main_no_decay.append(param)
            else:
                main_decay.append(param)

    param_groups = [
        {"params": main_decay, "weight_decay": weight_decay, "group_name": "main_decay"},
        {"params": main_no_decay, "weight_decay": 0.0, "group_name": "main_no_decay"},
        {"params": pos_decay, "weight_decay": pos_weight_decay, "group_name": "pos_decay"},
        {"params": pos_no_decay, "weight_decay": 0.0, "group_name": "pos_no_decay"},
    ]
    param_groups = [g for g in param_groups if len(g["params"]) > 0]

    use_fused = torch.cuda.is_available() and all(
        p.is_cuda for g in param_groups for p in g["params"]
    )
    try:
        return torch.optim.AdamW(param_groups, lr=lr, betas=betas, eps=1e-8, fused=use_fused)
    except (TypeError, RuntimeError):
        return torch.optim.AdamW(param_groups, lr=lr, betas=betas, eps=1e-8)


def wsd_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_frac: float = 0.05,
    cooldown_frac: float = 0.20,
    min_lr_ratio: float = 0.02,
    cooldown_type: str = "cosine",
) -> float:
    """Warmup -> Stable -> Cooldown (WSD) learning-rate multiplier for 0-based optimizer step."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    cooldown_steps = max(1, int(round(total_steps * cooldown_frac)))
    if warmup_steps + cooldown_steps > total_steps:
        warmup_steps = max(1, total_steps // 5)
        cooldown_steps = max(1, total_steps - warmup_steps)
    cooldown_start = max(warmup_steps, total_steps - cooldown_steps)

    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if step < cooldown_start:
        return 1.0

    progress = min(1.0, float(step - cooldown_start) / float(max(1, total_steps - cooldown_start)))
    if cooldown_type == "linear":
        return float(1.0 - (1.0 - min_lr_ratio) * progress)
    return float(min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress)))


def compute_cooldown_checkpoint_steps(
    total_steps: int,
    warmup_frac: float = 0.05,
    cooldown_frac: float = 0.20,
    n_ckpts: int = 5,
) -> List[int]:
    """Return ``n_ckpts`` evenly-spaced 1-based optimizer step numbers across the cooldown phase."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    cooldown_steps = max(1, int(round(total_steps * cooldown_frac)))
    if warmup_steps + cooldown_steps > total_steps:
        warmup_steps = max(1, total_steps // 5)
        cooldown_steps = max(1, total_steps - warmup_steps)
    cooldown_start = max(warmup_steps, total_steps - cooldown_steps)

    span = max(1, total_steps - cooldown_start)
    if span >= n_ckpts:
        steps = [
            max(1, min(total_steps, int(round(cooldown_start + (k * span) / float(n_ckpts)))))
            for k in range(1, n_ckpts + 1)
        ]
    else:
        # Tiny smoke-test fallback: space across the final steps up to total_steps
        start = max(1, total_steps - n_ckpts + 1)
        steps = [
            max(1, min(total_steps, int(round(start + ((k - 1) * (total_steps - start)) / float(max(1, n_ckpts - 1))))))
            for k in range(1, n_ckpts + 1)
        ]
    steps[-1] = total_steps
    return steps


class TailEMA:
    """Tail Exponential Moving Average in float32, activated over the final fraction of training steps."""

    def __init__(
        self,
        decay: float = 0.9998,
        start_step: int = 0,
    ) -> None:
        self.decay = float(decay)
        self.start_step = int(start_step)
        self.n_updates = 0
        self.shadow: Optional[Dict[str, torch.Tensor]] = None

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        if step < self.start_step:
            return
        if self.shadow is None:
            self.shadow = {
                k: v.detach().to(dtype=torch.float32).clone()
                for k, v in model.state_dict().items()
            }
            self.n_updates = 1
            return

        self.n_updates += 1
        # Smooth ramp into decay=0.9998 so early tail snapshots don't dominate over subsequent updates.
        d = min(self.decay, float(self.n_updates - 1) / float(self.n_updates))
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if torch.is_floating_point(s):
                s.mul_(d).add_(v.detach().to(device=s.device, dtype=torch.float32), alpha=1.0 - d)
            else:
                s.copy_(v.detach().to(device=s.device))

    @torch.no_grad()
    def ensure_initialized(self, model: nn.Module) -> None:
        if self.shadow is None:
            self.shadow = {
                k: v.detach().to(dtype=torch.float32).clone()
                for k, v in model.state_dict().items()
            }
            self.n_updates = 1

    def cpu_state_dict(self) -> Dict[str, torch.Tensor]:
        if self.shadow is None:
            raise RuntimeError("TailEMA shadow has not been initialized.")
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}


def average_state_dicts(state_dicts: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Compute exact arithmetic average of checkpoint state_dicts in float64 -> float32 (Model Soup)."""
    if not state_dicts:
        raise ValueError("state_dicts must be non-empty")
    n = float(len(state_dicts))
    keys = list(state_dicts[0].keys())
    out: Dict[str, torch.Tensor] = {}
    for k in keys:
        ref = state_dicts[0][k]
        if torch.is_floating_point(ref):
            acc = torch.zeros_like(ref, dtype=torch.float64, device="cpu")
            for sd in state_dicts:
                acc += sd[k].detach().to(device="cpu", dtype=torch.float64)
            out[k] = (acc / n).to(dtype=torch.float32)
        else:
            out[k] = ref.detach().cpu().clone()
    return out


def build_soup_checkpoint(ckpt_paths: Sequence[Path], out_path: Path) -> Dict[str, torch.Tensor]:
    """Load cooldown checkpoints on CPU, compute float32 soup_5 average, and save to out_path."""
    sds: List[Dict[str, torch.Tensor]] = []
    for p in ckpt_paths:
        try:
            sd = torch.load(p, map_location="cpu", weights_only=True)
        except TypeError:
            sd = torch.load(p, map_location="cpu")
        sds.append(sd)
    soup_sd = average_state_dicts(sds)
    torch.save(soup_sd, out_path)
    return soup_sd


def _move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    non_blocking = device.type == "cuda"
    return {k: v.to(device=device, non_blocking=non_blocking) for k, v in batch.items()}


def _build_tta_perm_tensors(
    feed_idx: torch.Tensor,
    cand_len: torch.Tensor,
    m_max: int,
    pass_idx: int,
    tta_seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic per-feed permutation and inverse permutation over valid candidates 0..m-1."""
    bsz = int(feed_idx.shape[0])
    perm_np = np.broadcast_to(np.arange(m_max, dtype=np.int64), (bsz, m_max)).copy()
    inv_np = perm_np.copy()

    fids = feed_idx.detach().cpu().numpy()
    lens = cand_len.detach().cpu().numpy()
    for b in range(bsz):
        m = int(lens[b])
        if m <= 1:
            continue
        seed_val = (int(tta_seed) * 1000003 + int(pass_idx) * 10007 + int(fids[b]) * 97) & 0xFFFFFFFFFFFFFFFF
        rng = np.random.default_rng(seed_val)
        p = rng.permutation(m)
        perm_np[b, :m] = p
        inv_p = np.empty(m, dtype=np.int64)
        inv_p[p] = np.arange(m, dtype=np.int64)
        inv_np[b, :m] = inv_p

    perm = torch.from_numpy(perm_np).to(device=device, non_blocking=(device.type == "cuda"))
    inv_perm = torch.from_numpy(inv_np).to(device=device, non_blocking=(device.type == "cuda"))
    return perm, inv_perm


@torch.no_grad()
def predict_batch_with_tta(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    tta_k: int = 1,
    tta_seed: int = 951,
    device: Optional[torch.device] = None,
    use_amp: bool = False,
) -> torch.Tensor:
    """Predict float32 relevance logits for a batch with K deterministic candidate permutations.

    STRICT INVARIANT: ``use_pos_tower=False`` is ALWAYS enforced so ``g_pos`` is never used on val/test.
    """
    if device is None:
        device = next(model.parameters()).device
    batch_dev = _move_batch_to_device(batch, device)

    cand_emb = batch_dev["cand_emb"]
    cand_emb_valid = batch_dev["cand_emb_valid"]
    cand_cat = batch_dev["cand_cat"]
    cand_f1_f5 = batch_dev["cand_f1_f5"]
    cand_valid = batch_dev["cand_valid"]
    user_emb = batch_dev["user_emb"]
    is_anon_user = batch_dev["is_anon_user"]
    hist_emb = batch_dev["hist_emb"]
    hist_emb_valid = batch_dev["hist_emb_valid"]
    hist_cat = batch_dev["hist_cat"]
    hist_et = batch_dev["hist_et"]
    hist_src = batch_dev["hist_src"]
    hist_age_pos = batch_dev["hist_age_pos"]
    hist_valid = batch_dev["hist_valid"]

    bsz, m_max = cand_valid.shape
    amp_dev = "cuda" if device.type == "cuda" else "cpu"
    k_runs = max(1, int(tta_k))
    acc_logits = torch.zeros((bsz, m_max), dtype=torch.float64, device=device)

    for pass_idx in range(k_runs):
        if pass_idx == 0:
            c_emb_in = cand_emb
            c_valid_emb_in = cand_emb_valid
            c_cat_in = cand_cat
            c_f15_in = cand_f1_f5
            inv_perm = None
        else:
            f_idx = batch.get("feed_idx", torch.arange(bsz, dtype=torch.int64))
            c_len = batch.get("cand_len", batch["cand_valid"].long().sum(dim=1))
            perm, inv_perm = _build_tta_perm_tensors(
                feed_idx=f_idx,
                cand_len=c_len,
                m_max=m_max,
                pass_idx=pass_idx,
                tta_seed=tta_seed,
                device=device,
            )
            perm_emb = perm.unsqueeze(-1).expand(-1, -1, cand_emb.shape[-1])
            perm_f15 = perm.unsqueeze(-1).expand(-1, -1, cand_f1_f5.shape[-1])
            c_emb_in = torch.gather(cand_emb, 1, perm_emb)
            c_valid_emb_in = torch.gather(cand_emb_valid, 1, perm)
            c_cat_in = torch.gather(cand_cat, 1, perm)
            c_f15_in = torch.gather(cand_f1_f5, 1, perm_f15)

        with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16, enabled=use_amp):
            out = model(
                cand_emb=c_emb_in,
                cand_emb_valid=c_valid_emb_in,
                cand_cat=c_cat_in,
                cand_f1_f5=c_f15_in,
                cand_valid=cand_valid,
                user_emb=user_emb,
                is_anon_user=is_anon_user,
                hist_emb=hist_emb,
                hist_emb_valid=hist_emb_valid,
                hist_cat=hist_cat,
                hist_et=hist_et,
                hist_src=hist_src,
                hist_age_pos=hist_age_pos,
                hist_valid=hist_valid,
                cand_pos=None,
                use_pos_tower=False,
            )
        logits_f32 = out["logits"].float()
        if inv_perm is not None:
            logits_f32 = torch.gather(logits_f32, 1, inv_perm)
        acc_logits += logits_f32.to(dtype=torch.float64)

    avg_logits = (acc_logits / float(k_runs)).to(dtype=torch.float32)
    avg_logits = avg_logits * cand_valid.float()
    return avg_logits


@torch.no_grad()
def predict_split(
    model: nn.Module,
    dataset: AvitoMemmapFeedDataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    use_amp: bool,
    rank: int,
    world_size: int,
    tta_k: int = 1,
    tta_seed: int = 951,
) -> np.ndarray:
    """Run distributed length-bucketed inference over an entire split and return flat float32 predictions."""
    model.eval()
    sampler = InferenceLengthBucketedBatchSampler(
        lengths=dataset.feed_lens,
        batch_size=batch_size,
        num_replicas=world_size,
        rank=rank,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_feeds,
        pin_memory=(device.type == "cuda"),
    )

    pred_buf = torch.zeros((dataset.n_cand_rows,), dtype=torch.float32, device=device)
    seen_feeds = torch.zeros((dataset.n_feeds,), dtype=torch.int32, device=device)

    for batch in loader:
        logits = predict_batch_with_tta(
            model=model,
            batch=batch,
            tta_k=tta_k,
            tta_seed=tta_seed,
            device=device,
            use_amp=use_amp,
        )
        fids = batch["feed_idx"].tolist()
        starts = batch["cand_start"].tolist()
        lens = batch["cand_len"].tolist()
        for b, (f, cs, m) in enumerate(zip(fids, starts, lens)):
            if m > 0:
                pred_buf[cs : cs + m] = logits[b, :m]
            seen_feeds[f] += 1

    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(pred_buf, op=dist.ReduceOp.SUM)
        dist.all_reduce(seen_feeds, op=dist.ReduceOp.SUM)

    seen_cpu = seen_feeds.cpu().numpy()
    if not np.all(seen_cpu == 1):
        bad = int(np.sum(seen_cpu != 1))
        raise RuntimeError(f"Inference coverage mismatch on {dataset.split}: {bad} feeds had count != 1")

    preds = pred_buf.cpu().numpy().astype(np.float32, copy=False)
    if not np.all(np.isfinite(preds)):
        raise RuntimeError(f"Non-finite predictions detected on {dataset.split}!")
    return preds


def _load_state_dict_into_model(model: nn.Module, path: Path) -> None:
    try:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        sd = torch.load(path, map_location="cpu")
    model.load_state_dict(sd, strict=True)


def _format_report_summary(name: str, report: Dict[str, object]) -> str:
    sl = report["slices"]
    w1 = sl["W1"]["mean"]
    nw4 = sl["not_W4"]["mean"]
    w4 = sl["W4"]["mean"]
    w4c = sl["W4_clean"]["mean"]
    m150 = sl["M_gt_150"]["mean"]
    ties = report["n_ties_float32"]
    return (
        f"[{name}] W1={w1:.6f} | not_W4={nw4:.6f} | W4={w4:.6f} | "
        f"W4_clean={w4c:.6f} | M>150={m150:.6f} | ties_fp32={ties}"
    )


def write_markdown_log(
    log_path: Path,
    args: argparse.Namespace,
    n_params: int,
    variant_reports: Dict[str, Dict[str, object]],
    best_variant: str,
    test_ties: Dict[str, int],
    elapsed_sec: float,
    periodic_history: List[Dict[str, object]],
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        "# Wave 1 · Track B (`tB_e2e_trans`) Experiment Log",
        "",
        f"- **Model:** `E2ESetRankTransformer` (`d_model={args.d_model}`, `n_heads={args.n_heads}`, `d_ff={args.d_ff}`, "
        f"`hist={args.n_hist_layers}`, `cross={args.n_cross_layers}`, `setrank={args.n_setrank_layers}`)",
        f"- **Parameters:** `{n_params:,}` ({n_params / 1e6:.2f}M)",
        f"- **Seed:** `{args.seed}` | **Epochs:** `{args.epochs}` | **LR:** `{args.lr}` | "
        f"**WD (main/pos):** `{args.weight_decay}/{args.pos_weight_decay}` | **TTA K:** `{args.tta_k}`",
        f"- **Pretrained History Encoder:** `{args.pretrained_hist_path or 'None (from scratch)'}`",
        f"- **Late Val Lock:** `late_labels_used = False` (`cand_target_early_only.npy` strictly)",
        f"- **Best Variant:** **`{best_variant}`** | **Test float32 ties:** `{test_ties['n_ties_float32']}` | "
        f"**Total Wall Time:** `{elapsed_sec:.1f}s`",
        "",
        "## Early Val Results (`7,543` early feeds)",
        "",
        "| Variant | W1 | not_W4 | W4 | W4_clean | M > 150 | D36 F0..F4 mean | Ties fp32 |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for name, rep in variant_reports.items():
        sl = rep["slices"]
        d36 = rep["d36_folds"]
        d36_str = " / ".join(f"{d36[f'fold_{k}']['mean']:.4f}" for k in range(5))
        mark = " **BEST**" if name == best_variant else ""
        lines.append(
            f"| `{name}`{mark} | {sl['W1']['mean']:.6f} | {sl['not_W4']['mean']:.6f} | "
            f"{sl['W4']['mean']:.6f} | {sl['W4_clean']['mean']:.6f} | {sl['M_gt_150']['mean']:.6f} | "
            f"{d36_str} | {rep['n_ties_float32']} |"
        )

    if periodic_history:
        lines.extend(["", "## Periodic Training Validation Curve", "", "| Step | Epoch | Train Loss | W1 NDCG | Ties fp32 |", "|---:|---:|---:|---:|---:|"])
        for h in periodic_history:
            lines.append(
                f"| {h['step']} | {h['epoch']} | {h['train_loss']:.5f} | {h['w1_ndcg']:.6f} | {h['n_ties_float32']} |"
            )

    lines.append("")
    log_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave 1 · Track B (tB_e2e_trans) End-to-End SetRank Transformer")
    p.add_argument("--data-dir", type=str, default="data/memmap")
    p.add_argument("--out-dir", type=str, default="data/tB")
    p.add_argument("--log-path", type=str, default="docs/logs/tB_log.md")
    p.add_argument("--save-tag", type=str, default="s951")
    p.add_argument("--pretrained-hist-path", type=str, default=None, help="Wave 2: Track E pretrained TransformerHistoryEncoder path")
    p.add_argument("--freeze-hist-steps", type=int, default=0, help="Optional initial optimizer steps to freeze hist_encoder")

    # Smoke test & data limits
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--max-train-feeds", type=int, default=0)
    p.add_argument("--max-val-feeds", type=int, default=0)
    p.add_argument("--max-test-feeds", type=int, default=0)

    # Architecture (defaults: ~97.86M params)
    p.add_argument("--d-model", type=int, default=768)
    p.add_argument("--n-heads", type=int, default=12)
    p.add_argument("--d-ff", type=int, default=2048)
    p.add_argument("--n-hist-layers", type=int, default=4)
    p.add_argument("--n-cross-layers", type=int, default=3)
    p.add_argument("--n-setrank-layers", type=int, default=6)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--pos-dropout", type=float, default=0.4)

    # Optimization, WSD, Tail-EMA, Loss & TTA
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--pos-weight-decay", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--cooldown-frac", type=float, default=0.20)
    p.add_argument("--cooldown-type", type=str, default="cosine", choices=["cosine", "linear"])
    p.add_argument("--min-lr-ratio", type=float, default=0.02)
    p.add_argument("--ema-decay", type=float, default=0.9998)
    p.add_argument("--ema-tail-frac", type=float, default=0.30)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--h1-weight", type=float, default=0.5)
    p.add_argument("--h1-top-k", type=int, default=10)
    p.add_argument("--tta-k", type=int, default=6)
    p.add_argument("--eval-every-steps", type=int, default=2000)
    p.add_argument("--log-every-steps", type=int, default=50)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=951)
    p.add_argument("--no-bf16", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    t_start = time.time()
    args = parse_args(argv)

    if args.smoke_test:
        if args.max_train_feeds <= 0:
            args.max_train_feeds = 512
        args.epochs = min(args.epochs, 1)
        args.tta_k = min(args.tta_k, 2)
        args.log_every_steps = 1

    rank, local_rank, world_size, device = init_distributed()
    is_main = rank == 0
    seed_everything(args.seed + rank)

    use_amp = (device.type == "cuda") and (not args.no_bf16)
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    if is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    ddp_barrier(world_size)

    # Verify early-only val lock BEFORE doing any work
    val_meta = load_val_meta(args.data_dir, max_val_feeds=args.max_val_feeds)
    if is_main:
        print(
            f"[tB] Initialized rank={rank}/{world_size} device={device} bf16={use_amp} "
            f"| val_early_feeds={int(val_meta.early_mask.sum())} (late_labels_locked=True)",
            flush=True,
        )

    train_ds = AvitoMemmapFeedDataset(args.data_dir, split="train", max_feeds=args.max_train_feeds)
    val_ds = AvitoMemmapFeedDataset(args.data_dir, split="val", max_feeds=args.max_val_feeds)
    test_ds = AvitoMemmapFeedDataset(args.data_dir, split="test", max_feeds=args.max_test_feeds)

    train_sampler = LengthBucketedDistributedBatchSampler(
        lengths=train_ds.feed_lens,
        batch_size=args.batch_size,
        num_replicas=world_size,
        rank=rank,
        seed=args.seed,
        drop_last=(world_size > 1),
    )

    raw_model = E2ESetRankTransformer(
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        n_hist_layers=args.n_hist_layers,
        n_cross_layers=args.n_cross_layers,
        n_setrank_layers=args.n_setrank_layers,
        dropout=args.dropout,
        pos_dropout=args.pos_dropout,
    )
    if args.pretrained_hist_path:
        load_pretrained_hist_encoder(raw_model, args.pretrained_hist_path)
        if is_main:
            print(f"[tB] Loaded pretrained TransformerHistoryEncoder (strict=True) from {args.pretrained_hist_path}", flush=True)

    n_params = count_parameters(raw_model)
    if is_main:
        hist_params = count_parameters(raw_model.hist_encoder)
        print(
            f"[tB] Model params: total={n_params:,} ({n_params / 1e6:.2f}M) | "
            f"hist_encoder={hist_params:,} ({hist_params / 1e6:.2f}M)",
            flush=True,
        )

    raw_model.to(device)
    if world_size > 1:
        model: nn.Module = DDP(
            raw_model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )
    else:
        model = raw_model

    optimizer = build_optimizer(
        raw_model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        pos_weight_decay=args.pos_weight_decay,
    )

    criterion = ListSoftmaxH1Loss(
        label_smoothing=args.label_smoothing,
        h1_weight=args.h1_weight,
        h1_top_k=args.h1_top_k,
    )

    batches_per_epoch = len(train_sampler)
    grad_accum = max(1, int(args.grad_accum))
    steps_per_epoch = max(1, int(math.ceil(batches_per_epoch / float(grad_accum))))
    total_steps = max(1, steps_per_epoch * int(args.epochs))

    ema_start_step = int(round(total_steps * (1.0 - args.ema_tail_frac)))
    ema = TailEMA(decay=args.ema_decay, start_step=ema_start_step) if is_main else None
    cd_steps = compute_cooldown_checkpoint_steps(
        total_steps=total_steps,
        warmup_frac=args.warmup_frac,
        cooldown_frac=args.cooldown_frac,
        n_ckpts=5,
    )
    cd_saved_paths: List[Path] = []
    cd_ptr = 0

    if is_main:
        print(
            f"[tB] Train feeds={len(train_ds):,} | batches/epoch={batches_per_epoch:,} | "
            f"total_opt_steps={total_steps:,} | ema_start={ema_start_step:,} | cd_steps={cd_steps}",
            flush=True,
        )

    amp_dev = "cuda" if device.type == "cuda" else "cpu"
    opt_step = 0
    periodic_history: List[Dict[str, object]] = []
    running_loss = 0.0
    running_list = 0.0
    running_h1 = 0.0
    running_cnt = 0
    last_logged_loss = float("nan")
    t_log = time.time()

    for epoch in range(int(args.epochs)):
        train_sampler.set_epoch(epoch)
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            num_workers=args.num_workers,
            collate_fn=collate_feeds,
            pin_memory=(device.type == "cuda"),
            persistent_workers=False,
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)

        for b_idx, batch in enumerate(train_loader):
            is_accum_boundary = ((b_idx + 1) % grad_accum == 0) or ((b_idx + 1) == batches_per_epoch)
            batch_dev = _move_batch_to_device(batch, device)

            sync_ctx = (
                model.no_sync()
                if (isinstance(model, DDP) and not is_accum_boundary)
                else _NullContext()
            )
            with sync_ctx:
                with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16, enabled=use_amp):
                    out = model(
                        cand_emb=batch_dev["cand_emb"],
                        cand_emb_valid=batch_dev["cand_emb_valid"],
                        cand_cat=batch_dev["cand_cat"],
                        cand_f1_f5=batch_dev["cand_f1_f5"],
                        cand_valid=batch_dev["cand_valid"],
                        user_emb=batch_dev["user_emb"],
                        is_anon_user=batch_dev["is_anon_user"],
                        hist_emb=batch_dev["hist_emb"],
                        hist_emb_valid=batch_dev["hist_emb_valid"],
                        hist_cat=batch_dev["hist_cat"],
                        hist_et=batch_dev["hist_et"],
                        hist_src=batch_dev["hist_src"],
                        hist_age_pos=batch_dev["hist_age_pos"],
                        hist_valid=batch_dev["hist_valid"],
                        cand_pos=batch_dev["cand_pos"],
                        use_pos_tower=True,
                    )
                loss, loss_metrics = criterion(
                    logits=out["logits"],
                    f_rel=out["f_rel"],
                    targets=batch_dev["cand_target"],
                    cand_valid=batch_dev["cand_valid"],
                    g_pos=out["g_pos"],
                    cand_pos=batch_dev["cand_pos"],
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite loss detected at epoch={epoch} step={opt_step} rank={rank}: {loss.item()}"
                    )
                (loss / float(grad_accum)).backward()

            running_loss += float(loss_metrics["loss_total"].item())
            running_list += float(loss_metrics["loss_list"].item())
            running_h1 += float(loss_metrics["loss_h1"].item())
            running_cnt += 1

            if is_accum_boundary:
                lr_mult = wsd_lr_multiplier(
                    step=opt_step,
                    total_steps=total_steps,
                    warmup_frac=args.warmup_frac,
                    cooldown_frac=args.cooldown_frac,
                    min_lr_ratio=args.min_lr_ratio,
                    cooldown_type=args.cooldown_type,
                )
                cur_lr = args.lr * lr_mult
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                if args.freeze_hist_steps > 0 and opt_step < args.freeze_hist_steps:
                    # DDP-safe warm-start freeze: clear grads so AdamW skips hist_encoder completely.
                    for p in raw_model.hist_encoder.parameters():
                        p.grad = None

                if args.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if args.freeze_hist_steps > 0 and opt_step == args.freeze_hist_steps and is_main:
                    print(f"[tB] Unfroze hist_encoder at opt_step={opt_step}", flush=True)

                if is_main and ema is not None:
                    ema.update(raw_model, opt_step)

                # Save 5 evenly-spaced cooldown checkpoints on rank 0
                if is_main:
                    while cd_ptr < len(cd_steps) and opt_step >= cd_steps[cd_ptr]:
                        cd_idx = cd_ptr + 1
                        cd_path = ckpt_dir / f"ckpt_cd_{cd_idx}.pt"
                        cpu_sd = {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}
                        torch.save(cpu_sd, cd_path)
                        cd_saved_paths.append(cd_path)
                        print(f"[tB] Saved cooldown checkpoint {cd_idx}/5 at step={opt_step} -> {cd_path}", flush=True)
                        cd_ptr += 1

                if is_main and (opt_step % args.log_every_steps == 0 or opt_step == total_steps):
                    avg_l = running_loss / max(1, running_cnt)
                    avg_ls = running_list / max(1, running_cnt)
                    avg_h1 = running_h1 / max(1, running_cnt)
                    last_logged_loss = avg_l
                    dt = time.time() - t_log
                    print(
                        f"[tB] ep={epoch + 1}/{args.epochs} step={opt_step}/{total_steps} "
                        f"lr={cur_lr:.2e} loss={avg_l:.4f} (list={avg_ls:.4f}, h1={avg_h1:.4f}) "
                        f"dt={dt:.1f}s",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_list = 0.0
                    running_h1 = 0.0
                    running_cnt = 0
                    t_log = time.time()

                # Periodic early-val check
                if args.eval_every_steps > 0 and (opt_step % args.eval_every_steps == 0) and opt_step < total_steps:
                    val_preds = predict_split(
                        model=raw_model,
                        dataset=val_ds,
                        batch_size=args.eval_batch_size,
                        num_workers=args.num_workers,
                        device=device,
                        use_amp=use_amp,
                        rank=rank,
                        world_size=world_size,
                        tta_k=1,
                        tta_seed=args.seed,
                    )
                    if is_main:
                        rep = evaluate_predictions(val_preds, val_meta)
                        print(f"[tB] Periodic eval @ step={opt_step}: {_format_report_summary('val', rep)}", flush=True)
                        cur_train_loss = (
                            running_loss / max(1, running_cnt) if running_cnt > 0 else last_logged_loss
                        )
                        periodic_history.append(
                            {
                                "step": opt_step,
                                "epoch": epoch + 1,
                                "train_loss": cur_train_loss,
                                "w1_ndcg": rep["slices"]["W1"]["mean"],
                                "n_ties_float32": rep["n_ties_float32"],
                            }
                        )
                    model.train()

    # Save last, ema, and soup_5 checkpoints on rank 0
    ckpt_last_path = ckpt_dir / "ckpt_last.pt"
    ckpt_ema_path = ckpt_dir / "ckpt_ema.pt"
    ckpt_soup_path = ckpt_dir / "ckpt_soup_5.pt"

    if is_main:
        last_sd = {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}
        torch.save(last_sd, ckpt_last_path)

        assert ema is not None
        ema.ensure_initialized(raw_model)
        torch.save(ema.cpu_state_dict(), ckpt_ema_path)

        # Ensure all 5 cooldown checkpoints exist even in degenerate 1-step runs
        while cd_ptr < 5:
            cd_idx = cd_ptr + 1
            cd_path = ckpt_dir / f"ckpt_cd_{cd_idx}.pt"
            torch.save(last_sd, cd_path)
            cd_saved_paths.append(cd_path)
            cd_ptr += 1

        build_soup_checkpoint(cd_saved_paths[:5], ckpt_soup_path)
        print(
            f"[tB] Built soup_5 from {len(cd_saved_paths[:5])} cooldown checkpoints -> {ckpt_soup_path}",
            flush=True,
        )

    ddp_barrier(world_size)

    # ---- Evaluate last, ema, soup_5, soup_5_tta (+ ema_tta if ema > soup_5) on early val ----
    eval_specs: List[Tuple[str, Path, int]] = [
        ("last", ckpt_last_path, 1),
        ("ema", ckpt_ema_path, 1),
        ("soup_5", ckpt_soup_path, 1),
        ("soup_5_tta", ckpt_soup_path, args.tta_k),
    ]

    variant_preds: Dict[str, np.ndarray] = {}
    variant_reports: Dict[str, Dict[str, object]] = {}
    variant_ckpt_and_tta: Dict[str, Tuple[Path, int]] = {}

    for v_name, ckpt_path, tta_k in eval_specs:
        _load_state_dict_into_model(raw_model, ckpt_path)
        preds = predict_split(
            model=raw_model,
            dataset=val_ds,
            batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
            device=device,
            use_amp=use_amp,
            rank=rank,
            world_size=world_size,
            tta_k=tta_k,
            tta_seed=args.seed,
        )
        variant_ckpt_and_tta[v_name] = (ckpt_path, tta_k)
        if is_main:
            rep = evaluate_predictions(preds, val_meta)
            variant_preds[v_name] = preds
            variant_reports[v_name] = rep
            print(f"[tB] {_format_report_summary(v_name, rep)}", flush=True)

    # Also evaluate ema_tta if ema outperformed soup_5 (broadcast decision across all ranks!)
    run_ema_tta_flag = torch.zeros((1,), dtype=torch.int32, device=device)
    if is_main:
        ema_w1 = float(variant_reports["ema"]["slices"]["W1"]["mean"])
        soup_w1 = float(variant_reports["soup_5"]["slices"]["W1"]["mean"])
        if args.tta_k > 1 and ema_w1 > soup_w1:
            run_ema_tta_flag[0] = 1
    if world_size > 1 and dist.is_initialized():
        dist.broadcast(run_ema_tta_flag, src=0)

    if int(run_ema_tta_flag.item()) == 1:
        _load_state_dict_into_model(raw_model, ckpt_ema_path)
        preds = predict_split(
            model=raw_model,
            dataset=val_ds,
            batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
            device=device,
            use_amp=use_amp,
            rank=rank,
            world_size=world_size,
            tta_k=args.tta_k,
            tta_seed=args.seed,
        )
        variant_ckpt_and_tta["ema_tta"] = (ckpt_ema_path, args.tta_k)
        if is_main:
            rep = evaluate_predictions(preds, val_meta)
            variant_preds["ema_tta"] = preds
            variant_reports["ema_tta"] = rep
            print(f"[tB] {_format_report_summary('ema_tta', rep)}", flush=True)

    # Broadcast best variant index so every rank runs test inference with the exact winner!
    variant_names = list(variant_ckpt_and_tta.keys())
    best_idx_tensor = torch.zeros((1,), dtype=torch.int64, device=device)
    if is_main:
        best_name = max(variant_names, key=lambda n: float(variant_reports[n]["slices"]["W1"]["mean"]))
        best_idx_tensor[0] = variant_names.index(best_name)
    if world_size > 1 and dist.is_initialized():
        dist.broadcast(best_idx_tensor, src=0)

    best_variant = variant_names[int(best_idx_tensor.item())]
    best_ckpt_path, best_tta_k = variant_ckpt_and_tta[best_variant]

    if is_main:
        print(
            f"[tB] Selected best variant: {best_variant} "
            f"(ckpt={best_ckpt_path.name}, tta_k={best_tta_k}) -> running test inference...",
            flush=True,
        )

    _load_state_dict_into_model(raw_model, best_ckpt_path)
    test_preds = predict_split(
        model=raw_model,
        dataset=test_ds,
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        device=device,
        use_amp=use_amp,
        rank=rank,
        world_size=world_size,
        tta_k=best_tta_k,
        tta_seed=args.seed,
    )

    if is_main:
        best_val_preds = variant_preds[best_variant].astype(np.float32, copy=False)
        test_preds_f32 = test_preds.astype(np.float32, copy=False)

        val_pred_path = out_dir / f"val_pred_{args.save_tag}.npy"
        test_pred_path = out_dir / f"test_pred_{args.save_tag}.npy"
        np.save(val_pred_path, best_val_preds)
        np.save(test_pred_path, test_preds_f32)

        test_ties = count_float32_ties(test_preds_f32, test_ds.feed_indptr)
        elapsed_sec = time.time() - t_start

        full_report = {
            "track": "tB_e2e_trans",
            "best_variant": best_variant,
            "best_ckpt": str(best_ckpt_path),
            "best_tta_k": best_tta_k,
            "n_params": n_params,
            "val_pred_path": str(val_pred_path),
            "test_pred_path": str(test_pred_path),
            "val_pred_shape": list(best_val_preds.shape),
            "test_pred_shape": list(test_preds_f32.shape),
            "test_ties": test_ties,
            "elapsed_sec": round(elapsed_sec, 2),
            "args": vars(args),
            "variants": variant_reports,
            "periodic_eval": periodic_history,
        }
        report_path = out_dir / "eval_report.json"
        save_report(full_report, str(report_path))

        write_markdown_log(
            log_path=Path(args.log_path),
            args=args,
            n_params=n_params,
            variant_reports=variant_reports,
            best_variant=best_variant,
            test_ties=test_ties,
            elapsed_sec=elapsed_sec,
            periodic_history=periodic_history,
        )
        print(
            f"[tB] Saved {val_pred_path} {best_val_preds.shape}, {test_pred_path} {test_preds_f32.shape}, "
            f"{report_path}, {args.log_path} | elapsed={elapsed_sec:.1f}s",
            flush=True,
        )
        print("CHAIN_DONE", flush=True)

    cleanup_distributed(world_size)


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        return None


if __name__ == "__main__":
    main()
