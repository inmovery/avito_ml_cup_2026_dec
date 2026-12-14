"""Track C (`tC_hstu_ranker`) Training, DDP, Model Soups (`soup_5`), Permutation TTA & Eval.

Features:
- PyTorch DDP (`torchrun` or single-GPU/CPU), native `bf16` autocast + `fp32` DCNv2/logits/loss.
- Length-bucketed DDP batch sampler (`M in [5, 300]`, `H in [0, 256]`).
- `AdamW` + WSD (Warmup-Stable-Decay) schedule + cosine temperature annealing `tau: 1.0 -> 0.25`.
- `TailEMA` (`decay=0.9998`, starting at 50% of training steps).
- Saves 5 evenly-spaced cooldown checkpoints + `last` + `ema` in `data/tC/checkpoints/`.
- Assembles `soup_5` in `float32` (averaged in `float64`), runs Permutation TTA (`K=6`) in `float32`.
- Evaluates `last`, `ema`, `soup_5`, `soup_5_tta` via `src/eval_ndcg.py` strictly on early
  `7,543` val feeds (`late_labels_used = False`), writes `data/tC/val_pred_s951.npy`,
  `data/tC/test_pred_s951.npy`, `data/tC/eval_report.json`, `docs/logs/tC_log.md`, and prints `CHAIN_DONE`.
- Supports `--pretrained-hist-path` for Wave 2 (`strict=True` loading of `data/tE/pretrained_hist_hstu.pt`).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

try:
    from src.eval_ndcg import (
        ValMeta,
        assert_early_only,
        count_float32_ties,
        evaluate_predictions,
        save_report,
    )
    from src.tC_hstu_ranker.dataset import (
        AvitoMemmapDataset,
        LengthBucketedDDPBatchSampler,
        collate_feeds,
        load_val_meta,
    )
    from src.tC_hstu_ranker.history_encoder import load_pretrained_hstu_weights
    from src.tC_hstu_ranker.model import ApproxNDCGLoss, HSTUDCNSetRanker, get_tau
except ImportError:
    from eval_ndcg import (
        ValMeta,
        assert_early_only,
        count_float32_ties,
        evaluate_predictions,
        save_report,
    )
    from dataset import (
        AvitoMemmapDataset,
        LengthBucketedDDPBatchSampler,
        collate_feeds,
        load_val_meta,
    )
    from history_encoder import load_pretrained_hstu_weights
    from model import ApproxNDCGLoss, HSTUDCNSetRanker, get_tau


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def init_distributed() -> Tuple[bool, int, int, int, torch.device]:
    """Initialize DDP if launched via `torchrun`, otherwise run single-process."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
        return True, rank, world_size, local_rank, device

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return False, 0, 1, 0, device


def build_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    betas: Tuple[float, float] = (0.9, 0.95),
) -> torch.optim.Optimizer:
    """Create `AdamW` with proper weight-decay exclusion for norms, biases, and embeddings."""
    decay_params: List[torch.nn.Parameter] = []
    no_decay_params: List[torch.nn.Parameter] = []

    no_decay_module_types = (torch.nn.Embedding, torch.nn.LayerNorm)
    no_decay_param_ids = set()
    for mod in model.modules():
        if isinstance(mod, no_decay_module_types):
            for p in mod.parameters(recurse=False):
                no_decay_param_ids.add(id(p))

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in no_decay_param_ids or p.ndim < 2 or name.endswith(".bias") or "null_hist_token" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    kwargs: Dict[str, object] = {"lr": float(lr), "betas": betas, "eps": 1e-8}
    if torch.cuda.is_available():
        try:
            return torch.optim.AdamW(groups, fused=True, **kwargs)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(groups, **kwargs)


def compute_wsd_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    min_lr_ratio: float,
    warmup_steps: int,
    stable_end: int,
) -> float:
    """Warmup-Stable-Decay (cosine cooldown) learning rate schedule."""
    if total_steps <= 1:
        return float(base_lr)
    if step < warmup_steps:
        return float(base_lr * float(step + 1) / float(max(1, warmup_steps)))
    if step < stable_end:
        return float(base_lr)
    cooldown_len = max(1, total_steps - stable_end)
    progress = min(1.0, max(0.0, float(step - stable_end + 1) / float(cooldown_len)))
    factor = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
    return float(base_lr * factor)


def compute_cooldown_checkpoint_steps(
    stable_end: int,
    total_steps: int,
    n_ckpts: int = 5,
) -> List[int]:
    """Return `n_ckpts` evenly-spaced 0-indexed optimizer steps across cooldown `[stable_end, total_steps-1]`."""
    if total_steps <= 0 or n_ckpts <= 0:
        return []
    start = min(max(0, stable_end), total_steps - 1)
    end = total_steps - 1
    if start == end:
        return [end for _ in range(n_ckpts)]
    steps = [
        min(end, max(start, int(round(start + (end - start) * float(i + 1) / float(n_ckpts)))))
        for i in range(n_ckpts)
    ]
    steps[-1] = end
    return steps


class TailEMA:
    """Tail Exponential Moving Average (`decay=0.9998`) activated at `start_step`."""

    def __init__(self, decay: float = 0.9998, start_step: int = 0) -> None:
        self.decay = float(decay)
        self.start_step = int(max(0, start_step))
        self.initialized = False
        self.shadow: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int) -> None:
        if step < self.start_step:
            return
        if not self.initialized:
            self.shadow = {
                k: v.detach().to(torch.float32).clone()
                for k, v in model.state_dict().items()
            }
            self.initialized = True
            return
        d = self.decay
        one_minus_d = 1.0 - d
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].mul_(d).add_(v.detach().to(torch.float32), alpha=one_minus_d)
            else:
                self.shadow[k].copy_(v.detach())

    def cpu_state_dict(self, fallback_model: torch.nn.Module) -> Dict[str, torch.Tensor]:
        if not self.initialized:
            return {k: v.detach().cpu().to(torch.float32) if v.is_floating_point() else v.detach().cpu()
                    for k, v in fallback_model.state_dict().items()}
        return {k: v.detach().cpu() for k, v in self.shadow.items()}


def save_cpu_state_dict(model: torch.nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {
        k: (v.detach().cpu().to(torch.float32) if v.is_floating_point() else v.detach().cpu())
        for k, v in model.state_dict().items()
    }
    torch.save(sd, str(path))


def _load_state_dict_cpu(path: Path) -> Dict[str, torch.Tensor]:
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def build_model_soup(
    ckpt_paths: List[Path],
    out_path: Optional[Path] = None,
) -> Dict[str, torch.Tensor]:
    """Assemble uniform Model Soup (`soup_5`) in `float32` (accumulated in `float64`)."""
    if not ckpt_paths:
        raise ValueError("ckpt_paths must be non-empty.")

    acc: Dict[str, torch.Tensor] = {}
    n = len(ckpt_paths)
    for idx, p in enumerate(ckpt_paths):
        sd = _load_state_dict_cpu(p)
        if idx == 0:
            for k, v in sd.items():
                if v.is_floating_point():
                    acc[k] = v.to(torch.float64)
                else:
                    acc[k] = v.clone()
        else:
            for k, v in sd.items():
                if v.is_floating_point():
                    acc[k].add_(v.to(torch.float64))

    soup: Dict[str, torch.Tensor] = {}
    for k, v in acc.items():
        if v.is_floating_point():
            soup[k] = (v / float(n)).to(torch.float32)
        else:
            soup[k] = v

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(soup, str(out_path))
    return soup


def _move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    non_blocking = device.type == "cuda"
    return {k: v.to(device, non_blocking=non_blocking) for k, v in batch.items()}


def _build_tta_permutation(
    cand_len: torch.Tensor,
    feed_idx: torch.Tensor,
    m_max: int,
    k: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Deterministic per-(feed_idx, k) permutation over valid candidate slots `[0..M_b-1]`."""
    bsz = int(cand_len.size(0))
    perm_np = np.broadcast_to(np.arange(m_max, dtype=np.int64), (bsz, m_max)).copy()
    if k == 0:
        return torch.from_numpy(perm_np).to(device)

    clens = cand_len.detach().cpu().numpy()
    fids = feed_idx.detach().cpu().numpy()
    for b in range(bsz):
        m = int(clens[b])
        if m > 1:
            # Deterministic seed invariant to batching and DDP world_size
            rng_seed = (int(seed) * 1_000_003 + int(fids[b]) * 97 + int(k) * 7_919) & 0xFFFFFFFFFFFFFFFF
            rng = np.random.default_rng(rng_seed)
            perm_np[b, :m] = rng.permutation(m)
    return torch.from_numpy(perm_np).to(device)


@torch.inference_mode()
def predict_batch_with_tta(
    model: HSTUDCNSetRanker,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    tta_k: int = 6,
    seed: int = 951,
    use_bf16: bool = True,
) -> torch.Tensor:
    """Run Permutation TTA (`K` candidate permutations) with `use_pos_tower=False` and `fp32` averaging.

    Encodes history ONCE per batch (exact invariance to candidate order) and averages un-permuted
    `float32` logits in `float64` across all `K` permutations.
    """
    model.eval()
    b_dev = _move_batch_to_device(batch, device)
    bsz, m_max = b_dev["cand_valid"].shape
    amp_enabled = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        hist_cache = model.encode_history(
            hist_emb=b_dev["hist_emb"],
            hist_emb_valid=b_dev["hist_emb_valid"],
            hist_cat=b_dev["hist_cat"],
            hist_et=b_dev["hist_et"],
            hist_src=b_dev["hist_src"],
            hist_age_pos=b_dev["hist_age_pos"],
            hist_valid=b_dev["hist_valid"],
        )

    acc_logits = torch.zeros((bsz, m_max), dtype=torch.float64, device=device)
    k_runs = max(1, int(tta_k))

    for k in range(k_runs):
        if k == 0:
            c_emb = b_dev["cand_emb"]
            c_emb_valid = b_dev["cand_emb_valid"]
            c_cat = b_dev["cand_cat"]
            c_f15 = b_dev["cand_f1_f5"]
            c_valid = b_dev["cand_valid"]
            perm = None
        else:
            perm = _build_tta_permutation(
                cand_len=batch["cand_len"],
                feed_idx=batch["feed_idx"],
                m_max=m_max,
                k=k,
                seed=seed,
                device=device,
            )
            perm_emb = perm.unsqueeze(-1).expand(-1, -1, b_dev["cand_emb"].size(-1))
            perm_f15 = perm.unsqueeze(-1).expand(-1, -1, 5)
            c_emb = torch.gather(b_dev["cand_emb"], 1, perm_emb)
            c_emb_valid = torch.gather(b_dev["cand_emb_valid"], 1, perm)
            c_cat = torch.gather(b_dev["cand_cat"], 1, perm)
            c_f15 = torch.gather(b_dev["cand_f1_f5"], 1, perm_f15)
            c_valid = torch.gather(b_dev["cand_valid"], 1, perm)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            logits_k = model.score_candidates(
                cand_emb=c_emb,
                cand_emb_valid=c_emb_valid,
                cand_cat=c_cat,
                cand_f1_f5=c_f15,
                cand_valid=c_valid,
                user_emb=b_dev["user_emb"],
                is_anon_user=b_dev["is_anon_user"],
                hist_cache=hist_cache,
                cand_pos=None,
                use_pos_tower=False,
            )  # strictly float32

        if perm is not None:
            unperm = torch.empty_like(logits_k)
            unperm.scatter_(1, perm, logits_k)
            logits_k = unperm

        acc_logits.add_(logits_k.to(torch.float64))

    avg_logits = (acc_logits / float(k_runs)).to(torch.float32)
    avg_logits = avg_logits * b_dev["cand_valid"].to(torch.float32)
    return avg_logits


@torch.inference_mode()
def predict_split(
    model: HSTUDCNSetRanker,
    dataset: AvitoMemmapDataset,
    batch_size: int,
    device: torch.device,
    rank: int = 0,
    world_size: int = 1,
    num_workers: int = 4,
    tta_k: int = 1,
    seed: int = 951,
    use_bf16: bool = True,
) -> np.ndarray:
    """Predict flat `float32` scores for all candidates in `dataset` (DDP-parallelized)."""
    sampler = LengthBucketedDDPBatchSampler(
        feed_lens=dataset.feed_lens,
        hist_lens=dataset.hist_lens,
        batch_size=batch_size,
        rank=rank,
        world_size=world_size,
        seed=seed,
        shuffle=False,
        drop_last=False,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_feeds,
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
    )

    out_indptr = np.zeros(len(dataset) + 1, dtype=np.int64)
    np.cumsum(dataset.feed_lens, out=out_indptr[1:])
    n_total_cands = int(out_indptr[-1])
    feed_to_slot = np.full(dataset.total_split_feeds, -1, dtype=np.int64)
    feed_to_slot[dataset.feed_indices] = np.arange(len(dataset), dtype=np.int64)

    preds_local = np.zeros(n_total_cands, dtype=np.float32)
    covered_local = np.zeros(len(dataset), dtype=np.int8)

    model.eval()
    for batch in loader:
        logits = predict_batch_with_tta(
            model=model,
            batch=batch,
            device=device,
            tta_k=tta_k,
            seed=seed,
            use_bf16=use_bf16,
        ).cpu().numpy()

        fids = batch["feed_idx"].numpy()
        clens = batch["cand_len"].numpy()
        for b in range(len(fids)):
            slot = int(feed_to_slot[int(fids[b])])
            m = int(clens[b])
            s = int(out_indptr[slot])
            preds_local[s : s + m] = logits[b, :m]
            covered_local[slot] += 1

    if world_size > 1 and dist.is_initialized():
        t_preds = torch.from_numpy(preds_local).to(device)
        t_cov = torch.from_numpy(covered_local.astype(np.int32)).to(device)
        dist.all_reduce(t_preds, op=dist.ReduceOp.SUM)
        dist.all_reduce(t_cov, op=dist.ReduceOp.SUM)
        preds_local = t_preds.cpu().numpy()
        covered_local = t_cov.cpu().numpy()

    if not np.all(covered_local == 1):
        raise RuntimeError(
            f"Prediction coverage mismatch: min={int(covered_local.min())}, max={int(covered_local.max())}"
        )
    if not np.all(np.isfinite(preds_local)):
        raise RuntimeError("Non-finite (NaN/Inf) predictions detected!")
    return preds_local


def break_exact_float32_ties(
    scores: np.ndarray,
    item_ids: np.ndarray,
    feed_indptr: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Guarantee 0 `float32` ties per feed while preserving exact `lexsort((item_id, -score))` order.

    Feeds without ties are left bit-for-bit untouched. Any tied entries are separated by 1 ULP
    via `np.nextafter` in deterministic ascending `item_id` order (matching `eval_ndcg.py`).
    """
    raw_ties = count_float32_ties(scores, feed_indptr)["n_ties_float32"]
    out = np.asarray(scores, dtype=np.float32).copy()
    if raw_ties == 0:
        return out, 0

    n_feeds = len(feed_indptr) - 1
    neg_inf = np.float32(-np.inf)
    for f in range(n_feeds):
        s, e = int(feed_indptr[f]), int(feed_indptr[f + 1])
        if e - s <= 1:
            continue
        seg = out[s:e]
        sorted_vals = np.sort(seg)
        if not np.any(sorted_vals[1:] == sorted_vals[:-1]):
            continue
        it = item_ids[s:e]
        order = np.lexsort((it, -seg))
        prev = seg[order[0]]
        for k in range(1, len(order)):
            idx = int(order[k])
            val = seg[idx]
            if val >= prev:
                val = np.nextafter(prev, neg_inf)
                seg[idx] = val
            prev = val
    return out, int(raw_ties)


def _write_markdown_log(
    log_path: Path,
    args: argparse.Namespace,
    param_info: Dict[str, int],
    pretrained_info: Optional[Dict[str, object]],
    variant_reports: Dict[str, Dict[str, object]],
    selected_variant: str,
    val_pred_path: Path,
    test_pred_path: Optional[Path],
    elapsed_sec: float,
    world_size: int,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "# Волна 1 · Журнал Трека C — Scaled HSTU + DCNv2 + ApproxNDCG (`tC_hstu_ranker`)",
        "",
        f"- **Дата завершения:** `{ts}`",
        f"- **Время выполнения:** `{elapsed_sec:.1f}s` (`world_size={world_size}`, `seed={args.seed}`)",
        f"- **Параметры модели:** `{param_info['total']:,}` "
        f"(HSTU={param_info['hist_encoder']:,}, Summaries+KV={param_info['hstu_summaries_and_kv']:,}, "
        f"DCNv2={param_info['dcn_and_cand_input']:,}, CrossAttn={param_info['cross_attn_layers']:,}, "
        f"SetRank={param_info['set_rank_layers']:,}, DualTower={param_info['dual_tower_head']:,})",
        f"- **Pretrained HSTU (`--pretrained-hist-path`):** `{pretrained_info['path'] if pretrained_info else 'None (scratch)'}`",
        f"- **Обучение:** `epochs={args.epochs}`, `batch_size={args.batch_size}/GPU`, `grad_accum={args.grad_accum_steps}`, "
        f"`lr={args.lr}`, `WSD (warmup={args.warmup_frac}, cooldown={args.cooldown_frac})`, "
        f"`tau={args.tau_start}->{args.tau_end}`, `list_softmax_w={args.list_softmax_weight}`, "
        f"`tail_ema={args.ema_decay}@{args.ema_start_frac}`, `TTA K={args.tta_k}`",
        "- **Замок позднего `val`:** `late_labels_used = false` (оценка строго на ранних `7 543` лентах)",
        f"- **Выбранный вариант:** **`{selected_variant}`**",
        f"- **Артефакты:** `{val_pred_path}`, `{test_pred_path if test_pred_path else 'skipped'}`, "
        f"`{Path(args.out_dir) / 'eval_report.json'}`",
        "",
        "## Результаты на раннем `val` (`eval_ndcg.py`)",
        "",
        "| Вариант | W1 (7 543) | Δ vs last | not_W4 | W4 | W4_clean | M > 150 | D36 wins | Ties fp32 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for vname in ("last", "ema", "soup_5", "soup_5_tta"):
        if vname not in variant_reports:
            continue
        rep = variant_reports[vname]
        sl = rep["slices"]
        w1 = sl["W1"]
        delta_str = f"{w1['delta']:+.6f}" if "delta" in w1 else "0.000000"
        d36_str = str(rep.get("d36_wins", "—"))
        lines.append(
            f"| `{vname}` | **{w1['mean']:.6f}** ± {w1['se']:.6f} | `{delta_str}` | "
            f"{sl['not_W4']['mean']:.6f} | {sl['W4']['mean']:.6f} | "
            f"{sl['W4_clean']['mean']:.6f} | {sl['M_gt_150']['mean']:.6f} | "
            f"`{d36_str}` | `{rep['n_ties_float32']}` |"
        )

    lines.append("")
    log_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wave 1 Track C: Scaled HSTU + DCNv2 + ApproxNDCG Ranker")
    parser.add_argument("--memmap-dir", type=Path, default=Path("data/memmap"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/tC"))
    parser.add_argument("--log-path", type=Path, default=Path("docs/logs/tC_log.md"))
    parser.add_argument("--pretrained-hist-path", type=Path, default=None)

    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-train-feeds", type=int, default=None)
    parser.add_argument("--max-val-feeds", type=int, default=None)
    parser.add_argument("--max-test-feeds", type=int, default=None)
    parser.add_argument("--skip-test", action="store_true")

    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)

    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--cooldown-frac", type=float, default=0.20)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument("--tau-start", type=float, default=1.0)
    parser.add_argument("--tau-end", type=float, default=0.25)
    parser.add_argument("--tau-schedule", type=str, default="cosine", choices=("cosine", "linear"))
    parser.add_argument("--list-softmax-weight", type=float, default=0.2)
    parser.add_argument("--label-smoothing", type=float, default=0.02)

    parser.add_argument("--ema-decay", type=float, default=0.9998)
    parser.add_argument("--ema-start-frac", type=float, default=0.50)
    parser.add_argument("--n-soup-ckpts", type=int, default=5)
    parser.add_argument("--tta-k", type=int, default=6)

    parser.add_argument("--no-hist-causal", action="store_true")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--seed", type=int, default=951)
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    os.environ["NUMPY_MADVISE_HUGEPAGE"] = "0"
    args = parse_args()

    if args.smoke_test:
        if args.max_train_feeds is None:
            args.max_train_feeds = 2048
        if args.batch_size == 64:
            args.batch_size = 16
        if args.eval_batch_size == 64:
            args.eval_batch_size = 32
        if args.tta_k == 6:
            args.tta_k = 2
        if args.log_every == 100:
            args.log_every = 10

    t_start = time.time()
    is_distributed, rank, world_size, local_rank, device = init_distributed()
    is_main = rank == 0

    try:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        set_seed(args.seed)

        ckpt_dir = Path(args.out_dir) / "checkpoints"
        if is_main:
            Path(args.out_dir).mkdir(parents=True, exist_ok=True)
            ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Build model
        raw_model = HSTUDCNSetRanker(
            hist_causal=not args.no_hist_causal,
            grad_checkpoint=args.grad_checkpoint,
        )
        param_info = raw_model.param_breakdown()

        pretrained_info: Optional[Dict[str, object]] = None
        if args.pretrained_hist_path is not None:
            pretrained_info = load_pretrained_hstu_weights(raw_model.hist_encoder, args.pretrained_hist_path)
            if is_main:
                print(f"[tC] Loaded pretrained HSTU weights (strict=True): {pretrained_info}", flush=True)

        if is_main:
            print(
                f"[tC] Starting Track C | device={device} | world_size={world_size} | "
                f"params={param_info['total']:,} | breakdown={param_info}",
                flush=True,
            )

        raw_model.to(device)
        if is_distributed:
            ddp_model: torch.nn.Module = DDP(
                raw_model,
                device_ids=[local_rank] if device.type == "cuda" else None,
                find_unused_parameters=False,
            )
        else:
            ddp_model = raw_model

        # Train dataset & length-bucketed DDP sampler
        train_feed_indices = None
        if args.max_train_feeds is not None:
            train_indptr_peek = np.load(args.memmap_dir / "train" / "feed_indptr.npy", mmap_mode="r")
            n_tr_avail = int(len(train_indptr_peek) - 1)
            train_feed_indices = np.arange(min(args.max_train_feeds, n_tr_avail), dtype=np.int64)

        train_ds = AvitoMemmapDataset(
            memmap_dir=args.memmap_dir,
            split="train",
            feed_indices=train_feed_indices,
        )
        train_sampler = LengthBucketedDDPBatchSampler(
            feed_lens=train_ds.feed_lens,
            hist_lens=train_ds.hist_lens,
            batch_size=args.batch_size,
            rank=rank,
            world_size=world_size,
            seed=args.seed,
            shuffle=True,
            drop_last=True,
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            num_workers=args.num_workers,
            collate_fn=collate_feeds,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.num_workers > 0 and args.epochs > 1),
        )

        micro_steps_per_epoch = len(train_loader)
        if micro_steps_per_epoch == 0:
            raise RuntimeError("Train loader produced 0 batches.")
        grad_accum = max(1, int(args.grad_accum_steps))
        opt_steps_per_epoch = int(math.ceil(micro_steps_per_epoch / float(grad_accum)))
        total_opt_steps = max(1, opt_steps_per_epoch * int(args.epochs))

        warmup_steps = max(1, int(round(total_opt_steps * args.warmup_frac))) if total_opt_steps > 2 else 0
        cooldown_steps = max(1, int(round(total_opt_steps * args.cooldown_frac)))
        stable_end = max(warmup_steps, total_opt_steps - cooldown_steps)
        ema_start_step = int(round(total_opt_steps * args.ema_start_frac))
        cooldown_ckpt_steps = compute_cooldown_checkpoint_steps(
            stable_end=stable_end,
            total_steps=total_opt_steps,
            n_ckpts=args.n_soup_ckpts,
        )

        if is_main:
            print(
                f"[tC] Train feeds={len(train_ds):,} | micro_steps/ep={micro_steps_per_epoch} | "
                f"total_opt_steps={total_opt_steps} | warmup={warmup_steps} | stable_end={stable_end} | "
                f"ema_start={ema_start_step} | cooldown_ckpts={cooldown_ckpt_steps}",
                flush=True,
            )

        optimizer = build_optimizer(raw_model, lr=args.lr, weight_decay=args.weight_decay)
        criterion = ApproxNDCGLoss(
            list_softmax_weight=args.list_softmax_weight,
            label_smoothing=args.label_smoothing,
        )
        ema = TailEMA(decay=args.ema_decay, start_step=ema_start_step)

        amp_enabled = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
        opt_step = 0
        saved_cooldown_paths: List[Path] = []
        cooldown_ptr = 0

        # Training loop
        for epoch in range(args.epochs):
            train_sampler.set_epoch(epoch)
            ddp_model.train()
            optimizer.zero_grad(set_to_none=True)

            running_loss = 0.0
            running_approx = 0.0
            running_list = 0.0
            running_ndcg = 0.0
            running_cnt = 0
            t_log = time.time()

            for micro_idx, batch in enumerate(train_loader):
                rem_micros = micro_steps_per_epoch - (micro_idx // grad_accum) * grad_accum
                window_size = min(grad_accum, rem_micros)
                is_boundary = ((micro_idx + 1) % grad_accum == 0) or ((micro_idx + 1) == micro_steps_per_epoch)

                tau = get_tau(
                    step=opt_step,
                    total_steps=total_opt_steps,
                    stable_end=stable_end,
                    tau_start=args.tau_start,
                    tau_end=args.tau_end,
                    schedule=args.tau_schedule,
                )

                b_dev = _move_batch_to_device(batch, device)
                sync_ctx = (
                    ddp_model.no_sync()
                    if (is_distributed and not is_boundary)
                    else contextlib.nullcontext()
                )

                with sync_ctx:
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        logits = ddp_model(b_dev, use_pos_tower=True)
                    loss, m = criterion(
                        logits=logits,
                        targets=b_dev["cand_target"],
                        cand_valid=b_dev["cand_valid"],
                        tau=tau,
                    )
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite loss at opt_step={opt_step}, metrics={m}")
                    (loss / float(window_size)).backward()

                running_loss += m["loss_total"]
                running_approx += m["loss_approx"]
                running_list += m["loss_list"]
                running_ndcg += m["approx_ndcg"]
                running_cnt += 1

                if is_boundary:
                    cur_lr = compute_wsd_lr(
                        step=opt_step,
                        total_steps=total_opt_steps,
                        base_lr=args.lr,
                        min_lr_ratio=args.min_lr_ratio,
                        warmup_steps=warmup_steps,
                        stable_end=stable_end,
                    )
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr

                    if args.grad_clip > 0.0:
                        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)

                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    ema.update(raw_model, opt_step)

                    # Save evenly-spaced cooldown checkpoints on rank 0
                    while cooldown_ptr < len(cooldown_ckpt_steps) and opt_step == cooldown_ckpt_steps[cooldown_ptr]:
                        ckpt_p = ckpt_dir / f"cooldown_{cooldown_ptr + 1}.pt"
                        if is_main:
                            save_cpu_state_dict(raw_model, ckpt_p)
                            print(
                                f"[tC] Saved cooldown ckpt {cooldown_ptr + 1}/{len(cooldown_ckpt_steps)} "
                                f"at opt_step={opt_step} (lr={cur_lr:.2e}, tau={tau:.4f}) -> {ckpt_p}",
                                flush=True,
                            )
                        saved_cooldown_paths.append(ckpt_p)
                        cooldown_ptr += 1

                    if is_main and (
                        (opt_step + 1) % args.log_every == 0
                        or opt_step == 0
                        or (opt_step + 1) == total_opt_steps
                    ):
                        dt = max(1e-3, time.time() - t_log)
                        print(
                            f"[tC] ep={epoch + 1}/{args.epochs} step={opt_step + 1}/{total_opt_steps} "
                            f"| loss={running_loss / running_cnt:.5f} "
                            f"(approx={running_approx / running_cnt:.5f}, list={running_list / running_cnt:.5f}) "
                            f"| approxNDCG={running_ndcg / running_cnt:.5f} "
                            f"| lr={cur_lr:.2e} | tau={tau:.4f} | dt={dt:.1f}s",
                            flush=True,
                        )
                        running_loss = 0.0
                        running_approx = 0.0
                        running_list = 0.0
                        running_ndcg = 0.0
                        running_cnt = 0
                        t_log = time.time()

                    opt_step += 1

        # Save last, ema, and assemble soup_5 in fp32
        last_path = ckpt_dir / "last.pt"
        ema_path = ckpt_dir / "ema.pt"
        soup_path = ckpt_dir / "soup_5.pt"

        if is_main:
            save_cpu_state_dict(raw_model, last_path)
            torch.save(ema.cpu_state_dict(raw_model), str(ema_path))
            if not saved_cooldown_paths:
                saved_cooldown_paths = [last_path]
            build_model_soup(saved_cooldown_paths, out_path=soup_path)
            print(
                f"[tC] Saved last={last_path}, ema={ema_path}, soup_5={soup_path} "
                f"(from {len(saved_cooldown_paths)} cooldown ckpts)",
                flush=True,
            )

        if is_distributed:
            dist.barrier()

        # Evaluation on val (strictly early feeds via eval_ndcg.py; late labels remain locked)
        val_feed_indices = None
        if args.max_val_feeds is not None:
            vm_npz = np.load(args.memmap_dir / "val_meta.npz")
            early_idx = np.flatnonzero(np.asarray(vm_npz["early_mask"], dtype=np.bool_))
            val_feed_indices = early_idx[: min(args.max_val_feeds, len(early_idx))].astype(np.int64)

        val_ds = AvitoMemmapDataset(
            memmap_dir=args.memmap_dir,
            split="val",
            feed_indices=val_feed_indices,
        )
        val_meta: ValMeta = load_val_meta(args.memmap_dir, feed_indices=val_feed_indices)
        assert_early_only(val_meta)

        eval_specs = [
            ("last", last_path, 1),
            ("ema", ema_path, 1),
            ("soup_5", soup_path, 1),
            ("soup_5_tta", soup_path, args.tta_k),
        ]

        variant_preds: Dict[str, np.ndarray] = {}
        variant_raw_ties: Dict[str, int] = {}
        variant_reports: Dict[str, Dict[str, object]] = {}

        for vname, ckpt_p, k_tta in eval_specs:
            sd = _load_state_dict_cpu(ckpt_p)
            raw_model.load_state_dict(sd, strict=True)
            raw_model.to(device)
            raw_model.eval()

            preds_raw = predict_split(
                model=raw_model,
                dataset=val_ds,
                batch_size=args.eval_batch_size,
                device=device,
                rank=rank,
                world_size=world_size,
                num_workers=args.num_workers,
                tta_k=k_tta,
                seed=args.seed,
                use_bf16=True,
            )

            if is_main:
                preds_clean, raw_ties = break_exact_float32_ties(
                    preds_raw, val_meta.item_id, val_meta.feed_indptr
                )
                variant_preds[vname] = preds_clean
                variant_raw_ties[vname] = raw_ties
                base_scores = None if vname == "last" else variant_preds["last"]
                rep = evaluate_predictions(preds_clean, val_meta, baseline_scores=base_scores)
                rep["raw_ties_before_guard"] = raw_ties
                rep["tta_k"] = int(k_tta)
                rep["checkpoint"] = str(ckpt_p)
                variant_reports[vname] = rep
                w1 = rep["slices"]["W1"]
                d_str = f" delta={w1['delta']:+.6f} (z={w1['z']:+.2f})" if "delta" in w1 else ""
                print(
                    f"[tC][VAL] {vname:10s} | W1={w1['mean']:.6f}±{w1['se']:.6f}{d_str} "
                    f"| W4={rep['slices']['W4']['mean']:.6f} "
                    f"| W4_clean={rep['slices']['W4_clean']['mean']:.6f} "
                    f"| M>150={rep['slices']['M_gt_150']['mean']:.6f} "
                    f"| ties_fp32={rep['n_ties_float32']} (raw={raw_ties})",
                    flush=True,
                )

        # Select best variant by W1 early NDCG (broadcast choice from rank 0)
        if is_main:
            selected_variant = max(
                variant_reports.keys(),
                key=lambda k: float(variant_reports[k]["slices"]["W1"]["mean"]),
            )
        else:
            selected_variant = "soup_5_tta"

        if is_distributed:
            sel_list = [selected_variant]
            dist.broadcast_object_list(sel_list, src=0)
            selected_variant = str(sel_list[0])

        sel_ckpt_map = {vname: (ckpt_p, k_tta) for vname, ckpt_p, k_tta in eval_specs}
        sel_ckpt_path, sel_tta_k = sel_ckpt_map[selected_variant]

        val_pred_path = Path(args.out_dir) / f"val_pred_s{args.seed}.npy"
        if is_main:
            np.save(val_pred_path, variant_preds[selected_variant].astype(np.float32, copy=False))
            print(
                f"[tC] Saved val predictions ({selected_variant}) -> {val_pred_path} "
                f"shape={variant_preds[selected_variant].shape}",
                flush=True,
            )

        # Test prediction with selected checkpoint + TTA
        test_pred_path: Optional[Path] = None
        if not args.skip_test:
            test_feed_indices = None
            if args.max_test_feeds is not None:
                te_indptr_peek = np.load(args.memmap_dir / "test" / "feed_indptr.npy", mmap_mode="r")
                n_te_avail = int(len(te_indptr_peek) - 1)
                test_feed_indices = np.arange(min(args.max_test_feeds, n_te_avail), dtype=np.int64)

            test_ds = AvitoMemmapDataset(
                memmap_dir=args.memmap_dir,
                split="test",
                feed_indices=test_feed_indices,
            )
            sd_sel = _load_state_dict_cpu(sel_ckpt_path)
            raw_model.load_state_dict(sd_sel, strict=True)
            raw_model.to(device)
            raw_model.eval()

            test_preds_raw = predict_split(
                model=raw_model,
                dataset=test_ds,
                batch_size=args.eval_batch_size,
                device=device,
                rank=rank,
                world_size=world_size,
                num_workers=args.num_workers,
                tta_k=sel_tta_k,
                seed=args.seed,
                use_bf16=True,
            )

            if is_main:
                te_indptr_full = np.asarray(
                    np.load(args.memmap_dir / "test" / "feed_indptr.npy", mmap_mode="r"), dtype=np.int64
                )
                te_items_full = np.asarray(
                    np.load(args.memmap_dir / "test" / "cand_item_id.npy", mmap_mode="r"), dtype=np.int64
                )
                if test_feed_indices is not None:
                    te_indptr = np.zeros(len(test_feed_indices) + 1, dtype=np.int64)
                    np.cumsum(test_ds.feed_lens, out=te_indptr[1:])
                    te_items = np.concatenate(
                        [te_items_full[int(te_indptr_full[f]) : int(te_indptr_full[f + 1])] for f in test_feed_indices]
                    )
                else:
                    te_indptr = te_indptr_full
                    te_items = te_items_full

                test_preds_clean, te_raw_ties = break_exact_float32_ties(
                    test_preds_raw, te_items, te_indptr
                )
                te_final_ties = count_float32_ties(test_preds_clean, te_indptr)["n_ties_float32"]
                test_pred_path = Path(args.out_dir) / f"test_pred_s{args.seed}.npy"
                np.save(test_pred_path, test_preds_clean.astype(np.float32, copy=False))
                print(
                    f"[tC] Saved test predictions ({selected_variant}, tta_k={sel_tta_k}) -> {test_pred_path} "
                    f"shape={test_preds_clean.shape} | ties_fp32={te_final_ties} (raw={te_raw_ties})",
                    flush=True,
                )

        # Save eval_report.json and docs/logs/tC_log.md
        if is_main:
            elapsed = time.time() - t_start
            full_report: Dict[str, object] = {
                "track": "tC_hstu_ranker",
                "seed": int(args.seed),
                "late_labels_used": False,
                "selected_variant": selected_variant,
                "param_breakdown": param_info,
                "pretrained_hist": pretrained_info,
                "config": {
                    k: (str(v) if isinstance(v, Path) else v)
                    for k, v in vars(args).items()
                },
                "variants": variant_reports,
                "artifacts": {
                    "val_pred": str(val_pred_path),
                    "test_pred": str(test_pred_path) if test_pred_path is not None else None,
                    "checkpoints_dir": str(ckpt_dir),
                },
                "elapsed_sec": round(elapsed, 2),
            }
            report_path = Path(args.out_dir) / "eval_report.json"
            save_report(full_report, str(report_path))
            _write_markdown_log(
                log_path=Path(args.log_path),
                args=args,
                param_info=param_info,
                pretrained_info=pretrained_info,
                variant_reports=variant_reports,
                selected_variant=selected_variant,
                val_pred_path=val_pred_path,
                test_pred_path=test_pred_path,
                elapsed_sec=elapsed,
                world_size=world_size,
            )
            print(f"[tC] Report saved -> {report_path} | Log -> {args.log_path}", flush=True)
            print("CHAIN_DONE", flush=True)
    finally:
        if is_distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
