"""Muon + AdamW and the warmup / constant / 1-sqrt cooldown schedule of the old winning recipe.

Ported from the public package ``avito_ranker`` (``avito_ranker/training/optim.py``,
``avito_ranker/training/cooldown.py``), Copyright (c) 2026 Avito ML Cup 2026 team,
MIT License (full text in ``avito_ranker_repo/LICENSE``). The parameter split, the
optimiser settings, the schedule and the position-weight annealing are kept as in the
original; the differences are:

* ``muon_parameter_names`` additionally skips names listed in ``exclude`` (none by default);
* when ``torch.optim.Muon`` is missing (PyTorch < 2.9) a local copy of its single-tensor
  update is used (``FallbackMuon``); it follows ``torch/optim/_muon.py`` line by line
  (momentum via ``lerp``, Nesterov, 5 quintic Newton-Schulz steps in bfloat16,
  ``adjust_lr_fn="match_rms_adamw"``: step = lr * 0.2 * sqrt(max(A, B))).

Who goes where (as in the old package):

* Muon: every ``nn.Linear`` weight with more than one input and more than one output;
* AdamW (betas 0.9/0.98): the rest; matrices (embeddings, one-output heads) get weight
  decay, vectors (biases, norms, learned scalars) none.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Set

import torch
import torch.nn as nn
from torch import Tensor

FINAL_LR_FRACTION = 0.03    # the cooldown ends at 3% of the peak learning rate
ADAMW_BETAS = (0.9, 0.98)
MUON_MOMENTUM = 0.95
NS_COEFFICIENTS = (3.4445, -4.775, 2.0315)
NS_STEPS = 5
NS_EPS = 1e-7


# ----------------------------------------------------------------------------- Muon fallback
def zeropower_via_newtonschulz(grad: Tensor, ns_coefficients=NS_COEFFICIENTS, ns_steps: int = NS_STEPS,
                               eps: float = NS_EPS) -> Tensor:
    """Quintic Newton-Schulz orthogonalisation (copy of ``torch.optim._muon._zeropower_via_newtonschulz``)."""
    if grad.ndim != 2:
        raise ValueError("Muon needs a 2D gradient")
    a, b, c = ns_coefficients
    ortho = grad.to(dtype=torch.bfloat16, copy=True)
    transposed = grad.size(0) > grad.size(1)
    if transposed:
        ortho = ortho.T
    ortho.div_(ortho.norm().clamp(min=eps))
    for _ in range(ns_steps):
        gram = ortho @ ortho.T
        gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        ortho = torch.addmm(ortho, gram_update, ortho, beta=a)
    if transposed:
        ortho = ortho.T
    return ortho


def _adjust_lr(lr: float, adjust_lr_fn: Optional[str], shape: torch.Size) -> float:
    a_dim, b_dim = shape[:2]
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        ratio = math.sqrt(max(1, a_dim / b_dim))
    elif adjust_lr_fn == "match_rms_adamw":
        ratio = 0.2 * math.sqrt(max(a_dim, b_dim))
    elif adjust_lr_fn == "spectral_unclamped":
        ratio = math.sqrt(a_dim / b_dim)
    else:
        ratio = 1.0
    return lr * ratio


class FallbackMuon(torch.optim.Optimizer):
    """Single-tensor Muon identical in arithmetic to ``torch.optim.Muon`` (used only if that is missing)."""

    def __init__(self, params: Iterable[Tensor], lr: float = 1e-3, weight_decay: float = 0.1,
                 momentum: float = 0.95, nesterov: bool = True, ns_coefficients=NS_COEFFICIENTS,
                 eps: float = NS_EPS, ns_steps: int = NS_STEPS, adjust_lr_fn: Optional[str] = None) -> None:
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
                        ns_coefficients=ns_coefficients, eps=eps, ns_steps=ns_steps, adjust_lr_fn=adjust_lr_fn)
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(f"Muon only takes 2D parameters, got shape {tuple(p.shape)}")

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd, mom = float(group["lr"]), float(group["weight_decay"]), float(group["momentum"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad, memory_format=torch.preserve_format)
                buf = state["momentum_buffer"]
                buf.lerp_(grad, 1 - mom)
                update = grad.lerp(buf, mom) if group["nesterov"] else buf
                update = zeropower_via_newtonschulz(update, group["ns_coefficients"], group["ns_steps"], group["eps"])
                adjusted_lr = _adjust_lr(lr, group["adjust_lr_fn"], p.shape)
                p.mul_(1 - lr * wd)
                p.add_(update.to(p.dtype), alpha=-adjusted_lr)
        return loss


def muon_class():
    """``torch.optim.Muon`` when available, else :class:`FallbackMuon`."""
    return getattr(torch.optim, "Muon", None) or FallbackMuon


# ----------------------------------------------------------------------------- parameter split (old package)
def muon_parameter_names(model: nn.Module, exclude: Sequence[str] = ()) -> Set[str]:
    """Names of the hidden weight matrices: weights of ``nn.Linear`` layers with more than one input and output."""
    names = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and min(module.weight.shape) > 1:
            full = f"{name}.weight" if name else "weight"
            if not any(tag in full for tag in exclude):
                names.add(full)
    return names


def build_optimizers(model: nn.Module, learning_rate: float, weight_decay: float,
                     muon_exclude: Sequence[str] = (), no_decay_names: Sequence[str] = ("null_hist_token",),
                     fused_adamw: Optional[bool] = None) -> List[torch.optim.Optimizer]:
    """Return ``[AdamW, Muon]`` over the trainable parameters of ``model``; step them in this order.

    ``no_decay_names``: matrices whose names contain one of these tags get no weight decay
    (the learned null history token of T-C / T-B is a (1, 1, d) parameter, not a weight).
    """
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    to_muon = muon_parameter_names(model, muon_exclude) & {n for n, _ in trainable}
    rest = [(n, p) for n, p in trainable if n not in to_muon]
    decay = [p for n, p in rest if p.ndim >= 2 and not any(t in n for t in no_decay_names)]
    no_decay = [p for n, p in rest if p.ndim < 2 or any(t in n for t in no_decay_names)]
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    groups = [g for g in groups if g["params"]]
    if fused_adamw is None:
        fused_adamw = all(p.is_cuda for g in groups for p in g["params"]) and torch.cuda.is_available()
    try:
        adamw = torch.optim.AdamW(groups, lr=learning_rate, betas=ADAMW_BETAS, fused=bool(fused_adamw))
    except (TypeError, RuntimeError):
        adamw = torch.optim.AdamW(groups, lr=learning_rate, betas=ADAMW_BETAS)
    muon_params = [p for n, p in trainable if n in to_muon]
    optimizers: List[torch.optim.Optimizer] = [adamw]
    if muon_params:
        optimizers.append(muon_class()(muon_params, lr=learning_rate, weight_decay=weight_decay,
                                       momentum=MUON_MOMENTUM, nesterov=True, adjust_lr_fn="match_rms_adamw"))
    return optimizers


def set_learning_rate(optimizers: Sequence[torch.optim.Optimizer], learning_rate: float) -> None:
    """Give every parameter group of every optimiser the same learning rate."""
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["lr"] = learning_rate


# ----------------------------------------------------------------------------- schedule (old package)
@dataclass(frozen=True)
class Schedule:
    """Learning rate of each step: linear warmup, constant, then the 1-sqrt cooldown to ``final_fraction``."""

    total_steps: int
    peak: float
    warmup_steps: int
    cooldown_start: int
    final_fraction: float = FINAL_LR_FRACTION

    @classmethod
    def from_fraction(cls, total_steps: int, peak: float, warmup_steps: int, cooldown_fraction: float,
                      final_fraction: float = FINAL_LR_FRACTION) -> "Schedule":
        """A schedule whose cooldown covers the last ``cooldown_fraction`` of the steps."""
        warmup = int(min(warmup_steps, max(0, total_steps - 1)))
        return cls(total_steps, peak, warmup, int(round((1 - cooldown_fraction) * total_steps)), final_fraction)

    def learning_rate(self, step: int) -> float:
        """Learning rate of optimiser step ``step``, counted from 0."""
        if step < self.warmup_steps:
            return self.peak * (step + 1) / self.warmup_steps
        if step < self.cooldown_start:
            return self.peak
        progress = (step - self.cooldown_start) / max(1, self.total_steps - self.cooldown_start)
        return self.peak * (self.final_fraction + (1 - self.final_fraction) * (1 - math.sqrt(progress)))

    def in_cooldown(self, step: int) -> bool:
        return step >= self.cooldown_start

    def decay_left(self, step: int) -> float:
        """How much of the cooldown's decay is still ahead: 1 at its start, 0 at the floor."""
        return (self.learning_rate(step) / self.peak - self.final_fraction) / (1 - self.final_fraction)


def position_weight(schedule: Schedule, step: int, start: float, end: float) -> float:
    """Weight of the production-order loss at ``step``: ``start`` until the cooldown, then down to ``end`` with the LR."""
    if not schedule.in_cooldown(step):
        return start
    return end + (start - end) * schedule.decay_left(step)
