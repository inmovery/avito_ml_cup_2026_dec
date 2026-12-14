"""Canonical HSTU History Encoder shared with Track E (`tE_pretrain`).

STRICT COMPATIBILITY CONTRACT:
`data/tE/pretrained_hist_hstu.pt` MUST load into `model.hist_encoder` via
`load_state_dict(sd, strict=True)`. Do NOT rename, add, or remove any
submodule, parameter, or persistent buffer in `HSTUHistoryEncoder` or `HSTUBlock`.

Input ordering:
- Chronological `old -> new` order (raw memmap history `0..H-1` reversed so
  oldest event is at index `0` and newest event is at index `H-1`), right-padded
  to `L >= 1`.
- `hist_age_pos`: `0` = newest event at `H-1`, `H-1` = oldest at `0`, `0` on pad.
- `hist_emb`: zeroed wherever `hist_emb_idx == -1` or padded.
- `H == 0`: `hist_valid` is all `False`; outputs are strictly `0.0` and 100% NaN-free.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class HSTUBlock(nn.Module):
    """Single Hierarchical Sequential Transduction Unit block (pointwise SiLU attention, no softmax)."""

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        max_len: int = 256,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.max_len = max_len

        self.norm_in = nn.LayerNorm(d_model)
        self.uvqk = nn.Linear(d_model, 4 * d_model)
        self.rel_pos_bias = nn.Embedding(2 * max_len - 1, n_heads)
        self.norm_out = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        hist_valid: torch.Tensor,
        causal: bool = False,
    ) -> torch.Tensor:
        """Forward pass of HSTUBlock.

        Args:
            x: `[B, L, d_model]`
            hist_valid: `[B, L]` bool (`True` for valid tokens, `False` for pad)
            causal: if `True`, restrict attention to `j <= i` (autoregressive transduction)
        """
        bsz, seq_len, dim = x.shape
        if seq_len == 0:
            return x

        h = self.norm_in(x)
        u, v, q, k = F.silu(self.uvqk(h)).chunk(4, dim=-1)

        q = q.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)  # [B, H, L, dh]
        k = k.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)  # [B, H, L, dh]
        v = v.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)  # [B, H, L, dh]

        pos = torch.arange(seq_len, device=x.device)
        rel_idx = (pos[:, None] - pos[None, :]).clamp(
            -(self.max_len - 1), self.max_len - 1
        ) + (self.max_len - 1)
        rel_bias = (
            self.rel_pos_bias(rel_idx)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(q.dtype)
        )  # [1, H, L, L]

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.d_head ** -0.5) + rel_bias
        attn = F.silu(scores)

        allow_mask = hist_valid[:, None, None, :]  # [B, 1, 1, L]
        if causal:
            tril = torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device).tril()
            allow_mask = allow_mask & tril[None, None, :, :]

        attn = attn.masked_fill(~allow_mask, 0.0)
        denom = allow_mask.sum(dim=-1, keepdim=True).clamp(min=1).to(attn.dtype)
        agg = torch.matmul(attn / denom, v)  # [B, H, L, dh]
        agg = agg.transpose(1, 2).contiguous().view(bsz, seq_len, dim)

        y = self.out_proj(self.drop(self.norm_out(agg) * u))
        return (x + y) * hist_valid.unsqueeze(-1).to(x.dtype)


class HSTUHistoryEncoder(nn.Module):
    """Canonical HSTU sequence encoder (`strict=True` compatible with Track E)."""

    def __init__(
        self,
        d_model: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        item_emb_dim: int = 128,
        cat_vocab: int = 64,
        et_vocab: int = 16,
        src_vocab: int = 32,
        max_len: int = 256,
        dropout: float = 0.05,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.item_emb_dim = item_emb_dim
        self.cat_vocab = cat_vocab
        self.et_vocab = et_vocab
        self.src_vocab = src_vocab
        self.max_len = max_len
        self.grad_checkpoint = grad_checkpoint

        self.item_proj = nn.Linear(item_emb_dim, d_model)
        self.cat_emb = nn.Embedding(cat_vocab, 32)
        self.et_emb = nn.Embedding(et_vocab, 16)
        self.src_emb = nn.Embedding(src_vocab, 16)
        self.age_emb = nn.Embedding(max_len, 32)
        self.cont_proj = nn.Linear(2, 32)
        self.input_proj = nn.Linear(d_model + 128, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.layers = nn.ModuleList(
            [HSTUBlock(d_model, n_heads, max_len, dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in (self.item_proj, self.cont_proj, self.input_proj):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        for emb in (self.cat_emb, self.et_emb, self.src_emb, self.age_emb):
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)
        res_std = 0.02 / math.sqrt(max(1, 2 * self.n_layers))
        for blk in self.layers:
            nn.init.xavier_uniform_(blk.uvqk.weight)
            nn.init.zeros_(blk.uvqk.bias)
            nn.init.normal_(blk.rel_pos_bias.weight, mean=0.0, std=0.01)
            nn.init.normal_(blk.out_proj.weight, mean=0.0, std=res_std)
            nn.init.zeros_(blk.out_proj.bias)

    def forward(
        self,
        hist_emb: torch.Tensor,
        hist_emb_valid: torch.Tensor,
        hist_cat: torch.Tensor,
        hist_et: torch.Tensor,
        hist_src: torch.Tensor,
        hist_age_pos: torch.Tensor,
        hist_valid: torch.Tensor,
        causal: bool = False,
    ) -> torch.Tensor:
        """Encode chronological `old -> new` history sequence.

        Args:
            hist_emb: `[B, L, 128]` float (zeroed on `emb_idx == -1` or pad)
            hist_emb_valid: `[B, L]` float (`1.0` if valid non-pad & `emb_idx >= 0`, else `0.0`)
            hist_cat: `[B, L]` long clamped `[0, 63]`
            hist_et: `[B, L]` long clamped `[0, 15]`
            hist_src: `[B, L]` long clamped `[0, 31]`
            hist_age_pos: `[B, L]` long in `[0, 255]` (`0` = newest at `H-1`, `H-1` = oldest at `0`)
            hist_valid: `[B, L]` bool (`True` for `i < H`, `False` for pad; all `False` if `H == 0`)
            causal: whether to apply causal masking inside each `HSTUBlock`

        Returns:
            `[B, L, d_model]` tensor, strictly zero at padded positions and when `H == 0`.
        """
        bsz, seq_len = hist_valid.shape
        if seq_len == 0:
            return hist_emb.new_zeros((bsz, 0, self.d_model), dtype=self.final_norm.weight.dtype)

        valid = hist_valid.to(torch.bool)
        cat = hist_cat.to(torch.long).clamp(0, self.cat_vocab - 1)
        et = hist_et.to(torch.long).clamp(0, self.et_vocab - 1)
        src = hist_src.to(torch.long).clamp(0, self.src_vocab - 1)
        age_pos = hist_age_pos.to(torch.long).clamp(0, self.max_len - 1)

        emb_valid_f = hist_emb_valid.to(torch.float32) * valid.to(torch.float32)
        item_w_dtype = self.item_proj.weight.dtype
        hist_emb_safe = hist_emb.to(item_w_dtype) * emb_valid_f.unsqueeze(-1).to(item_w_dtype)

        cont = torch.stack(
            [
                torch.log1p(age_pos.to(torch.float32)) / math.log(257.0),
                emb_valid_f,
            ],
            dim=-1,
        ).to(self.cont_proj.weight.dtype)

        item_h = self.item_proj(hist_emb_safe)
        cat_h = self.cat_emb(cat).to(item_h.dtype)
        et_h = self.et_emb(et).to(item_h.dtype)
        src_h = self.src_emb(src).to(item_h.dtype)
        age_h = self.age_emb(age_pos).to(item_h.dtype)
        cont_h = self.cont_proj(cont).to(item_h.dtype)

        x = torch.cat([item_h, cat_h, et_h, src_h, age_h, cont_h], dim=-1)
        x = self.input_norm(self.input_proj(x))
        x = x * valid.unsqueeze(-1).to(x.dtype)

        for layer in self.layers:
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                x = checkpoint(layer, x, valid, causal, use_reentrant=False)
            else:
                x = layer(x, valid, causal=causal)

        x = self.final_norm(x) * valid.unsqueeze(-1).to(x.dtype)
        return x


def load_pretrained_hstu_weights(
    encoder: HSTUHistoryEncoder,
    ckpt_path: Union[str, Path],
) -> Dict[str, object]:
    """Load Track E pretrained weights into `HSTUHistoryEncoder` with `strict=True`."""
    try:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        for key in ("hist_encoder", "state_dict", "model_state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                sd = ckpt[key]
                break
        else:
            sd = ckpt
    else:
        raise ValueError(f"Unsupported checkpoint payload type: {type(ckpt)}")

    # Strip optional wrapper prefixes while preserving exact canonical submodule keys.
    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("module."):
            k = k[len("module.") :]
        if k.startswith("hist_encoder."):
            k = k[len("hist_encoder.") :]
        cleaned[k] = v

    encoder.load_state_dict(cleaned, strict=True)
    return {
        "path": str(ckpt_path),
        "n_tensors": len(cleaned),
        "n_params": sum(int(p.numel()) for p in encoder.parameters()),
    }
