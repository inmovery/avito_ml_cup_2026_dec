"""Shared canonical Transformer History Sequence Encoder for Track B and Track E.

CRITICAL SHARED CONTRACT (strict=True compatible with Track E pretraining):
- Chronological order: ``old -> new`` (raw ``0..H-1`` reversed so oldest is index ``0``
  and newest is index ``H-1``, right-padded to ``L >= 1``).
- ``hist_age_pos``: ``0`` = newest event at index ``H-1``, ``H-1`` = oldest at index ``0``,
  ``0`` for padded slots.
- ``causal=False`` for bidirectional encoding (Track B), ``causal=True`` for causal
  next-item prediction (Track E).
- 100% NaN-free for empty history (``H == 0``) and missing embeddings (``emb_idx == -1``):
  uses ``safe_valid`` (unmasks position 0 for all-False rows during SDPA) and zeroes out
  padded / empty-history outputs after every block and after ``final_norm``.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PreLNTransformerBlock(nn.Module):
    """Pre-LN Transformer block with exact attribute names for Track B / Track E compatibility."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = float(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.ffn_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        valid_mask_f: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape

        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, n_heads, L, head_dim]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.resid_drop(self.proj(attn_out))

        h2 = self.norm2(x)
        ffn_out = self.fc2(F.gelu(self.fc1(h2)))
        x = x + self.ffn_drop(ffn_out)

        if valid_mask_f is not None:
            x = x * valid_mask_f
        return x


class TransformerHistoryEncoder(nn.Module):
    """Canonical 4-layer Pre-LN Transformer encoder over chronological (old -> new) user history."""

    def __init__(
        self,
        d_model: int = 768,
        n_layers: int = 4,
        n_heads: int = 12,
        d_ff: int = 2048,
        item_emb_dim: int = 128,
        cat_vocab: int = 64,
        et_vocab: int = 16,
        src_vocab: int = 32,
        max_len: int = 256,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.item_emb_dim = item_emb_dim
        self.cat_vocab = cat_vocab
        self.et_vocab = et_vocab
        self.src_vocab = src_vocab
        self.max_len = max_len
        self.dropout = float(dropout)

        self.item_proj = nn.Linear(item_emb_dim, d_model)
        self.cat_emb = nn.Embedding(cat_vocab, 32)
        self.et_emb = nn.Embedding(et_vocab, 16)
        self.src_emb = nn.Embedding(src_vocab, 16)
        self.age_emb = nn.Embedding(max_len, 32)
        self.cont_proj = nn.Linear(2, 32)
        self.input_proj = nn.Linear(d_model + 128, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.layers = nn.ModuleList(
            [PreLNTransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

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
        """Encode chronological (old -> new) user history sequences.

        Args:
            hist_emb: ``[B, L, 128]`` float tensor (zeroed where missing or padded).
            hist_emb_valid: ``[B, L]`` float tensor (1.0 if valid non-pad & emb_idx >= 0 else 0.0).
            hist_cat: ``[B, L]`` long tensor clamped to ``[0, 63]``.
            hist_et: ``[B, L]`` long tensor clamped to ``[0, 15]``.
            hist_src: ``[B, L]`` long tensor clamped to ``[0, 31]``.
            hist_age_pos: ``[B, L]`` long tensor in ``[0, 255]`` (0 = newest at H-1, H-1 = oldest at 0, 0 for pad).
            hist_valid: ``[B, L]`` bool tensor (True for ``i < H``, False for pad; all False if ``H == 0``).
            causal: If True, apply lower-triangular causal attention mask (used by Track E).

        Returns:
            ``[B, L, d_model]`` encoded history tokens with padded and ``H == 0`` positions strictly zeroed.
        """
        bsz, seq_len = hist_valid.shape
        if seq_len == 0:
            return hist_emb.new_zeros((bsz, 0, self.d_model), dtype=self.item_proj.weight.dtype)

        valid = hist_valid.bool()
        emb_valid_f = hist_emb_valid.float() * valid.float()

        cat_ids = hist_cat.long().clamp(0, self.cat_vocab - 1)
        et_ids = hist_et.long().clamp(0, self.et_vocab - 1)
        src_ids = hist_src.long().clamp(0, self.src_vocab - 1)
        age_ids = hist_age_pos.long().clamp(0, self.max_len - 1)

        proj_dtype = self.item_proj.weight.dtype
        emb_in = hist_emb.to(dtype=proj_dtype) * emb_valid_f.unsqueeze(-1).to(dtype=proj_dtype)

        cont_in = torch.stack(
            [
                torch.log1p(age_ids.float()) / math.log(257.0),
                emb_valid_f,
            ],
            dim=-1,
        ).to(dtype=self.cont_proj.weight.dtype)

        feat = torch.cat(
            [
                self.item_proj(emb_in),
                self.cat_emb(cat_ids),
                self.et_emb(et_ids),
                self.src_emb(src_ids),
                self.age_emb(age_ids),
                self.cont_proj(cont_in),
            ],
            dim=-1,
        )

        x = self.input_norm(self.input_proj(feat))
        valid_f = valid.unsqueeze(-1).to(dtype=x.dtype)
        x = x * valid_f

        # Build NaN-safe boolean attention mask (True = attend, False = mask out).
        # Unmask position 0 for completely empty histories (H == 0) so softmax never sees all -inf.
        safe_valid = valid.clone()
        empty_row = ~valid.any(dim=1)
        safe_valid[:, 0] = safe_valid[:, 0] | empty_row

        if causal:
            tril = torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device).tril()
            attn_mask = tril[None, None, :, :] & safe_valid[:, None, None, :]  # [B, 1, L, L]
            # Branchless diagonal fallback guarantees >= 1 True key per query even for arbitrary masks.
            no_key = ~attn_mask.any(dim=-1, keepdim=True)
            eye = torch.eye(seq_len, dtype=torch.bool, device=x.device)[None, None, :, :]
            attn_mask = attn_mask | (no_key & eye)
        else:
            attn_mask = safe_valid[:, None, None, :]  # [B, 1, 1, L]

        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask, valid_mask_f=valid_f)

        out = self.final_norm(x)
        out = out * valid.unsqueeze(-1).to(dtype=out.dtype)
        return out
