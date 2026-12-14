"""Canonical shared History Encoders for Wave 1 Track E (`tE_pretrain`).

Strict `state_dict` contract shared with Wave 2 Track B (`TransformerHistoryEncoder`)
and Wave 2 Track C (`HSTUHistoryEncoder`).

Input convention (chronological `old -> new` order, right-padded to `L >= 1`):
- `hist_emb`: `[B, L, 128]` float (zeroed where embedding missing or padded)
- `hist_emb_valid`: `[B, L]` float (`1.0` where non-pad and emb_idx >= 0, else `0.0`)
- `hist_cat`: `[B, L]` long clamped `[0, 63]`
- `hist_et`: `[B, L]` long clamped `[0, 15]`
- `hist_src`: `[B, L]` long clamped `[0, 31]`
- `hist_age_pos`: `[B, L]` long in `[0, 255]` (`0` = newest at `H-1`, `H-1` = oldest at `0`, `0` for pad)
- `hist_valid`: `[B, L]` bool (`True` for `i < H`, `False` for pad)
- `causal`: bool (`True` for causal attention, `False` for bidirectional attention)

IMPORTANT: Neither encoder registers persistent buffers, guaranteeing exact
`strict=True` `state_dict` compatibility across Tracks E, B, and C.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_257 = math.log(257.0)


def _build_sdpa_mask(
    hist_valid: torch.Tensor,
    causal: bool,
) -> torch.Tensor:
    """Build branchless `[B, 1, L, L]` bool SDPA mask (`True` = attend).

    Safely handles `H == 0` (all-False rows) by unmasking position `0`, and
    guarantees every query row has at least one unmasked key without host sync.
    """
    bsz, seq_len = hist_valid.shape
    device = hist_valid.device

    empty_rows = ~hist_valid.any(dim=1, keepdim=True)  # [B, 1]
    pos0 = torch.zeros_like(hist_valid)
    pos0[:, 0] = True
    safe_valid = hist_valid | (empty_rows & pos0)  # [B, L]

    key_valid = safe_valid[:, None, None, :]  # [B, 1, 1, L]
    if causal:
        causal_mask = torch.ones((seq_len, seq_len), dtype=torch.bool, device=device).tril()
        attn_mask = key_valid & causal_mask[None, None, :, :]
        empty_q = ~attn_mask.any(dim=-1, keepdim=True)  # [B, 1, L, 1]
        diag = torch.eye(seq_len, dtype=torch.bool, device=device).view(1, 1, seq_len, seq_len)
        attn_mask = attn_mask | (empty_q & diag)
    else:
        attn_mask = key_valid.expand(bsz, 1, seq_len, seq_len)
    return attn_mask


class PreLNTransformerBlock(nn.Module):
    """Pre-LN Transformer block with SDPA and exact shared submodule names."""

    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 12,
        d_ff: int = 2048,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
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
        hist_valid: torch.Tensor,
        causal: bool = True,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        if attn_mask is None:
            attn_mask = _build_sdpa_mask(hist_valid, causal=causal)

        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        drop_p = self.dropout if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=drop_p,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        x = x + self.resid_drop(self.proj(attn_out))
        x = x + self.ffn_drop(self.fc2(F.gelu(self.fc1(self.norm2(x)))))
        return x * hist_valid.unsqueeze(-1).to(dtype=x.dtype)


class TransformerHistoryEncoder(nn.Module):
    """Canonical 4-layer Pre-LN Transformer History Encoder (`d_model=768`)."""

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

        self._init_weights()

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(max(1, 2 * self.n_layers))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for layer in self.layers:
            nn.init.normal_(layer.proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(layer.fc2.weight, mean=0.0, std=resid_std)

    def forward(
        self,
        hist_emb: torch.Tensor,
        hist_emb_valid: torch.Tensor,
        hist_cat: torch.Tensor,
        hist_et: torch.Tensor,
        hist_src: torch.Tensor,
        hist_age_pos: torch.Tensor,
        hist_valid: torch.Tensor,
        causal: bool = True,
    ) -> torch.Tensor:
        valid_bool = hist_valid.to(dtype=torch.bool)
        target_dtype = self.item_proj.weight.dtype

        emb_valid_f = (hist_emb_valid.float() * valid_bool.float()).clamp(0.0, 1.0)
        emb_in = hist_emb.to(dtype=target_dtype) * emb_valid_f.unsqueeze(-1).to(dtype=target_dtype)

        cat_idx = hist_cat.long().clamp(0, self.cat_vocab - 1)
        et_idx = hist_et.long().clamp(0, self.et_vocab - 1)
        src_idx = hist_src.long().clamp(0, self.src_vocab - 1)
        age_idx = hist_age_pos.long().clamp(0, self.max_len - 1)

        cont_in = torch.stack(
            [
                torch.log1p(age_idx.float()) / LOG_257,
                emb_valid_f,
            ],
            dim=-1,
        ).to(dtype=self.cont_proj.weight.dtype)

        item_feat = self.item_proj(emb_in)
        side_cat = self.cat_emb(cat_idx).to(dtype=item_feat.dtype)
        side_et = self.et_emb(et_idx).to(dtype=item_feat.dtype)
        side_src = self.src_emb(src_idx).to(dtype=item_feat.dtype)
        side_age = self.age_emb(age_idx).to(dtype=item_feat.dtype)
        side_cont = self.cont_proj(cont_in).to(dtype=item_feat.dtype)

        x = torch.cat([item_feat, side_cat, side_et, side_src, side_age, side_cont], dim=-1)
        x = self.input_norm(self.input_proj(x))
        x = x * valid_bool.unsqueeze(-1).to(dtype=x.dtype)

        attn_mask = _build_sdpa_mask(valid_bool, causal=causal)
        for layer in self.layers:
            x = layer(x, valid_bool, causal=causal, attn_mask=attn_mask)

        x = self.final_norm(x)
        return x * valid_bool.unsqueeze(-1).to(dtype=x.dtype)


class HSTUBlock(nn.Module):
    """Hierarchical Sequential Transduction Unit (HSTU) block with exact shared names."""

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
        causal: bool = True,
        key_mask: Optional[torch.Tensor] = None,
        rel_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        device = x.device

        u, v, q, k = F.silu(self.uvqk(self.norm_in(x))).chunk(4, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        if rel_idx is None:
            pos = torch.arange(seq_len, device=device)
            rel_idx = (pos[:, None] - pos[None, :] + (self.max_len - 1)).clamp(
                0, 2 * self.max_len - 2
            )
        rel_bias = self.rel_pos_bias(rel_idx).permute(2, 0, 1).unsqueeze(0)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.d_head ** -0.5)
        scores = scores + rel_bias.to(dtype=scores.dtype)
        attn = F.silu(scores)

        if key_mask is None:
            valid_k = hist_valid[:, None, None, :]  # [B, 1, 1, L]
            if causal:
                causal_mask = torch.ones((seq_len, seq_len), dtype=torch.bool, device=device).tril()
                key_mask = valid_k & causal_mask[None, None, :, :]
            else:
                key_mask = valid_k.expand(bsz, 1, seq_len, seq_len)

        mask_f = key_mask.to(dtype=attn.dtype)
        denom = key_mask.sum(dim=-1, keepdim=True, dtype=torch.float32).clamp(min=1.0).to(dtype=attn.dtype)
        attn = (attn * mask_f) / denom

        agg = torch.matmul(attn, v)
        agg = agg.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        y = self.out_proj(self.drop(self.norm_out(agg) * u))
        return (x + y) * hist_valid.unsqueeze(-1).to(dtype=x.dtype)


class HSTUHistoryEncoder(nn.Module):
    """Canonical 6-layer HSTU History Encoder (`d_model=512`)."""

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
            [HSTUBlock(d_model, n_heads, max_len, dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self._init_weights()

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(max(1, 2 * self.n_layers))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for layer in self.layers:
            nn.init.zeros_(layer.rel_pos_bias.weight)
            nn.init.normal_(layer.out_proj.weight, mean=0.0, std=resid_std)

    def forward(
        self,
        hist_emb: torch.Tensor,
        hist_emb_valid: torch.Tensor,
        hist_cat: torch.Tensor,
        hist_et: torch.Tensor,
        hist_src: torch.Tensor,
        hist_age_pos: torch.Tensor,
        hist_valid: torch.Tensor,
        causal: bool = True,
    ) -> torch.Tensor:
        valid_bool = hist_valid.to(dtype=torch.bool)
        bsz, seq_len = valid_bool.shape
        device = valid_bool.device
        target_dtype = self.item_proj.weight.dtype

        emb_valid_f = (hist_emb_valid.float() * valid_bool.float()).clamp(0.0, 1.0)
        emb_in = hist_emb.to(dtype=target_dtype) * emb_valid_f.unsqueeze(-1).to(dtype=target_dtype)

        cat_idx = hist_cat.long().clamp(0, self.cat_vocab - 1)
        et_idx = hist_et.long().clamp(0, self.et_vocab - 1)
        src_idx = hist_src.long().clamp(0, self.src_vocab - 1)
        age_idx = hist_age_pos.long().clamp(0, self.max_len - 1)

        cont_in = torch.stack(
            [
                torch.log1p(age_idx.float()) / LOG_257,
                emb_valid_f,
            ],
            dim=-1,
        ).to(dtype=self.cont_proj.weight.dtype)

        item_feat = self.item_proj(emb_in)
        side_cat = self.cat_emb(cat_idx).to(dtype=item_feat.dtype)
        side_et = self.et_emb(et_idx).to(dtype=item_feat.dtype)
        side_src = self.src_emb(src_idx).to(dtype=item_feat.dtype)
        side_age = self.age_emb(age_idx).to(dtype=item_feat.dtype)
        side_cont = self.cont_proj(cont_in).to(dtype=item_feat.dtype)

        x = torch.cat([item_feat, side_cat, side_et, side_src, side_age, side_cont], dim=-1)
        x = self.input_norm(self.input_proj(x))
        x = x * valid_bool.unsqueeze(-1).to(dtype=x.dtype)

        valid_k = valid_bool[:, None, None, :]
        if causal:
            causal_mask = torch.ones((seq_len, seq_len), dtype=torch.bool, device=device).tril()
            key_mask = valid_k & causal_mask[None, None, :, :]
        else:
            key_mask = valid_k.expand(bsz, 1, seq_len, seq_len)

        pos = torch.arange(seq_len, device=device)
        rel_idx = (pos[:, None] - pos[None, :] + (self.max_len - 1)).clamp(
            0, 2 * self.max_len - 2
        )

        for layer in self.layers:
            x = layer(x, valid_bool, causal=causal, key_mask=key_mask, rel_idx=rel_idx)

        x = self.final_norm(x)
        return x * valid_bool.unsqueeze(-1).to(dtype=x.dtype)


def build_history_encoder(arch: str, **kwargs) -> nn.Module:
    """Factory returning canonical `TransformerHistoryEncoder` or `HSTUHistoryEncoder`."""
    arch_l = arch.lower().strip()
    if arch_l == "transformer":
        return TransformerHistoryEncoder(**kwargs)
    if arch_l == "hstu":
        return HSTUHistoryEncoder(**kwargs)
    raise ValueError(f"Unsupported encoder arch: {arch!r}. Expected 'transformer' or 'hstu'.")
