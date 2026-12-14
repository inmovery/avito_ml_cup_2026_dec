"""Track B: Scaled End-to-End Sequence + Cross-Attention + SetRank Transformer & Loss.

Architecture (~97.86M params for default d_model=768 config, native bf16 backbone + fp32 logits/loss):
  1. TransformerHistoryEncoder (4 layers, d=768, h=12, d_ff=2048) — 100% strict=True Track E contract.
  2. CandidateEncoder (d=768, permutation-invariant per-feed z/pct/f4/f5/user_emb/cos features).
  3. Candidate-History Cross-Attention (3 Pre-LN SwiGLU layers, d=768, h=12, d_ff=2048) with learnable
     ``null_hist_token`` appended to K/V for NaN-free H == 0 handling.
  4. SetRank Feed Encoder (6 Pre-LN SwiGLU layers, d=768, h=12, d_ff=2048) with permutation-equivariant
     pairwise ``sim_bias`` from (cos_ij, same_cat_ij).
  5. DualTowerHead: relevance tower f_rel(h) in float32 + regularized position tower g_pos(pos, M)
     strictly active ONLY when use_pos_tower=True (train) and completely bypassed when use_pos_tower=False (val/test).
  6. ListSoftmaxH1Loss: float32 ListSoftmax (label_smoothing=0.05) + H1 top-10 hard-negative
     |Delta NDCG@10| pairwise loss weighted by clipped examination probability.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tB_e2e_trans.dataset import compute_cand_feed_features
from src.tB_e2e_trans.history_encoder import TransformerHistoryEncoder


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward network (d_model -> d_ff -> d_model)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w3 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class CandidateEncoder(nn.Module):
    """Permutation-equivariant candidate encoder combining item/user embeddings, category, and f1..f5 stats."""

    NUM_SCALAR_FEATURES = 25

    def __init__(
        self,
        d_model: int = 768,
        d_ff: int = 2048,
        item_emb_dim: int = 128,
        cat_vocab: int = 64,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.item_emb_dim = item_emb_dim
        self.cat_vocab = cat_vocab

        self.item_proj = nn.Linear(item_emb_dim, d_model)
        self.user_proj = nn.Linear(2 * item_emb_dim, d_model)
        self.cat_emb = nn.Embedding(cat_vocab, 32)
        self.num_mlp = nn.Sequential(
            nn.Linear(self.NUM_SCALAR_FEATURES, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 256),
        )
        self.in_proj = nn.Linear(2 * d_model + 32 + 256, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        cand_emb: torch.Tensor,
        cand_emb_valid: torch.Tensor,
        cand_cat: torch.Tensor,
        cand_f1_f5: torch.Tensor,
        cand_valid: torch.Tensor,
        user_emb: torch.Tensor,
        is_anon_user: torch.Tensor,
        hist_valid: torch.Tensor,
        hist_emb_valid: torch.Tensor,
    ) -> torch.Tensor:
        bsz, m_max = cand_valid.shape
        valid = cand_valid.bool()
        valid_f = valid.float()  # [B, M]
        amp_dev = "cuda" if cand_emb.device.type == "cuda" else "cpu"

        with torch.amp.autocast(device_type=amp_dev, enabled=False):
            # Exact float32 permutation-invariant per-feed features from f1..f5
            f_stats = compute_cand_feed_features(cand_f1_f5, valid)

            # Exact float32 cosine(cand_emb, user_emb), masked 0 if either vector is missing/zero
            c_f32 = cand_emb.float()
            u_f32 = user_emb.float()
            c_norm = c_f32.norm(dim=-1, keepdim=True)  # [B, M, 1]
            u_norm = u_f32.norm(dim=-1, keepdim=True)  # [B, 1]
            c_has_emb = (cand_emb_valid.float() > 0.5) & valid & (c_norm.squeeze(-1) > 1e-6)
            u_has_emb = u_norm.squeeze(-1) > 1e-6

            c_unit = torch.where(
                c_has_emb.unsqueeze(-1),
                c_f32 / c_norm.clamp_min(1e-6),
                torch.zeros_like(c_f32),
            )
            u_unit = torch.where(
                u_has_emb.unsqueeze(-1),
                u_f32 / u_norm.clamp_min(1e-6),
                torch.zeros_like(u_f32),
            )
            cos_cu = (c_unit * u_unit.unsqueeze(1)).sum(dim=-1).clamp(-1.0, 1.0)
            cos_cu = (cos_cu * (c_has_emb & u_has_emb.unsqueeze(1)).float()).unsqueeze(-1)  # [B, M, 1]

            c_emb_valid_clean = (cand_emb_valid.float() * valid_f).unsqueeze(-1)  # [B, M, 1]

            # Feed & history scalar context (broadcast to [B, M, 1])
            anon_feat = is_anon_user.float().view(bsz, 1, 1).expand(bsz, m_max, 1) * valid_f.unsqueeze(-1)
            log1p_m = (
                torch.log1p(f_stats["feed_len"]).view(bsz, 1, 1).expand(bsz, m_max, 1)
                / math.log(301.0)
                * valid_f.unsqueeze(-1)
            )
            h_len = hist_valid.bool().float().sum(dim=1)  # [B]
            log1p_h = (
                torch.log1p(h_len).view(bsz, 1, 1).expand(bsz, m_max, 1)
                / math.log(257.0)
                * valid_f.unsqueeze(-1)
            )
            h_emb_cnt = (hist_emb_valid.float() * hist_valid.bool().float()).sum(dim=1)
            h_valid_share = torch.where(
                h_len > 0.5,
                h_emb_cnt / h_len.clamp_min(1.0),
                torch.zeros_like(h_emb_cnt),
            )
            h_share_feat = h_valid_share.view(bsz, 1, 1).expand(bsz, m_max, 1) * valid_f.unsqueeze(-1)

            # 25 scalar candidate + feed features
            scalar_feat = torch.cat(
                [
                    cos_cu,                      # 1
                    c_emb_valid_clean,           # 1
                    f_stats["f_raw"],            # 5
                    f_stats["f_z"],              # 5
                    f_stats["f_pct"],            # 5
                    f_stats["f4_minus_med"],     # 1
                    f_stats["f4_times_f5"],      # 1
                    f_stats["f1_times_f4"],      # 1
                    f_stats["f2_is_zero"],       # 1
                    anon_feat,                   # 1
                    log1p_m,                     # 1
                    log1p_h,                     # 1
                    h_share_feat,                # 1
                ],
                dim=-1,
            )  # [B, M, 25]

            c_emb_clean = c_f32 * c_emb_valid_clean
            u_exp = u_f32.unsqueeze(1).expand(bsz, m_max, self.item_emb_dim) * valid_f.unsqueeze(-1)
            user_inter = torch.cat([u_exp, c_emb_clean * u_exp], dim=-1)  # [B, M, 256]

        proj_dtype = self.item_proj.weight.dtype
        cat_ids = cand_cat.long().clamp(0, self.cat_vocab - 1)
        feat = torch.cat(
            [
                self.item_proj(c_emb_clean.to(dtype=proj_dtype)),
                self.user_proj(user_inter.to(dtype=proj_dtype)),
                self.cat_emb(cat_ids),
                self.num_mlp(scalar_feat.to(dtype=self.num_mlp[0].weight.dtype)),
            ],
            dim=-1,
        )
        x = self.in_norm(self.in_proj(feat))
        x = x + self.ffn(self.ffn_norm(x))
        x = x * valid.unsqueeze(-1).to(dtype=x.dtype)
        return x


class CrossAttentionBlock(nn.Module):
    """Pre-LN Candidate-to-History Multi-Head Cross-Attention + SwiGLU FFN."""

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

        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)

        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        cand_h: torch.Tensor,
        hist_kv: torch.Tensor,
        cross_attn_mask: torch.Tensor,
        cand_valid_f: torch.Tensor,
    ) -> torch.Tensor:
        bsz, m_max, dim = cand_h.shape
        kv_len = hist_kv.shape[1]

        q = self.q_proj(self.norm_q(cand_h)).view(bsz, m_max, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.norm_kv(hist_kv)).view(bsz, kv_len, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=cross_attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, m_max, dim)
        cand_h = cand_h + self.resid_drop(self.out_proj(attn_out))
        cand_h = cand_h + self.ffn(self.norm_ffn(cand_h))
        cand_h = cand_h * cand_valid_f.to(dtype=cand_h.dtype)
        return cand_h


class SetRankBlock(nn.Module):
    """Permutation-equivariant Pre-LN Self-Attention + SwiGLU FFN with pairwise sim_bias."""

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
        self.ffn = SwiGLUFFN(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: torch.Tensor,
        cand_valid_f: torch.Tensor,
    ) -> torch.Tensor:
        bsz, m_max, dim = x.shape

        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, m_max, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        bias = attn_bias.to(dtype=q.dtype)
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, m_max, dim)
        x = x + self.resid_drop(self.proj(attn_out))
        x = x + self.ffn(self.norm2(x))
        x = x * cand_valid_f.to(dtype=x.dtype)
        return x


class DualTowerHead(nn.Module):
    """Dual-Tower Position Debiasing head strictly executing logits in float32 (Variant A).

    - ``rel_head``: deep relevance tower ``f_rel([h_setrank, h_cross, h_cand]) -> float32``.
    - ``pos_tower``: compact heavily-regularized MLP ``g_pos(pos, M) -> float32``.
      STRICTLY bypassed whenever ``use_pos_tower=False`` (val/test inference).
    """

    def __init__(
        self,
        d_model: int = 768,
        dropout: float = 0.05,
        pos_dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.rel_head = nn.Sequential(
            nn.Linear(3 * d_model, 2 * d_model),
            nn.LayerNorm(2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.pos_tower = nn.Sequential(
            nn.Linear(4, 64),
            nn.GELU(),
            nn.Dropout(pos_dropout),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(pos_dropout),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        h_setrank: torch.Tensor,
        h_cross: torch.Tensor,
        h_cand: torch.Tensor,
        cand_valid: torch.Tensor,
        cand_pos: Optional[torch.Tensor] = None,
        use_pos_tower: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        amp_dev = "cuda" if h_setrank.device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=amp_dev, enabled=False):
            valid_f = cand_valid.bool().float()
            fused = torch.cat(
                [h_setrank.float(), h_cross.float(), h_cand.float()],
                dim=-1,
            )
            f_rel = self.rel_head(fused).squeeze(-1) * valid_f  # [B, M] float32

            if use_pos_tower:
                if cand_pos is None:
                    raise ValueError("cand_pos must be provided when use_pos_tower=True")
                m_f = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0).expand_as(valid_f)
                pos_f = cand_pos.float().clamp_min(0.0)
                pos_feat = torch.stack(
                    [
                        pos_f / m_f,
                        torch.log1p(pos_f),
                        torch.log1p(m_f),
                        (cand_pos == 0).float(),
                    ],
                    dim=-1,
                )
                g_pos = self.pos_tower(pos_feat).squeeze(-1) * valid_f  # [B, M] float32
                logits = (f_rel + g_pos) * valid_f
            else:
                g_pos = None
                logits = f_rel

        return {
            "logits": logits,
            "f_rel": f_rel,
            "g_pos": g_pos,
        }


class E2ESetRankTransformer(nn.Module):
    """Full Track B End-to-End Sequence + Cross-Attention + SetRank Transformer (~97.86M params default)."""

    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 12,
        d_ff: int = 2048,
        n_hist_layers: int = 4,
        n_cross_layers: int = 3,
        n_setrank_layers: int = 6,
        item_emb_dim: int = 128,
        cat_vocab: int = 64,
        et_vocab: int = 16,
        src_vocab: int = 32,
        max_hist_len: int = 256,
        dropout: float = 0.05,
        pos_dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.n_hist_layers = n_hist_layers
        self.n_cross_layers = n_cross_layers
        self.n_setrank_layers = n_setrank_layers

        # 1. Canonical History Sequence Encoder (100% strict=True Track E contract)
        self.hist_encoder = TransformerHistoryEncoder(
            d_model=d_model,
            n_layers=n_hist_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            item_emb_dim=item_emb_dim,
            cat_vocab=cat_vocab,
            et_vocab=et_vocab,
            src_vocab=src_vocab,
            max_len=max_hist_len,
            dropout=dropout,
        )

        # 2. Candidate Encoder
        self.cand_encoder = CandidateEncoder(
            d_model=d_model,
            d_ff=d_ff,
            item_emb_dim=item_emb_dim,
            cat_vocab=cat_vocab,
            dropout=dropout,
        )

        # 3. Candidate-History Cross-Attention (3 layers) + learnable null_hist_token for H == 0
        self.null_hist_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.cross_attn_layers = nn.ModuleList(
            [CrossAttentionBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_cross_layers)]
        )
        self.cross_final_norm = nn.LayerNorm(d_model)

        # 4. SetRank Feed Encoder (6 layers) with permutation-equivariant pairwise sim_bias
        self.sim_bias_mlp = nn.Sequential(
            nn.Linear(2, 32),
            nn.GELU(),
            nn.Linear(32, n_heads),
        )
        self.setrank_layers = nn.ModuleList(
            [SetRankBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_setrank_layers)]
        )
        self.setrank_final_norm = nn.LayerNorm(d_model)

        # 5. Dual-Tower Position Debiasing Head (fp32 logits)
        self.head = DualTowerHead(
            d_model=d_model,
            dropout=dropout,
            pos_dropout=pos_dropout,
        )

        self._init_weights()

    def _init_weights(self) -> None:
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
        nn.init.normal_(self.null_hist_token, mean=0.0, std=0.02)
        # Gentle initial scales for pairwise bias and position debiasing tower
        nn.init.normal_(self.sim_bias_mlp[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.sim_bias_mlp[-1].bias)
        nn.init.normal_(self.head.pos_tower[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head.pos_tower[-1].bias)

    def _build_setrank_attn_bias(
        self,
        cand_emb: torch.Tensor,
        cand_emb_valid: torch.Tensor,
        cand_cat: torch.Tensor,
        cand_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Compute strictly permutation-equivariant pairwise sim_bias + key padding mask [B, n_heads, M, M]."""
        amp_dev = "cuda" if cand_emb.device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=amp_dev, enabled=False):
            valid = cand_valid.bool()  # [B, M]
            emb_f32 = cand_emb.float()
            norms = emb_f32.norm(dim=-1, keepdim=True)
            has_emb = (cand_emb_valid.float() > 0.5) & valid & (norms.squeeze(-1) > 1e-6)
            emb_unit = torch.where(
                has_emb.unsqueeze(-1),
                emb_f32 / norms.clamp_min(1e-6),
                torch.zeros_like(emb_f32),
            )
            cos_ij = torch.bmm(emb_unit, emb_unit.transpose(1, 2)).clamp(-1.0, 1.0)
            pair_emb_valid = (has_emb.unsqueeze(2) & has_emb.unsqueeze(1)).float()
            cos_ij = cos_ij * pair_emb_valid

            pair_valid = valid.unsqueeze(2) & valid.unsqueeze(1)  # [B, M, M]
            same_cat_ij = ((cand_cat.unsqueeze(2) == cand_cat.unsqueeze(1)) & pair_valid).float()

            pair_feat = torch.stack([cos_ij, same_cat_ij], dim=-1)  # [B, M, M, 2]

        sim_bias = self.sim_bias_mlp(pair_feat.to(dtype=self.sim_bias_mlp[0].weight.dtype))
        sim_bias = 4.0 * torch.tanh(sim_bias / 4.0)
        sim_bias = sim_bias.permute(0, 3, 1, 2).contiguous()  # [B, n_heads, M, M]
        sim_bias = sim_bias * pair_valid[:, None, :, :].to(dtype=sim_bias.dtype)

        # Unmask pos 0 if a feed were ever completely empty (defensive) so softmax never sees all -inf.
        safe_valid = valid.clone()
        empty_feed = ~valid.any(dim=1)
        safe_valid[:, 0] = safe_valid[:, 0] | empty_feed
        key_ok = safe_valid[:, None, None, :]  # [B, 1, 1, M]
        attn_bias = sim_bias.masked_fill(~key_ok, float("-inf"))
        return attn_bias

    def forward(
        self,
        cand_emb: torch.Tensor,
        cand_emb_valid: torch.Tensor,
        cand_cat: torch.Tensor,
        cand_f1_f5: torch.Tensor,
        cand_valid: torch.Tensor,
        user_emb: torch.Tensor,
        is_anon_user: torch.Tensor,
        hist_emb: torch.Tensor,
        hist_emb_valid: torch.Tensor,
        hist_cat: torch.Tensor,
        hist_et: torch.Tensor,
        hist_src: torch.Tensor,
        hist_age_pos: torch.Tensor,
        hist_valid: torch.Tensor,
        cand_pos: Optional[torch.Tensor] = None,
        use_pos_tower: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        bsz = cand_valid.shape[0]
        valid = cand_valid.bool()

        # 1. Encode chronological (old -> new) user history bidirectionally (causal=False)
        hist_repr = self.hist_encoder(
            hist_emb=hist_emb,
            hist_emb_valid=hist_emb_valid,
            hist_cat=hist_cat,
            hist_et=hist_et,
            hist_src=hist_src,
            hist_age_pos=hist_age_pos,
            hist_valid=hist_valid,
            causal=False,
        )  # [B, L, D]

        # 2. Encode candidates with permutation-invariant feed & user features
        h_cand = self.cand_encoder(
            cand_emb=cand_emb,
            cand_emb_valid=cand_emb_valid,
            cand_cat=cand_cat,
            cand_f1_f5=cand_f1_f5,
            cand_valid=valid,
            user_emb=user_emb,
            is_anon_user=is_anon_user,
            hist_valid=hist_valid,
            hist_emb_valid=hist_emb_valid,
        )  # [B, M, D]

        cand_valid_f = valid.unsqueeze(-1).to(dtype=h_cand.dtype)

        # 3. Candidate-History Cross-Attention with always-valid learnable null_hist_token
        null_tok = self.null_hist_token.to(dtype=hist_repr.dtype).expand(bsz, 1, self.d_model)
        hist_kv = torch.cat([hist_repr, null_tok], dim=1)  # [B, L + 1, D]
        null_valid = torch.ones((bsz, 1), dtype=torch.bool, device=hist_valid.device)
        kv_valid = torch.cat([hist_valid.bool(), null_valid], dim=1)  # [B, L + 1]
        cross_attn_mask = kv_valid[:, None, None, :]  # [B, 1, 1, L + 1] bool (True = attend)

        h_cross = h_cand
        for layer in self.cross_attn_layers:
            h_cross = layer(h_cross, hist_kv, cross_attn_mask, cand_valid_f)
        h_cross = self.cross_final_norm(h_cross) * cand_valid_f.to(dtype=h_cross.dtype)

        # 4. SetRank Feed Encoder with pairwise sim_bias
        attn_bias = self._build_setrank_attn_bias(
            cand_emb=cand_emb,
            cand_emb_valid=cand_emb_valid,
            cand_cat=cand_cat,
            cand_valid=valid,
        )
        h_set = h_cross
        for layer in self.setrank_layers:
            h_set = layer(h_set, attn_bias, cand_valid_f)
        h_set = self.setrank_final_norm(h_set) * cand_valid_f.to(dtype=h_set.dtype)

        # 5. Dual-Tower Position Debiasing Head (float32 logits)
        return self.head(
            h_setrank=h_set,
            h_cross=h_cross,
            h_cand=h_cand,
            cand_valid=valid,
            cand_pos=cand_pos,
            use_pos_tower=use_pos_tower,
        )


class ListSoftmaxH1Loss(nn.Module):
    """Combined float32 ListSoftmax (label_smoothing=0.05) + H1 Top-10 Hard-Negative |Delta NDCG@10| loss."""

    def __init__(
        self,
        label_smoothing: float = 0.05,
        h1_weight: float = 0.5,
        h1_top_k: int = 10,
    ) -> None:
        super().__init__()
        self.label_smoothing = float(label_smoothing)
        self.h1_weight = float(h1_weight)
        self.h1_top_k = int(h1_top_k)

    def forward(
        self,
        logits: torch.Tensor,
        f_rel: torch.Tensor,
        targets: torch.Tensor,
        cand_valid: torch.Tensor,
        g_pos: Optional[torch.Tensor] = None,
        cand_pos: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        amp_dev = "cuda" if logits.device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=amp_dev, enabled=False):
            logits_f32 = logits.float()
            f_rel_f32 = f_rel.float()
            valid = cand_valid.bool()
            valid_f = valid.float()
            y = (targets.float() > 0.5).float() * valid_f  # [B, M]

            bsz, m_max = valid.shape
            n_valid = valid_f.sum(dim=1)  # [B]
            n_pos = y.sum(dim=1)          # [B]
            has_pos = (n_pos > 0.5) & (n_valid > 0.5)

            # ---- 1. ListSoftmax with label smoothing over valid candidates ----
            safe_valid = valid.clone()
            empty_row = ~valid.any(dim=1)
            safe_valid[:, 0] = safe_valid[:, 0] | empty_row

            masked_logits = logits_f32.masked_fill(~safe_valid, float("-inf"))
            log_probs = F.log_softmax(masked_logits, dim=-1)
            # Zero out invalid positions via torch.where so 0 * (-inf) = NaN can never happen!
            safe_log_probs = torch.where(valid, log_probs, torch.zeros_like(log_probs))

            p_pos = y / n_pos.clamp_min(1.0).unsqueeze(1)
            p_uni = valid_f / n_valid.clamp_min(1.0).unsqueeze(1)
            q_smooth = (1.0 - self.label_smoothing) * p_pos + self.label_smoothing * p_uni

            per_feed_list = -(q_smooth * safe_log_probs).sum(dim=-1)  # [B]
            has_pos_f = has_pos.float()
            loss_list = (per_feed_list * has_pos_f).sum() / has_pos_f.sum().clamp_min(1.0)

            # ---- 2. H1 Top-K Hard-Negative |Delta NDCG@10| pairwise loss ----
            pos_mask = valid & (y > 0.5)
            neg_mask = valid & (y <= 0.5)
            has_both = pos_mask.any(dim=1) & neg_mask.any(dim=1)

            if self.h1_weight > 0.0 and m_max >= 2:
                k_neg = min(self.h1_top_k, m_max)
                f_rel_det = f_rel_f32.detach()

                # Detached current ranks of f_rel among valid candidates (0 = highest)
                rank_scores = f_rel_det.masked_fill(~valid, float("-inf"))
                order = torch.argsort(rank_scores, dim=-1, descending=True)
                ranks = torch.empty_like(order)
                arange_m = torch.arange(m_max, device=f_rel_f32.device).unsqueeze(0).expand(bsz, m_max)
                ranks.scatter_(1, order, arange_m)

                # Discount table truncated at top-10 for |Delta NDCG@10|
                disc_table = 1.0 / torch.log2(
                    torch.arange(2, m_max + 2, device=f_rel_f32.device, dtype=torch.float32)
                )
                disc_at10 = disc_table.clone()
                if m_max > 10:
                    disc_at10[10:] = 0.0

                cum_idcg10 = torch.cat(
                    [torch.zeros(1, device=f_rel_f32.device, dtype=torch.float32), torch.cumsum(disc_at10, dim=0)]
                )
                n_pos_long = pos_mask.long().sum(dim=1).clamp(0, m_max)
                idcg10 = cum_idcg10[n_pos_long].clamp_min(1e-6)  # [B]
                item_disc10 = disc_at10[ranks] * valid_f         # [B, M]

                # Select top-K hard negatives per feed by detached f_rel
                neg_scores_det = f_rel_det.masked_fill(~neg_mask, float("-inf"))
                top_neg_vals, top_neg_idx = torch.topk(neg_scores_det, k=k_neg, dim=-1)  # [B, K]
                top_neg_valid = torch.isfinite(top_neg_vals)  # [B, K]

                # Position examination weight: clip(sigmoid(g_pos.detach()), 0.1, 1.0)
                if g_pos is not None:
                    w_exam = torch.clamp(torch.sigmoid(g_pos.detach().float()), 0.1, 1.0)
                elif cand_pos is not None:
                    w_exam = torch.clamp(
                        1.0 / torch.log2(cand_pos.float().clamp_min(0.0) + 2.0),
                        0.1,
                        1.0,
                    )
                else:
                    w_exam = torch.ones_like(f_rel_f32)

                neg_f_rel = f_rel_f32.gather(1, top_neg_idx)         # [B, K]
                neg_disc10 = item_disc10.gather(1, top_neg_idx)      # [B, K]
                neg_w_exam = w_exam.gather(1, top_neg_idx)           # [B, K]

                # Pairwise logistic loss on relevance tower f_rel: [B, M, K]
                score_diff = f_rel_f32.unsqueeze(2) - neg_f_rel.unsqueeze(1)
                pair_loss = F.softplus(-score_diff)

                # |Delta NDCG@10(i+, j-)| * w_exam(pos_{j-})
                delta_ndcg10 = (item_disc10.unsqueeze(2) - neg_disc10.unsqueeze(1)).abs() / idcg10[:, None, None]
                pair_mask = (pos_mask.unsqueeze(2) & top_neg_valid.unsqueeze(1)).float()
                pair_weights = delta_ndcg10 * neg_w_exam.unsqueeze(1) * pair_mask

                per_feed_h1 = (pair_loss * pair_weights).sum(dim=(1, 2)) / n_pos.clamp_min(1.0)
                has_both_f = has_both.float()
                loss_h1 = (per_feed_h1 * has_both_f).sum() / has_both_f.sum().clamp_min(1.0)
            else:
                loss_h1 = f_rel_f32.sum() * 0.0

            total_loss = loss_list + self.h1_weight * loss_h1

        metrics = {
            "loss_total": total_loss.detach(),
            "loss_list": loss_list.detach(),
            "loss_h1": loss_h1.detach(),
            "n_active_feeds": has_pos_f.sum().detach(),
        }
        return total_loss, metrics


def count_parameters(model: nn.Module) -> int:
    """Return exact total number of parameters in model."""
    return sum(p.numel() for p in model.parameters())
