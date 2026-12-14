"""Track C Model Architecture (`HSTUDCNSetRanker`), `DCNv2CrossNet`, and `ApproxNDCGLoss`.

Architecture (~59.94M parameters in default config, native `bf16` + `fp32` DCNv2/logits/loss):
1. `hist_encoder`: Canonical `HSTUHistoryEncoder` (`d=512, 6 layers, 8 heads`, `strict=True`
   compatible with Track E `data/tE/pretrained_hist_hstu.pt`).
2. 3 HSTU pooled summaries (`last_valid`, `mean_valid`, `recency_exp_weighted`) projected to
   `128d` for explicit candidate-HSTU cosine/dot similarity + global summary conditioning +
   2 layers of Candidate-History Cross-Attention (`d=768, 12 heads, SwiGLU d_ff=2048`) with
   a learnable `null_hist_token` appended to K/V for 100% NaN-free `H == 0` handling.
3. Explicit Multiplicative Interactions (`DCNv2CrossNet`, 3 cross layers in `float32` +
   parallel Deep MLP at `d_dcn=512` + fusion MLP -> `d_set=768`).
4. `SetRank` Feed Encoder (4 layers Pre-LN Transformer, `d_set=768, 12 heads, SwiGLU d_ff=2048`)
   with permutation-equivariant pairwise `sim_bias` (cosine of 128d `cand_emb` zeroed on `-1`
   + same-category indicator).
5. Dual-Tower Position Debiasing (`f_rel` with DCNv2 skip + `g_pos(pos, M)` MLP with
   `dropout=0.4` active ONLY when `use_pos_tower=True`, strictly disabled on `val`/`test`).
6. `ApproxNDCGLoss` in `float32` with temperature annealing `tau: 1.0 -> 0.25` +
   `0.2 * ListSoftmax` (label smoothing `0.02`).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

try:
    from src.tC_hstu_ranker.history_encoder import HSTUHistoryEncoder
except ImportError:
    from history_encoder import HSTUHistoryEncoder


NUM_DENSE_FEATURES = 34


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network (`down(silu(gate(x)) * up(x))`)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


class DCNv2CrossNet(nn.Module):
    """Explicit multiplicative cross network (`x_{l+1} = LN(x_l + x_0 * (W_l x_l + b_l))`) in `float32`."""

    def __init__(
        self,
        d_in: int = 512,
        n_layers: int = 3,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_layers = n_layers
        self.cross_layers = nn.ModuleList([nn.Linear(d_in, d_in) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_in) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)

        for lin in self.cross_layers:
            nn.init.xavier_uniform_(lin.weight, gain=0.1)
            nn.init.zeros_(lin.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x0 = x.to(torch.float32)
            xl = x0
            for lin, norm in zip(self.cross_layers, self.norms):
                cross = x0 * lin(xl)
                xl = norm(xl + self.drop(cross))
            return xl


class CandidateHistoryCrossAttnLayer(nn.Module):
    """Pre-LN Candidate-to-History Cross-Attention + SwiGLU FFN."""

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
        self.attn_drop = dropout

        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        kv: torch.Tensor,
        kv_valid: torch.Tensor,
        cand_valid: torch.Tensor,
    ) -> torch.Tensor:
        bsz, m_len, dim = x.shape
        kv_len = kv.size(1)

        q = self.q_proj(self.norm_q(x))
        k, v = self.kv_proj(self.norm_kv(kv)).chunk(2, dim=-1)

        q = q.view(bsz, m_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(bsz, kv_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(bsz, kv_len, self.n_heads, self.d_head).transpose(1, 2)

        # kv_valid[:, 0] is ALWAYS True (learnable null_hist_token) -> 100% NaN-free for H == 0
        attn_mask = kv_valid[:, None, None, :]  # [B, 1, 1, 1 + L] bool (True = attend)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, m_len, dim)
        x = x + self.drop(self.out_proj(out))
        x = x + self.drop(self.ffn(self.norm_ff(x)))
        return x * cand_valid.unsqueeze(-1).to(x.dtype)


class SetRankLayer(nn.Module):
    """Permutation-equivariant Pre-LN Self-Attention layer with pairwise `sim_bias`."""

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
        self.attn_drop = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.pair_bias = nn.Sequential(
            nn.Linear(3, 16),
            nn.GELU(),
            nn.Linear(16, n_heads),
        )
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        pair_feat: torch.Tensor,
        cand_valid: torch.Tensor,
    ) -> torch.Tensor:
        bsz, m_len, dim = x.shape

        q, k, v = self.qkv_proj(self.norm1(x)).chunk(3, dim=-1)
        q = q.view(bsz, m_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(bsz, m_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(bsz, m_len, self.n_heads, self.d_head).transpose(1, 2)

        sim_bias = self.pair_bias(pair_feat.to(q.dtype)).permute(0, 3, 1, 2)  # [B, H, M, M]
        has_any_valid = cand_valid.any(dim=1, keepdim=True)  # [B, 1]
        safe_key_valid = cand_valid | (~has_any_valid)
        attn_bias = sim_bias.masked_fill(~safe_key_valid[:, None, None, :], -1e9).to(q.dtype)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, m_len, dim)
        x = x + self.drop(self.out_proj(out))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x * cand_valid.unsqueeze(-1).to(x.dtype)


class PositionDebiasTower(nn.Module):
    """Training-only position debiasing tower `g_pos(pos, M)` in `float32` (`dropout=0.4`)."""

    def __init__(
        self,
        max_pos: int = 300,
        emb_dim: int = 32,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.max_pos = max_pos
        self.pos_emb = nn.Embedding(max_pos + 1, emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim + 3, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        cand_pos: torch.Tensor,
        cand_len: torch.Tensor,
        cand_valid: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=cand_pos.device.type, enabled=False):
            pos_clamped = cand_pos.to(torch.long).clamp(0, self.max_pos)
            pos_f = pos_clamped.clamp(0, self.max_pos - 1).to(torch.float32)
            m_f = cand_len.to(torch.float32).clamp(min=1.0).unsqueeze(1)  # [B, 1]

            p_emb = self.pos_emb(pos_clamped).to(torch.float32)  # [B, M, emb_dim]
            p_cont = torch.stack(
                [
                    pos_f / float(max(1, self.max_pos - 1)),
                    torch.log1p(pos_f) / math.log(float(self.max_pos + 1)),
                    pos_f / (m_f - 1.0).clamp(min=1.0),
                ],
                dim=-1,
            )  # [B, M, 3]
            bias = self.mlp(torch.cat([p_emb, p_cont], dim=-1)).squeeze(-1)
            return bias * cand_valid.to(torch.float32)


class HSTUDCNSetRanker(nn.Module):
    """Full Track C ranker: HSTU + DCNv2 + Candidate-History Cross-Attention + SetRank + Dual-Tower."""

    def __init__(
        self,
        d_hist: int = 512,
        n_hist_layers: int = 6,
        n_hist_heads: int = 8,
        d_dcn: int = 512,
        n_dcn_layers: int = 3,
        d_set: int = 768,
        n_cross_layers: int = 2,
        n_set_layers: int = 4,
        n_set_heads: int = 12,
        d_ff: int = 2048,
        item_emb_dim: int = 128,
        cat_vocab: int = 64,
        et_vocab: int = 16,
        src_vocab: int = 32,
        max_hist_len: int = 256,
        max_pos: int = 300,
        dropout: float = 0.05,
        pos_dropout: float = 0.4,
        hist_causal: bool = True,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.d_hist = d_hist
        self.d_dcn = d_dcn
        self.d_set = d_set
        self.item_emb_dim = item_emb_dim
        self.cat_vocab = cat_vocab
        self.max_hist_len = max_hist_len
        self.hist_causal = bool(hist_causal)
        self.grad_checkpoint = bool(grad_checkpoint)

        # 1. Canonical HSTU History Encoder (strict=True compatible with Track E)
        self.hist_encoder = HSTUHistoryEncoder(
            d_model=d_hist,
            n_layers=n_hist_layers,
            n_heads=n_hist_heads,
            item_emb_dim=item_emb_dim,
            cat_vocab=cat_vocab,
            et_vocab=et_vocab,
            src_vocab=src_vocab,
            max_len=max_hist_len,
            dropout=dropout,
            grad_checkpoint=grad_checkpoint,
        )

        # 2. HSTU sequence summaries + projection for Candidate-History Cross-Attention
        self.hstu_pool_proj = nn.ModuleList([nn.Linear(d_hist, item_emb_dim) for _ in range(3)])
        self.hstu_pool_to_set = nn.Sequential(
            nn.Linear(3 * d_hist, d_set),
            nn.LayerNorm(d_set),
        )
        self.hist_to_set = nn.Linear(d_hist, d_set)
        self.hist_to_set_norm = nn.LayerNorm(d_set)
        self.null_hist_token = nn.Parameter(torch.empty(1, 1, d_set))
        nn.init.normal_(self.null_hist_token, mean=0.0, std=0.02)

        # 3. Rich candidate vector + DCNv2 (CrossNet-3 + Parallel Deep MLP + Fusion)
        cand_emb_out = 256
        user_emb_out = 128
        cat_emb_out = 32
        self.cand_emb_proj = nn.Linear(item_emb_dim, cand_emb_out)
        self.user_emb_proj = nn.Linear(item_emb_dim, user_emb_out)
        self.cand_cat_emb = nn.Embedding(cat_vocab, cat_emb_out)
        self.dense_norm = nn.LayerNorm(NUM_DENSE_FEATURES)

        dcn_raw_dim = NUM_DENSE_FEATURES + cand_emb_out + user_emb_out + cat_emb_out
        self.dcn_in_proj = nn.Linear(dcn_raw_dim, d_dcn)
        self.dcn_in_norm = nn.LayerNorm(d_dcn)
        self.dcn_cross = DCNv2CrossNet(d_in=d_dcn, n_layers=n_dcn_layers, dropout=dropout)

        deep_hidden = 2 * d_dcn
        self.dcn_deep = nn.Sequential(
            nn.Linear(d_dcn, deep_hidden),
            nn.LayerNorm(deep_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(deep_hidden, deep_hidden),
            nn.LayerNorm(deep_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(deep_hidden, d_dcn),
            nn.LayerNorm(d_dcn),
            nn.GELU(),
        )
        fusion_hidden = 2 * d_set
        self.dcn_fusion = nn.Sequential(
            nn.Linear(2 * d_dcn, fusion_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, d_set),
            nn.LayerNorm(d_set),
        )

        # 4. Candidate-History Cross-Attention (2 layers)
        self.cross_attn_layers = nn.ModuleList(
            [
                CandidateHistoryCrossAttnLayer(d_set, n_set_heads, d_ff, dropout)
                for _ in range(n_cross_layers)
            ]
        )

        # 5. SetRank Feed Encoder (4 layers)
        self.set_layers = nn.ModuleList(
            [
                SetRankLayer(d_set, n_set_heads, d_ff, dropout)
                for _ in range(n_set_layers)
            ]
        )
        self.set_final_norm = nn.LayerNorm(d_set)

        # 6. Dual-Tower Head (strictly float32)
        rel_mid = max(16, d_set // 3)
        self.f_rel = nn.Sequential(
            nn.Linear(2 * d_set, d_set),
            nn.LayerNorm(d_set),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_set, rel_mid),
            nn.GELU(),
            nn.Linear(rel_mid, 1),
        )
        self.g_pos = PositionDebiasTower(max_pos=max_pos, emb_dim=32, dropout=pos_dropout)

        self._init_non_hist_weights(n_cross_layers + n_set_layers)

    def _init_non_hist_weights(self, total_attn_layers: int) -> None:
        nn.init.normal_(self.cand_cat_emb.weight, mean=0.0, std=0.02)
        res_std = 0.02 / math.sqrt(max(1, 2 * total_attn_layers))
        for blk in self.cross_attn_layers:
            nn.init.normal_(blk.out_proj.weight, mean=0.0, std=res_std)
            nn.init.zeros_(blk.out_proj.bias)
            nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=res_std)
        for blk in self.set_layers:
            nn.init.normal_(blk.out_proj.weight, mean=0.0, std=res_std)
            nn.init.zeros_(blk.out_proj.bias)
            nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.pair_bias[-1].weight, mean=0.0, std=1e-3)
            nn.init.zeros_(blk.pair_bias[-1].bias)
        nn.init.zeros_(self.f_rel[-1].bias)
        nn.init.normal_(self.g_pos.mlp[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.g_pos.mlp[-1].bias)

    def param_breakdown(self) -> Dict[str, int]:
        """Exact parameter count broken down by architectural component."""
        def _cnt(mod: Union[nn.Module, nn.Parameter]) -> int:
            if isinstance(mod, nn.Parameter):
                return int(mod.numel())
            return sum(int(p.numel()) for p in mod.parameters())

        return {
            "hist_encoder": _cnt(self.hist_encoder),
            "hstu_summaries_and_kv": (
                _cnt(self.hstu_pool_proj)
                + _cnt(self.hstu_pool_to_set)
                + _cnt(self.hist_to_set)
                + _cnt(self.hist_to_set_norm)
                + _cnt(self.null_hist_token)
            ),
            "dcn_and_cand_input": (
                _cnt(self.cand_emb_proj)
                + _cnt(self.user_emb_proj)
                + _cnt(self.cand_cat_emb)
                + _cnt(self.dense_norm)
                + _cnt(self.dcn_in_proj)
                + _cnt(self.dcn_in_norm)
                + _cnt(self.dcn_cross)
                + _cnt(self.dcn_deep)
                + _cnt(self.dcn_fusion)
            ),
            "cross_attn_layers": _cnt(self.cross_attn_layers),
            "set_rank_layers": _cnt(self.set_layers) + _cnt(self.set_final_norm),
            "dual_tower_head": _cnt(self.f_rel) + _cnt(self.g_pos),
            "total": _cnt(self),
        }

    def encode_history(
        self,
        hist_emb: torch.Tensor,
        hist_emb_valid: torch.Tensor,
        hist_cat: torch.Tensor,
        hist_et: torch.Tensor,
        hist_src: torch.Tensor,
        hist_age_pos: torch.Tensor,
        hist_valid: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Run `HSTUHistoryEncoder` and build pooled summaries + Cross-Attention K/V cache.

        Reused across all `K` permutations during Permutation TTA for exact equivalence and speed.
        """
        bsz = hist_valid.size(0)
        valid = hist_valid.to(torch.bool)
        hist_out = self.hist_encoder(
            hist_emb=hist_emb,
            hist_emb_valid=hist_emb_valid,
            hist_cat=hist_cat,
            hist_et=hist_et,
            hist_src=hist_src,
            hist_age_pos=hist_age_pos,
            hist_valid=valid,
            causal=self.hist_causal,
        )  # [B, L, d_hist]

        hist_len = valid.sum(dim=1)  # [B] long
        has_hist = hist_len > 0  # [B] bool
        has_hist_f32 = has_hist.to(torch.float32)
        valid_f32 = valid.to(torch.float32)

        # 3 pooled HSTU vectors (all strictly 0.0 when H == 0)
        hist_out_f32 = hist_out.to(torch.float32)
        last_idx = (hist_len - 1).clamp(min=0, max=max(0, hist_out.size(1) - 1))
        batch_idx = torch.arange(bsz, device=hist_out.device)
        h_last = hist_out_f32[batch_idx, last_idx] * has_hist_f32.unsqueeze(-1)

        h_mean = (
            (hist_out_f32 * valid_f32.unsqueeze(-1)).sum(dim=1)
            / hist_len.clamp(min=1).to(torch.float32).unsqueeze(-1)
        ) * has_hist_f32.unsqueeze(-1)

        age_f32 = hist_age_pos.to(torch.long).clamp(0, self.max_hist_len - 1).to(torch.float32)
        w_rec = torch.exp(-0.05 * age_f32) * valid_f32  # [B, L], newest (age=0) has weight 1.0
        w_sum = w_rec.sum(dim=1, keepdim=True).clamp(min=1e-6)
        h_rec = (hist_out_f32 * (w_rec / w_sum).unsqueeze(-1)).sum(dim=1) * has_hist_f32.unsqueeze(-1)

        # Project 3 pooled HSTU vectors to 128d for candidate cosine/dot similarity
        proj_dtype = self.hstu_pool_proj[0].weight.dtype
        pools = (h_last, h_mean, h_rec)
        pool_vecs_128 = torch.stack(
            [
                self.hstu_pool_proj[i](pools[i].to(proj_dtype)).to(torch.float32)
                * has_hist_f32.unsqueeze(-1)
                for i in range(3)
            ],
            dim=1,
        )  # [B, 3, 128] float32

        # Global HSTU summary conditioning vector (strictly 0 when H == 0)
        cat_pools = torch.cat(pools, dim=-1).to(self.hstu_pool_to_set[0].weight.dtype)
        hist_summary_set = self.hstu_pool_to_set(cat_pools) * has_hist.unsqueeze(-1).to(hist_out.dtype)

        # Cross-Attention K/V tokens with learnable null_hist_token at index 0
        hist_kv = self.hist_to_set_norm(self.hist_to_set(hist_out)) * valid.unsqueeze(-1).to(hist_out.dtype)
        null_tok = self.null_hist_token.to(hist_kv.dtype).expand(bsz, 1, -1)
        kv_tokens = torch.cat([null_tok, hist_kv], dim=1)  # [B, 1 + L, d_set]
        kv_valid = torch.cat(
            [torch.ones((bsz, 1), dtype=torch.bool, device=valid.device), valid],
            dim=1,
        )  # [B, 1 + L] bool

        emb_valid_in_hist = (hist_emb_valid.to(torch.float32) * valid_f32).sum(dim=1)
        hist_valid_share = (
            emb_valid_in_hist / hist_len.clamp(min=1).to(torch.float32)
        ) * has_hist_f32

        return {
            "pool_vecs_128": pool_vecs_128,
            "hist_summary_set": hist_summary_set,
            "kv_tokens": kv_tokens,
            "kv_valid": kv_valid,
            "hist_len": hist_len,
            "has_hist": has_hist,
            "hist_valid_share": hist_valid_share,
            "hist_cat": hist_cat.to(torch.long).clamp(0, self.cat_vocab - 1),
            "hist_valid": valid,
        }

    def _build_dense_and_pair_features(
        self,
        cand_emb: torch.Tensor,
        cand_emb_valid: torch.Tensor,
        cand_cat: torch.Tensor,
        cand_f1_f5: torch.Tensor,
        cand_valid: torch.Tensor,
        user_emb: torch.Tensor,
        is_anon_user: torch.Tensor,
        hist_cache: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build 34d permutation-equivariant candidate dense features & 3d pairwise features in `float32`."""
        with torch.amp.autocast(device_type=cand_f1_f5.device.type, enabled=False):
            bsz, m_len = cand_valid.shape
            valid = cand_valid.to(torch.bool)
            valid_f = valid.to(torch.float32)  # [B, M]
            valid_f3 = valid_f.unsqueeze(-1)  # [B, M, 1]

            m_cnt_long = valid.sum(dim=1)  # [B]
            m_cnt_f = m_cnt_long.to(torch.float32).unsqueeze(1)  # [B, 1]
            has_any_cand = m_cnt_long.unsqueeze(1) > 0  # [B, 1]

            f15 = cand_f1_f5.to(torch.float32) * valid_f3  # [B, M, 5]

            # Per-feed z-score of f1..f5 (permutation-equivariant, NaN-free)
            cnt_3 = m_cnt_f.clamp(min=1.0).unsqueeze(-1)  # [B, 1, 1]
            mu = f15.sum(dim=1, keepdim=True) / cnt_3
            var = (((f15 - mu) ** 2) * valid_f3).sum(dim=1, keepdim=True) / cnt_3
            sd = torch.sqrt(var.clamp(min=0.0) + 1e-6)
            f15_z = ((f15 - mu) / sd).clamp(-5.0, 5.0) * valid_f3  # [B, M, 5]

            # Per-feed exact mid-rank percentile of f1..f5 (strictly permutation-equivariant on ties)
            valid_j = valid[:, None, :]  # [B, 1, M]
            m_denom = (m_cnt_f - 1.0).clamp(min=1.0)
            pct_cols = []
            for col in range(5):
                v = f15[:, :, col]
                less = ((v[:, None, :] < v[:, :, None]) & valid_j).sum(dim=-1).to(torch.float32)
                equal = ((v[:, None, :] == v[:, :, None]) & valid_j).sum(dim=-1).to(torch.float32)
                mid_rank = less + 0.5 * (equal - 1.0).clamp(min=0.0)
                pct = torch.where(m_cnt_f > 1.0, mid_rank / m_denom, torch.full_like(mid_rank, 0.5))
                pct_cols.append(pct * valid_f)
            f15_pct = torch.stack(pct_cols, dim=-1)  # [B, M, 5]

            # Explicit f4 (monotonic item age) and f5 (decaying freshness) interactions
            f1 = f15[:, :, 0]
            f2 = f15[:, :, 1]
            f4 = f15[:, :, 3]
            f5 = f15[:, :, 4]

            f4_for_sort = f4.masked_fill(~valid, float("inf"))
            f4_sorted, _ = torch.sort(f4_for_sort, dim=1)
            lo = ((m_cnt_long - 1) // 2).clamp(min=0, max=max(0, m_len - 1))
            hi = (m_cnt_long // 2).clamp(min=0, max=max(0, m_len - 1))
            batch_idx = torch.arange(bsz, device=f4.device)
            feed_med_f4 = 0.5 * (f4_sorted[batch_idx, lo] + f4_sorted[batch_idx, hi])
            feed_med_f4 = torch.where(
                m_cnt_long > 0, feed_med_f4, torch.zeros_like(feed_med_f4)
            ).unsqueeze(1)
            f4_minus_med = (f4 - feed_med_f4) * valid_f

            f4_for_max = f4.masked_fill(~valid, -1e9)
            feed_max_f4 = f4_for_max.max(dim=1, keepdim=True).values
            feed_max_f4 = torch.where(has_any_cand, feed_max_f4, torch.zeros_like(feed_max_f4))
            f4_minus_max = (f4 - feed_max_f4) * valid_f

            f4_x_f5 = (f4 * f5) * valid_f
            f1_x_f4 = (f1 * f4) * valid_f
            f2_is_zero = ((f2 == 0.0) & valid).to(torch.float32)

            # User / embedding similarity features (strictly masked on emb_idx == -1)
            c_emb_valid = cand_emb_valid.to(torch.float32) * valid_f  # [B, M]
            c_emb_f32 = cand_emb.to(torch.float32) * c_emb_valid.unsqueeze(-1)  # [B, M, 128]
            u_emb_f32 = user_emb.to(torch.float32)  # [B, 128]

            c_norm = c_emb_f32.norm(dim=-1)  # [B, M]
            u_norm = u_emb_f32.norm(dim=-1, keepdim=True)  # [B, 1]
            u_valid = (u_norm > 1e-6).to(torch.float32)
            cos_cu = (
                (c_emb_f32 * u_emb_f32.unsqueeze(1)).sum(dim=-1)
                / (c_norm * u_norm).clamp(min=1e-6)
            ).clamp(-1.0, 1.0) * c_emb_valid * u_valid

            # Cosine & scaled dot similarity with 3 projected HSTU pooled summaries
            pool_128 = hist_cache["pool_vecs_128"].to(torch.float32)  # [B, 3, 128]
            has_hist_f = hist_cache["has_hist"].to(torch.float32).unsqueeze(1)  # [B, 1]
            sim_mask = (c_emb_valid * has_hist_f).unsqueeze(-1)  # [B, M, 1]

            raw_dots = torch.einsum("bmd,bkd->bmk", c_emb_f32, pool_128)  # [B, M, 3]
            hstu_dot = (raw_dots / math.sqrt(float(self.item_emb_dim))).clamp(-10.0, 10.0) * sim_mask
            pool_norms = pool_128.norm(dim=-1).unsqueeze(1)  # [B, 1, 3]
            hstu_cos = (
                raw_dots / (c_norm.unsqueeze(-1) * pool_norms).clamp(min=1e-6)
            ).clamp(-1.0, 1.0) * sim_mask

            # Feed / history context scalars broadcast over candidates
            anon_feat = is_anon_user.to(torch.float32).unsqueeze(1).expand(bsz, m_len) * valid_f
            hist_val_share = hist_cache["hist_valid_share"].unsqueeze(1).expand(bsz, m_len) * valid_f
            has_hist_feat = has_hist_f.expand(bsz, m_len) * valid_f
            log1p_m = (torch.log1p(m_cnt_f) / math.log(301.0)).expand(bsz, m_len) * valid_f
            log1p_h = (
                torch.log1p(hist_cache["hist_len"].to(torch.float32)).unsqueeze(1) / math.log(257.0)
            ).expand(bsz, m_len) * valid_f

            # Fraction of valid history events sharing candidate's category
            cat_clamped = cand_cat.to(torch.long).clamp(0, self.cat_vocab - 1)
            hist_cat = hist_cache["hist_cat"]
            hist_valid = hist_cache["hist_valid"]
            if hist_cat.size(1) > 0:
                cat_match = (cat_clamped[:, :, None] == hist_cat[:, None, :]) & hist_valid[:, None, :]
                cat_hist_share = (
                    cat_match.sum(dim=-1).to(torch.float32)
                    / hist_cache["hist_len"].clamp(min=1).to(torch.float32).unsqueeze(1)
                ) * has_hist_f * valid_f
            else:
                cat_hist_share = torch.zeros_like(valid_f)

            dense = torch.cat(
                [
                    f15,                        # 5
                    f15_z,                      # 5
                    f15_pct,                    # 5
                    f4_minus_med.unsqueeze(-1), # 1
                    f4_minus_max.unsqueeze(-1), # 1
                    f4_x_f5.unsqueeze(-1),      # 1
                    f1_x_f4.unsqueeze(-1),      # 1
                    f2_is_zero.unsqueeze(-1),   # 1
                    anon_feat.unsqueeze(-1),    # 1
                    cos_cu.unsqueeze(-1),       # 1
                    c_emb_valid.unsqueeze(-1),  # 1
                    hist_val_share.unsqueeze(-1),  # 1
                    has_hist_feat.unsqueeze(-1),   # 1
                    hstu_cos,                   # 3
                    hstu_dot,                   # 3
                    log1p_m.unsqueeze(-1),      # 1
                    log1p_h.unsqueeze(-1),      # 1
                    cat_hist_share.unsqueeze(-1),  # 1
                ],
                dim=-1,
            )  # [B, M, 34]

            # Pairwise SetRank bias features: [pair_cos, pair_both_emb, pair_same_cat]
            c_unit = (c_emb_f32 / c_norm.unsqueeze(-1).clamp(min=1e-6)) * c_emb_valid.unsqueeze(-1)
            pair_both_emb = c_emb_valid[:, :, None] * c_emb_valid[:, None, :]
            pair_cos = torch.bmm(c_unit, c_unit.transpose(1, 2)).clamp(-1.0, 1.0) * pair_both_emb
            pair_valid = valid[:, :, None] & valid[:, None, :]
            pair_same_cat = (
                (cat_clamped[:, :, None] == cat_clamped[:, None, :]) & pair_valid
            ).to(torch.float32)
            pair_feat = torch.stack([pair_cos, pair_both_emb, pair_same_cat], dim=-1)  # [B, M, M, 3]

            return dense, pair_feat

    def score_candidates(
        self,
        cand_emb: torch.Tensor,
        cand_emb_valid: torch.Tensor,
        cand_cat: torch.Tensor,
        cand_f1_f5: torch.Tensor,
        cand_valid: torch.Tensor,
        user_emb: torch.Tensor,
        is_anon_user: torch.Tensor,
        hist_cache: Dict[str, torch.Tensor],
        cand_pos: Optional[torch.Tensor] = None,
        use_pos_tower: bool = False,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Score candidates given pre-encoded history cache. Logits are ALWAYS `float32`."""
        bsz, m_len = cand_valid.shape
        valid = cand_valid.to(torch.bool)
        valid_f32 = valid.to(torch.float32)
        cand_len = valid.sum(dim=1)

        dense, pair_feat = self._build_dense_and_pair_features(
            cand_emb=cand_emb,
            cand_emb_valid=cand_emb_valid,
            cand_cat=cand_cat,
            cand_f1_f5=cand_f1_f5,
            cand_valid=valid,
            user_emb=user_emb,
            is_anon_user=is_anon_user,
            hist_cache=hist_cache,
        )

        # Candidate input fusion -> DCNv2 (CrossNet-3 in fp32 + parallel Deep MLP) -> d_set
        w_dtype = self.cand_emb_proj.weight.dtype
        c_emb_mask = (cand_emb_valid.to(torch.float32) * valid_f32).unsqueeze(-1)
        c_emb_h = self.cand_emb_proj(cand_emb.to(w_dtype) * c_emb_mask.to(w_dtype))
        u_emb_h = self.user_emb_proj(user_emb.to(w_dtype)).unsqueeze(1).expand(bsz, m_len, -1)
        cat_h = self.cand_cat_emb(cand_cat.to(torch.long).clamp(0, self.cat_vocab - 1)).to(c_emb_h.dtype)

        with torch.amp.autocast(device_type=dense.device.type, enabled=False):
            dense_h = self.dense_norm(dense)

        dcn_raw = torch.cat([dense_h.to(c_emb_h.dtype), c_emb_h, u_emb_h, cat_h], dim=-1)
        dcn_in = self.dcn_in_norm(self.dcn_in_proj(dcn_raw)) * valid.unsqueeze(-1).to(c_emb_h.dtype)

        cross_out = self.dcn_cross(dcn_in)  # float32
        deep_out = self.dcn_deep(dcn_in)
        cand_dcn = self.dcn_fusion(torch.cat([cross_out.to(deep_out.dtype), deep_out], dim=-1))
        cand_dcn = cand_dcn * valid.unsqueeze(-1).to(cand_dcn.dtype)

        # Combine with global HSTU summary + 2 layers Candidate-History Cross-Attention
        x = (cand_dcn + hist_cache["hist_summary_set"].to(cand_dcn.dtype).unsqueeze(1)) * valid.unsqueeze(-1).to(cand_dcn.dtype)
        kv_tokens = hist_cache["kv_tokens"].to(x.dtype)
        kv_valid = hist_cache["kv_valid"]
        for layer in self.cross_attn_layers:
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                x = checkpoint(layer, x, kv_tokens, kv_valid, valid, use_reentrant=False)
            else:
                x = layer(x, kv_tokens, kv_valid, valid)

        # 4 layers SetRank permutation-equivariant self-attention
        for layer in self.set_layers:
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                x = checkpoint(layer, x, pair_feat, valid, use_reentrant=False)
            else:
                x = layer(x, pair_feat, valid)

        set_out = self.set_final_norm(x) * valid.unsqueeze(-1).to(x.dtype)

        # Dual-Tower Head strictly in float32
        with torch.amp.autocast(device_type=set_out.device.type, enabled=False):
            rel_in = torch.cat([set_out.to(torch.float32), cand_dcn.to(torch.float32)], dim=-1)
            rel_logits = self.f_rel(rel_in).squeeze(-1) * valid_f32

            if use_pos_tower:
                if cand_pos is None:
                    raise ValueError("use_pos_tower=True requires cand_pos to be provided.")
                pos_bias = self.g_pos(cand_pos, cand_len, valid)
                total_logits = (rel_logits + pos_bias) * valid_f32
            else:
                pos_bias = torch.zeros_like(rel_logits)
                total_logits = rel_logits

        if return_components:
            return total_logits, rel_logits, pos_bias
        return total_logits

    def forward(
        self,
        batch: Optional[Dict[str, torch.Tensor]] = None,
        *,
        hist_emb: Optional[torch.Tensor] = None,
        hist_emb_valid: Optional[torch.Tensor] = None,
        hist_cat: Optional[torch.Tensor] = None,
        hist_et: Optional[torch.Tensor] = None,
        hist_src: Optional[torch.Tensor] = None,
        hist_age_pos: Optional[torch.Tensor] = None,
        hist_valid: Optional[torch.Tensor] = None,
        cand_emb: Optional[torch.Tensor] = None,
        cand_emb_valid: Optional[torch.Tensor] = None,
        cand_cat: Optional[torch.Tensor] = None,
        cand_f1_f5: Optional[torch.Tensor] = None,
        cand_valid: Optional[torch.Tensor] = None,
        user_emb: Optional[torch.Tensor] = None,
        is_anon_user: Optional[torch.Tensor] = None,
        cand_pos: Optional[torch.Tensor] = None,
        use_pos_tower: bool = False,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Full forward pass accepting either a collated `batch` dict or explicit tensors."""
        if batch is not None:
            hist_emb = batch["hist_emb"]
            hist_emb_valid = batch["hist_emb_valid"]
            hist_cat = batch["hist_cat"]
            hist_et = batch["hist_et"]
            hist_src = batch["hist_src"]
            hist_age_pos = batch["hist_age_pos"]
            hist_valid = batch["hist_valid"]
            cand_emb = batch["cand_emb"]
            cand_emb_valid = batch["cand_emb_valid"]
            cand_cat = batch["cand_cat"]
            cand_f1_f5 = batch["cand_f1_f5"]
            cand_valid = batch["cand_valid"]
            user_emb = batch["user_emb"]
            is_anon_user = batch["is_anon_user"]
            if cand_pos is None and use_pos_tower:
                cand_pos = batch.get("cand_pos")

        hist_cache = self.encode_history(
            hist_emb=hist_emb,
            hist_emb_valid=hist_emb_valid,
            hist_cat=hist_cat,
            hist_et=hist_et,
            hist_src=hist_src,
            hist_age_pos=hist_age_pos,
            hist_valid=hist_valid,
        )
        return self.score_candidates(
            cand_emb=cand_emb,
            cand_emb_valid=cand_emb_valid,
            cand_cat=cand_cat,
            cand_f1_f5=cand_f1_f5,
            cand_valid=cand_valid,
            user_emb=user_emb,
            is_anon_user=is_anon_user,
            hist_cache=hist_cache,
            cand_pos=cand_pos,
            use_pos_tower=use_pos_tower,
            return_components=return_components,
        )


def get_tau(
    step: int,
    total_steps: int,
    stable_end: Optional[int] = None,
    tau_start: float = 1.0,
    tau_end: float = 0.25,
    schedule: str = "cosine",
) -> float:
    """Anneal ApproxNDCG temperature `tau` from `tau_start` to `tau_end`, reaching `tau_end` in cooldown."""
    if total_steps <= 1:
        return float(tau_end)
    anneal_end = max(1, int(round(total_steps * 0.80))) if stable_end is None else max(1, int(stable_end))
    progress = min(1.0, max(0.0, float(step) / float(anneal_end)))
    if schedule == "linear":
        return float(tau_start + (tau_end - tau_start) * progress)
    if schedule == "cosine":
        return float(tau_end + 0.5 * (tau_start - tau_end) * (1.0 + math.cos(math.pi * progress)))
    raise ValueError(f"Unknown tau schedule: {schedule!r}")


class ApproxNDCGLoss(nn.Module):
    """Smooth differentiable ApproxNDCG + stabilized ListSoftmax loss, strictly in `float32`.

    For valid candidates `i, j`:
        r_hat_i = 1 + sum_{j != i, valid(j)} sigmoid(clamp((s_j - s_i) / tau, -30, 30))
        DCG_hat = sum_i y_i / log2(1 + r_hat_i)
        loss_approx = mean_{feeds with >=1 pos}(1 - DCG_hat / IDCG)
        total_loss = loss_approx + list_softmax_weight * loss_list_softmax
    """

    def __init__(
        self,
        list_softmax_weight: float = 0.2,
        label_smoothing: float = 0.02,
    ) -> None:
        super().__init__()
        self.list_softmax_weight = float(list_softmax_weight)
        self.label_smoothing = float(label_smoothing)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        cand_valid: torch.Tensor,
        tau: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            s = logits.to(torch.float32)
            valid = cand_valid.to(torch.bool)
            valid_f = valid.to(torch.float32)
            y = targets.to(torch.float32) * valid_f

            bsz, m_len = s.shape
            n_pos = y.sum(dim=1)  # [B]
            n_valid = valid_f.sum(dim=1)  # [B]
            active = n_pos > 0.5  # feeds with >= 1 positive
            n_active = active.to(torch.float32).sum()

            s_safe = torch.where(valid, s, torch.zeros_like(s))

            if not bool(active.any().item()):
                zero = (s_safe * 0.0).sum()
                return zero, {
                    "loss_total": 0.0,
                    "loss_approx": 0.0,
                    "loss_list": 0.0,
                    "approx_ndcg": 1.0,
                    "active_feeds": 0.0,
                }

            # 1. ApproxNDCG in float32
            inv_tau = 1.0 / max(float(tau), 1e-4)
            # diff[b, i, j] = (s[b, j] - s[b, i]) / tau
            diff = ((s_safe[:, None, :] - s_safe[:, :, None]) * inv_tau).clamp(-30.0, 30.0)
            eye = torch.eye(m_len, dtype=torch.bool, device=s.device).unsqueeze(0)
            pair_mask = valid[:, :, None] & valid[:, None, :] & (~eye)
            probs = torch.sigmoid(diff) * pair_mask.to(torch.float32)
            r_hat = 1.0 + probs.sum(dim=-1)  # [B, M] >= 1.0

            discount_hat = 1.0 / torch.log2(1.0 + r_hat)
            dcg_hat = (y * discount_hat).sum(dim=1)  # [B]

            # Exact IDCG per feed (binary gain y_i = 2^{y_i} - 1, matching eval_ndcg.py)
            y_sorted, _ = torch.sort(y, dim=1, descending=True)
            ideal_ranks = torch.arange(1, m_len + 1, dtype=torch.float32, device=s.device)
            ideal_discounts = 1.0 / torch.log2(1.0 + ideal_ranks)
            idcg = (y_sorted * ideal_discounts.unsqueeze(0)).sum(dim=1)

            approx_ndcg = dcg_hat / idcg.clamp(min=1e-8)
            loss_approx_feed = torch.where(active, 1.0 - approx_ndcg, torch.zeros_like(approx_ndcg))
            denom = n_active.clamp(min=1.0)
            loss_approx = loss_approx_feed.sum() / denom

            # 2. ListSoftmax stabilization with label smoothing (zero-safe, no 0 * -inf NaN)
            p_pos = y / n_pos.clamp(min=1.0).unsqueeze(1)
            p_uni = valid_f / n_valid.clamp(min=1.0).unsqueeze(1)
            q = (1.0 - self.label_smoothing) * p_pos + self.label_smoothing * p_uni

            s_for_max = torch.where(valid, s_safe, torch.full_like(s_safe, -1e9))
            s_max = s_for_max.max(dim=1, keepdim=True).values
            s_shifted = torch.where(valid, s_safe - s_max, torch.zeros_like(s_safe))
            exp_s = torch.exp(s_shifted.clamp(-80.0, 0.0)) * valid_f
            log_z = torch.log(exp_s.sum(dim=1, keepdim=True).clamp(min=1e-12))
            log_prob = (s_shifted - log_z) * valid_f

            ce_feed = -(q * log_prob).sum(dim=1)
            loss_list_feed = torch.where(active, ce_feed, torch.zeros_like(ce_feed))
            loss_list = loss_list_feed.sum() / denom

            total_loss = loss_approx + self.list_softmax_weight * loss_list
            mean_approx_ndcg = (torch.where(active, approx_ndcg, torch.zeros_like(approx_ndcg)).sum() / denom).item()

            metrics = {
                "loss_total": float(total_loss.detach().item()),
                "loss_approx": float(loss_approx.detach().item()),
                "loss_list": float(loss_list.detach().item()),
                "approx_ndcg": float(mean_approx_ndcg),
                "active_feeds": float(n_active.detach().item()),
            }
            return total_loss, metrics
