"""Comprehensive unit tests for Wave 1 Track C (`tC_hstu_ranker`).

Covers:
(a) `g_pos` strictly disabled on val/test (`use_pos_tower=False`);
(b) `ApproxNDCG` gradients finite & push positives above negatives in `bf16` autocast + `fp32` loss;
(c) `H == 0`, `emb_idx == -1`, `user_id == 0`, 0-positive feed safety;
(d) Candidate permutation equivariance on val;
(e) Default `HSTUDCNSetRanker` param count in `[50M, 100M]`;
(f) `soup_5` + Permutation TTA (`K=6`) + 0 `float32` ties check via `src/eval_ndcg.py`;
(g) Track E `strict=True` contract on `HSTUHistoryEncoder` + causal invariance + dataset `old -> new` reversal.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Dict

import numpy as np
import torch

try:
    from src.eval_ndcg import (
        ValMeta,
        compute_feed_ndcg,
        count_float32_ties,
        evaluate_predictions,
    )
    from src.tC_hstu_ranker.dataset import (
        AvitoMemmapDataset,
        LengthBucketedDDPBatchSampler,
        collate_feeds,
        load_val_meta,
    )
    from src.tC_hstu_ranker.history_encoder import (
        HSTUHistoryEncoder,
        load_pretrained_hstu_weights,
    )
    from src.tC_hstu_ranker.model import ApproxNDCGLoss, HSTUDCNSetRanker, get_tau
    from src.tC_hstu_ranker.train import (
        break_exact_float32_ties,
        build_model_soup,
        predict_batch_with_tta,
        predict_split,
    )
except ImportError:
    from eval_ndcg import (
        ValMeta,
        compute_feed_ndcg,
        count_float32_ties,
        evaluate_predictions,
    )
    from dataset import (
        AvitoMemmapDataset,
        LengthBucketedDDPBatchSampler,
        collate_feeds,
        load_val_meta,
    )
    from history_encoder import HSTUHistoryEncoder, load_pretrained_hstu_weights
    from model import ApproxNDCGLoss, HSTUDCNSetRanker, get_tau
    from train import (
        break_exact_float32_ties,
        build_model_soup,
        predict_batch_with_tta,
        predict_split,
    )


def _make_small_model() -> HSTUDCNSetRanker:
    """Fast compact config exercising 100% of HSTUDCNSetRanker code paths."""
    return HSTUDCNSetRanker(
        d_hist=64,
        n_hist_layers=2,
        n_hist_heads=4,
        d_dcn=64,
        n_dcn_layers=3,
        d_set=64,
        n_cross_layers=2,
        n_set_layers=2,
        n_set_heads=4,
        d_ff=128,
        dropout=0.0,
        pos_dropout=0.4,
        hist_causal=True,
    )


def _make_synthetic_batch(
    bsz: int = 4,
    m_max: int = 12,
    h_max: int = 10,
    seed: int = 42,
    include_edge_cases: bool = False,
) -> Dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    cand_lens = torch.tensor([m_max if b == 0 else max(5, m_max - b * 2) for b in range(bsz)], dtype=torch.int64)
    hist_lens = torch.tensor([0 if (include_edge_cases and b in (0, 1)) else max(1, h_max - b) for b in range(bsz)], dtype=torch.int64)
    l_dim = max(1, int(hist_lens.max().item()))

    cand_valid = torch.zeros((bsz, m_max), dtype=torch.bool)
    hist_valid = torch.zeros((bsz, l_dim), dtype=torch.bool)
    cand_pos = torch.full((bsz, m_max), 300, dtype=torch.int64)
    cand_target = torch.zeros((bsz, m_max), dtype=torch.float32)

    for b in range(bsz):
        m = int(cand_lens[b])
        h = int(hist_lens[b])
        cand_valid[b, :m] = True
        cand_pos[b, :m] = torch.arange(m, dtype=torch.int64)
        if not (include_edge_cases and b in (0, 2)):
            cand_target[b, 0] = 1.0
            if m > 3:
                cand_target[b, 3] = 1.0
        if h > 0:
            hist_valid[b, :h] = True

    cand_emb = torch.randn((bsz, m_max, 128), generator=g)
    cand_emb = cand_emb / cand_emb.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    cand_emb_valid = cand_valid.to(torch.float32).clone()

    hist_emb = torch.randn((bsz, l_dim, 128), generator=g)
    hist_emb = hist_emb / hist_emb.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    hist_emb_valid = hist_valid.to(torch.float32).clone()

    user_emb = torch.randn((bsz, 128), generator=g)
    user_emb = user_emb / user_emb.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    is_anon_user = torch.zeros((bsz,), dtype=torch.float32)

    cand_cat = torch.randint(2, 54, (bsz, m_max), generator=g, dtype=torch.int64) * cand_valid.to(torch.int64)
    cand_f1_f5 = torch.rand((bsz, m_max, 5), generator=g, dtype=torch.float32) * cand_valid.unsqueeze(-1).to(torch.float32)

    hist_cat = torch.randint(0, 54, (bsz, l_dim), generator=g, dtype=torch.int64) * hist_valid.to(torch.int64)
    hist_et = torch.randint(1, 11, (bsz, l_dim), generator=g, dtype=torch.int64) * hist_valid.to(torch.int64)
    hist_src = torch.randint(0, 31, (bsz, l_dim), generator=g, dtype=torch.int64) * hist_valid.to(torch.int64)
    hist_age_pos = torch.zeros((bsz, l_dim), dtype=torch.int64)
    for b in range(bsz):
        h = int(hist_lens[b])
        if h > 0:
            hist_age_pos[b, :h] = torch.arange(h - 1, -1, -1, dtype=torch.int64)

    if include_edge_cases and bsz >= 4:
        # Feed 0: H == 0, anon user, zero user_emb, f2 == 0 ties, missing cand emb, 0 positives
        is_anon_user[0] = 1.0
        user_emb[0] = 0.0
        cand_emb_valid[0, :2] = 0.0
        cand_emb[0, :2] = 0.0
        cand_f1_f5[0, :3, 1] = 0.0
        # Feed 1: H == 0, ALL cand embeddings missing
        cand_emb_valid[1] = 0.0
        cand_emb[1] = 0.0
        # Feed 2: H > 0, ALL hist embeddings missing, anon user, 0 positives
        is_anon_user[2] = 1.0
        hist_emb_valid[2] = 0.0
        hist_emb[2] = 0.0

    cand_emb = (cand_emb * cand_emb_valid.unsqueeze(-1)).to(torch.float16)
    hist_emb = (hist_emb * hist_emb_valid.unsqueeze(-1)).to(torch.float16)
    user_emb = user_emb.to(torch.float16)

    return {
        "feed_idx": torch.arange(bsz, dtype=torch.int64),
        "cand_len": cand_lens,
        "hist_len": hist_lens,
        "is_anon_user": is_anon_user,
        "user_emb": user_emb,
        "cand_emb": cand_emb,
        "cand_emb_valid": cand_emb_valid,
        "cand_cat": cand_cat,
        "cand_f1_f5": cand_f1_f5,
        "cand_valid": cand_valid,
        "cand_pos": cand_pos,
        "cand_target": cand_target,
        "hist_emb": hist_emb,
        "hist_emb_valid": hist_emb_valid,
        "hist_cat": hist_cat,
        "hist_et": hist_et,
        "hist_src": hist_src,
        "hist_age_pos": hist_age_pos,
        "hist_valid": hist_valid,
    }


def _create_synthetic_memmap_dir(root: Path, n_feeds: int = 12) -> None:
    """Create a minimal synthetic `val/` memmap + `val_meta.npz` matching Wave 0 schema."""
    rng = np.random.default_rng(951)
    val_dir = root / "val"
    val_dir.mkdir(parents=True, exist_ok=True)

    feed_lens = rng.integers(8, 20, size=n_feeds, dtype=np.int64)
    hist_lens = rng.integers(0, 15, size=n_feeds, dtype=np.int64)
    hist_lens[0] = 0  # explicit H == 0 feed
    hist_lens[1] = 4  # explicit known history for reversal test

    feed_indptr = np.zeros(n_feeds + 1, dtype=np.int64)
    np.cumsum(feed_lens, out=feed_indptr[1:])
    hist_indptr = np.zeros(n_feeds + 1, dtype=np.int64)
    np.cumsum(hist_lens, out=hist_indptr[1:])

    n_cand = int(feed_indptr[-1])
    n_hist = int(hist_indptr[-1])
    n_emb = 256

    item_emb = rng.standard_normal((n_emb, 128)).astype(np.float32)
    item_emb /= np.linalg.norm(item_emb, axis=1, keepdims=True).clip(min=1e-6)
    item_emb_fp16 = item_emb.astype(np.float16)

    user_emb = rng.standard_normal((n_feeds, 128)).astype(np.float32)
    user_emb /= np.linalg.norm(user_emb, axis=1, keepdims=True).clip(min=1e-6)
    user_emb[0] = 0.0
    user_emb_fp16 = user_emb.astype(np.float16)

    user_id = rng.integers(1, 1000, size=n_feeds, dtype=np.int64)
    user_id[0] = 0  # anonymous user

    cand_item_id = np.arange(1000, 1000 + n_cand, dtype=np.int64)
    cand_cat_id = rng.integers(2, 54, size=n_cand, dtype=np.int16)
    cand_emb_idx = rng.integers(0, n_emb, size=n_cand, dtype=np.int32)
    cand_emb_idx[::7] = -1
    cand_f1_f5 = rng.random((n_cand, 5), dtype=np.float32)

    early_mask = np.zeros(n_feeds, dtype=np.bool_)
    early_mask[: max(5, n_feeds - 3)] = True
    late_mask = ~early_mask

    # Early-only target: late rows strictly 0!
    cand_target_early = np.zeros(n_cand, dtype=np.int8)
    for f in np.flatnonzero(early_mask):
        s, e = int(feed_indptr[f]), int(feed_indptr[f + 1])
        cand_target_early[s] = 1
        if e - s > 3:
            cand_target_early[s + 2] = 1

    hist_item_id = np.arange(5000, 5000 + n_hist, dtype=np.int64)
    hist_cat_id = rng.integers(0, 54, size=n_hist, dtype=np.int16)
    hist_et = rng.integers(1, 11, size=n_hist, dtype=np.int8)
    hist_src = rng.integers(0, 31, size=n_hist, dtype=np.int8)
    hist_emb_idx = rng.integers(0, n_emb, size=n_hist, dtype=np.int32)
    if n_hist > 0:
        hist_emb_idx[::5] = -1
    # Deterministic values for feed 1 (H=4) to verify old->new reversal
    hs1, he1 = int(hist_indptr[1]), int(hist_indptr[2])
    hist_cat_id[hs1:he1] = np.array([10, 20, 30, 40], dtype=np.int16)  # raw newest=10 .. oldest=40
    hist_et[hs1:he1] = np.array([1, 2, 3, 4], dtype=np.int8)
    hist_emb_idx[hs1:he1] = np.array([5, -1, 7, 9], dtype=np.int32)

    np.save(val_dir / "feed_indptr.npy", feed_indptr)
    np.save(val_dir / "hist_indptr.npy", hist_indptr)
    np.save(val_dir / "feed_id.npy", np.arange(n_feeds, dtype=np.int64))
    np.save(val_dir / "feed_ts.npy", np.arange(n_feeds, dtype=np.int64) * 128)
    np.save(val_dir / "user_id.npy", user_id)
    np.save(val_dir / "user_emb_fp16.npy", user_emb_fp16)
    np.save(val_dir / "item_emb_fp16.npy", item_emb_fp16)
    np.save(val_dir / "cand_item_id.npy", cand_item_id)
    np.save(val_dir / "cand_cat_id.npy", cand_cat_id)
    np.save(val_dir / "cand_emb_idx.npy", cand_emb_idx)
    np.save(val_dir / "cand_f1_f5.npy", cand_f1_f5)
    np.save(val_dir / "cand_target_early_only.npy", cand_target_early)
    np.save(val_dir / "hist_item_id.npy", hist_item_id)
    np.save(val_dir / "hist_cat_id.npy", hist_cat_id)
    np.save(val_dir / "hist_event_type.npy", hist_et)
    np.save(val_dir / "hist_source.npy", hist_src)
    np.save(val_dir / "hist_emb_idx.npy", hist_emb_idx)

    is_w4 = np.zeros(n_feeds, dtype=np.bool_)
    is_w4[::3] = True
    is_w4_clean = is_w4.copy()
    is_w4_clean[0] = True
    d36_fold = (np.arange(n_feeds) % 5).astype(np.int8)
    np.savez(
        root / "val_meta.npz",
        early_mask=early_mask,
        late_mask=late_mask,
        is_w4=is_w4,
        is_w4_clean=is_w4_clean,
        feed_len=feed_lens.astype(np.int32),
        hist_len=hist_lens.astype(np.int32),
        cold_share=np.where(is_w4, 0.75, 0.1).astype(np.float32),
        cold_share_all=np.where(is_w4, 0.65, 0.05).astype(np.float32),
        user_cold=is_w4_clean,
        d36_fold=d36_fold,
    )


class TestTrackCHSTURanker(unittest.TestCase):
    def test_a_g_pos_strictly_disabled_on_val(self) -> None:
        torch.manual_seed(101)
        model = _make_small_model()
        model.eval()
        batch = _make_synthetic_batch(bsz=3, m_max=10, h_max=8, seed=7)

        pos_a = batch["cand_pos"].clone()
        pos_b = (pos_a * 7 + 13) % 299

        with torch.no_grad():
            out_none = model(batch, cand_pos=None, use_pos_tower=False)
            out_a = model(batch, cand_pos=pos_a, use_pos_tower=False)
            out_b = model(batch, cand_pos=pos_b, use_pos_tower=False)

        self.assertEqual(out_none.dtype, torch.float32)
        self.assertTrue(torch.equal(out_none, out_a))
        self.assertTrue(torch.equal(out_none, out_b))

        # Mutate g_pos weights dramatically and verify val output is still bit-identical
        with torch.no_grad():
            for p in model.g_pos.parameters():
                p.fill_(123.45)
            out_mutated_val = model(batch, cand_pos=pos_a, use_pos_tower=False)
            out_mutated_train = model(batch, cand_pos=pos_a, use_pos_tower=True)

        self.assertTrue(torch.equal(out_none, out_mutated_val))
        self.assertFalse(torch.allclose(out_none, out_mutated_train))

    def test_b_approx_ndcg_gradients_bf16_and_direction(self) -> None:
        # 1. Verify ApproxNDCG gradient direction pushes positives above negatives
        criterion = ApproxNDCGLoss(list_softmax_weight=0.2, label_smoothing=0.02)
        valid = torch.tensor([[True, True, True, True, True, False]], dtype=torch.bool)
        targets = torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        logits = torch.tensor([[-0.5, 0.8, -0.3, 0.6, 0.2, 99.0]], dtype=torch.float32, requires_grad=True)

        loss, metrics = criterion(logits, targets, valid, tau=0.5)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        grad = logits.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.all(torch.isfinite(grad)))
        # Gradient descent subtracts grad -> positives must have negative grad, negatives positive grad
        self.assertLess(float(grad[0, 0]), 0.0)
        self.assertLess(float(grad[0, 2]), 0.0)
        self.assertGreater(float(grad[0, 1]), 0.0)
        self.assertGreater(float(grad[0, 3]), 0.0)
        self.assertEqual(float(grad[0, 5]), 0.0)  # padded item receives exact 0 gradient

        # 20 GD steps push positives strictly above negatives
        opt_logits = logits.detach().clone().requires_grad_(True)
        opt = torch.optim.SGD([opt_logits], lr=2.0)
        for step in range(25):
            opt.zero_grad()
            tau = get_tau(step, total_steps=25, stable_end=20, tau_start=1.0, tau_end=0.25)
            l_step, _ = criterion(opt_logits, targets, valid, tau=tau)
            l_step.backward()
            opt.step()

        pos_mean = float(opt_logits[0, [0, 2]].mean())
        neg_mean = float(opt_logits[0, [1, 3, 4]].mean())
        self.assertGreater(pos_mean, neg_mean + 0.5)
        self.assertAlmostEqual(get_tau(0, 100, 80, 1.0, 0.25), 1.0, places=6)
        self.assertAlmostEqual(get_tau(80, 100, 80, 1.0, 0.25), 0.25, places=6)
        self.assertAlmostEqual(get_tau(99, 100, 80, 1.0, 0.25), 0.25, places=6)

        # 2. Verify full model in bf16 autocast + fp32 ApproxNDCG loss has finite gradients
        device = torch.device("cuda" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "cpu")
        model = _make_small_model().to(device)
        model.train()
        batch = {k: v.to(device) for k, v in _make_synthetic_batch(bsz=4, m_max=12, h_max=10, seed=11).items()}

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            out = model(batch, use_pos_tower=True)
        self.assertEqual(out.dtype, torch.float32)

        total_loss, m = criterion(out, batch["cand_target"], batch["cand_valid"], tau=0.25)
        self.assertEqual(total_loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(total_loss))
        self.assertGreater(m["active_feeds"], 0.0)
        total_loss.backward()

        n_with_grad = 0
        for name, p in model.named_parameters():
            if p.grad is not None:
                n_with_grad += 1
                self.assertTrue(
                    torch.all(torch.isfinite(p.grad)),
                    f"Non-finite gradient detected in parameter: {name}",
                )
        self.assertEqual(n_with_grad, sum(1 for _ in model.parameters()))

    def test_c_edge_cases_h0_missing_emb_anon_zero_pos(self) -> None:
        model = _make_small_model()
        model.train()
        criterion = ApproxNDCGLoss()

        # Mixed edge-case batch (H == 0, all missing emb, anon user, 0-positive feeds)
        batch = _make_synthetic_batch(bsz=4, m_max=10, h_max=8, seed=19, include_edge_cases=True)

        # Verify HSTUHistoryEncoder outputs strictly 0.0 on H == 0 feeds
        hist_out = model.hist_encoder(
            hist_emb=batch["hist_emb"],
            hist_emb_valid=batch["hist_emb_valid"],
            hist_cat=batch["hist_cat"],
            hist_et=batch["hist_et"],
            hist_src=batch["hist_src"],
            hist_age_pos=batch["hist_age_pos"],
            hist_valid=batch["hist_valid"],
            causal=True,
        )
        self.assertTrue(torch.all(torch.isfinite(hist_out)))
        self.assertEqual(float(hist_out[0].abs().max()), 0.0)
        self.assertEqual(float(hist_out[1].abs().max()), 0.0)

        logits = model(batch, use_pos_tower=True)
        self.assertTrue(torch.all(torch.isfinite(logits)))
        loss, _ = criterion(logits, batch["cand_target"], batch["cand_valid"], tau=0.25)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.all(torch.isfinite(p.grad)), f"NaN/Inf grad in {name}")

        # Extreme batch: ALL feeds have H == 0 (L == 1) AND 0 positive targets
        model.zero_grad()
        batch_zero = _make_synthetic_batch(bsz=2, m_max=8, h_max=1, seed=23, include_edge_cases=True)
        batch_zero["hist_valid"].zero_()
        batch_zero["hist_emb_valid"].zero_()
        batch_zero["hist_emb"].zero_()
        batch_zero["cand_target"].zero_()

        logits_zero = model(batch_zero, use_pos_tower=True)
        self.assertTrue(torch.all(torch.isfinite(logits_zero)))
        loss_zero, m_zero = criterion(logits_zero, batch_zero["cand_target"], batch_zero["cand_valid"], tau=0.25)
        self.assertEqual(m_zero["active_feeds"], 0.0)
        self.assertEqual(float(loss_zero.item()), 0.0)
        loss_zero.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.all(torch.isfinite(p.grad)), f"NaN/Inf grad on 0-pos batch in {name}")

    def test_d_candidate_permutation_equivariance_on_val(self) -> None:
        torch.manual_seed(303)
        model = _make_small_model()
        model.eval()
        batch = _make_synthetic_batch(bsz=4, m_max=12, h_max=8, seed=31, include_edge_cases=True)
        # Inject exact ties in f4 and f2 == 0 to test tie-safe mid-rank percentile equivariance
        batch["cand_f1_f5"][3, :4, 3] = 0.5
        batch["cand_f1_f5"][3, :3, 1] = 0.0

        with torch.no_grad():
            orig = model(batch, use_pos_tower=False)

        # Permute valid candidates independently per feed
        rng = np.random.default_rng(777)
        bsz, m_max = batch["cand_valid"].shape
        perm = torch.arange(m_max, dtype=torch.int64).unsqueeze(0).repeat(bsz, 1)
        for b in range(bsz):
            m = int(batch["cand_len"][b])
            perm[b, :m] = torch.from_numpy(rng.permutation(m).astype(np.int64))

        batch_perm = dict(batch)
        batch_perm["cand_emb"] = torch.gather(batch["cand_emb"], 1, perm.unsqueeze(-1).expand(-1, -1, 128))
        batch_perm["cand_emb_valid"] = torch.gather(batch["cand_emb_valid"], 1, perm)
        batch_perm["cand_cat"] = torch.gather(batch["cand_cat"], 1, perm)
        batch_perm["cand_f1_f5"] = torch.gather(batch["cand_f1_f5"], 1, perm.unsqueeze(-1).expand(-1, -1, 5))
        batch_perm["cand_valid"] = torch.gather(batch["cand_valid"], 1, perm)

        with torch.no_grad():
            perm_out = model(batch_perm, use_pos_tower=False)
            unperm = torch.empty_like(perm_out)
            unperm.scatter_(1, perm, perm_out)

        self.assertTrue(
            torch.allclose(orig, unperm, atol=1e-4, rtol=1e-4),
            f"Max permutation equivariance diff: {(orig - unperm).abs().max().item():.6e}",
        )

    def test_e_default_param_count_in_50m_100m(self) -> None:
        model = HSTUDCNSetRanker()
        breakdown = model.param_breakdown()
        n_params = sum(int(p.numel()) for p in model.parameters())
        self.assertEqual(n_params, breakdown["total"])
        self.assertGreaterEqual(n_params, 50_000_000, f"Param count {n_params:,} below 50M")
        self.assertLessEqual(n_params, 100_000_000, f"Param count {n_params:,} above 100M")

    def test_f_soup_5_permutation_tta_and_zero_ties_eval_ndcg(self) -> None:
        torch.manual_seed(951)
        model = _make_small_model()
        base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_dir = Path(tmp)
            ckpt_paths = []
            deltas = [-0.02, -0.01, 0.0, 0.01, 0.02]  # mean delta = 0.0 exactly
            for i, d in enumerate(deltas):
                p = tmp_dir / f"cooldown_{i + 1}.pt"
                sd_i = {
                    k: (v.to(torch.float32) + d if v.is_floating_point() else v.clone())
                    for k, v in base_sd.items()
                }
                torch.save(sd_i, str(p))
                ckpt_paths.append(p)

            soup_path = tmp_dir / "soup_5.pt"
            soup_sd = build_model_soup(ckpt_paths, out_path=soup_path)
            self.assertTrue(soup_path.exists())
            for k, v in base_sd.items():
                if v.is_floating_point():
                    self.assertEqual(soup_sd[k].dtype, torch.float32)
                    self.assertTrue(torch.allclose(soup_sd[k], v.to(torch.float32), atol=1e-6))

            model.load_state_dict(soup_sd, strict=True)

            # Create synthetic val memmap + val_meta and run predict_split with Permutation TTA (K=6)
            mm_dir = tmp_dir / "memmap"
            _create_synthetic_memmap_dir(mm_dir, n_feeds=12)
            val_ds = AvitoMemmapDataset(mm_dir, split="val")
            val_meta: ValMeta = load_val_meta(mm_dir)

            preds_tta = predict_split(
                model=model,
                dataset=val_ds,
                batch_size=4,
                device=torch.device("cpu"),
                rank=0,
                world_size=1,
                num_workers=0,
                tta_k=6,
                seed=951,
                use_bf16=False,
            )
            self.assertEqual(preds_tta.dtype, np.float32)
            self.assertEqual(len(preds_tta), len(val_meta.item_id))
            self.assertTrue(np.all(np.isfinite(preds_tta)))

            # Verify raw continuous float32 logits have 0 ties on distinct candidates
            raw_ties = count_float32_ties(preds_tta, val_meta.feed_indptr, val_meta.early_mask)
            self.assertEqual(raw_ties["n_ties_float32"], 0)

            rep = evaluate_predictions(preds_tta, val_meta)
            self.assertFalse(rep["late_labels_used"])
            self.assertEqual(rep["n_ties_float32"], 0)
            self.assertTrue(np.isfinite(rep["slices"]["W1"]["mean"]))

            # Verify exact-tie guard fixes synthetic ties without altering official NDCG
            tied_scores = np.ones_like(preds_tta, dtype=np.float32)
            ndcg_before = compute_feed_ndcg(
                tied_scores, val_meta.target, val_meta.item_id, val_meta.feed_indptr, val_meta.early_mask
            )
            fixed_scores, n_raw = break_exact_float32_ties(tied_scores, val_meta.item_id, val_meta.feed_indptr)
            self.assertGreater(n_raw, 0)
            self.assertEqual(count_float32_ties(fixed_scores, val_meta.feed_indptr)["n_ties_float32"], 0)
            ndcg_after = compute_feed_ndcg(
                fixed_scores, val_meta.target, val_meta.item_id, val_meta.feed_indptr, val_meta.early_mask
            )
            self.assertTrue(np.allclose(ndcg_before[val_meta.early_mask], ndcg_after[val_meta.early_mask]))

    def test_g_hstu_track_e_strict_contract_causality_and_dataset_reversal(self) -> None:
        # 1. Exact state_dict keys of canonical HSTUHistoryEncoder (default d=512, 6 layers, 8 heads)
        enc = HSTUHistoryEncoder()
        expected_keys = {
            "item_proj.weight",
            "item_proj.bias",
            "cat_emb.weight",
            "et_emb.weight",
            "src_emb.weight",
            "age_emb.weight",
            "cont_proj.weight",
            "cont_proj.bias",
            "input_proj.weight",
            "input_proj.bias",
            "input_norm.weight",
            "input_norm.bias",
            "final_norm.weight",
            "final_norm.bias",
        }
        for i in range(6):
            expected_keys.update(
                {
                    f"layers.{i}.norm_in.weight",
                    f"layers.{i}.norm_in.bias",
                    f"layers.{i}.uvqk.weight",
                    f"layers.{i}.uvqk.bias",
                    f"layers.{i}.rel_pos_bias.weight",
                    f"layers.{i}.norm_out.weight",
                    f"layers.{i}.norm_out.bias",
                    f"layers.{i}.out_proj.weight",
                    f"layers.{i}.out_proj.bias",
                }
            )
        self.assertEqual(set(enc.state_dict().keys()), expected_keys)
        self.assertEqual(sum(int(p.numel()) for p in enc.parameters()), 8_323_888)

        # Round-trip strict=True loading via load_pretrained_hstu_weights
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ckpt_p = Path(tmp) / "pretrained_hist_hstu.pt"
            torch.save(enc.state_dict(), str(ckpt_p))
            enc2 = HSTUHistoryEncoder()
            info = load_pretrained_hstu_weights(enc2, ckpt_p)
            self.assertEqual(info["n_params"], 8_323_888)

            # 2. Verify causal masking: modifying future step t+1 does not affect outputs at 0..t
            small_enc = HSTUHistoryEncoder(d_model=64, n_layers=2, n_heads=4, dropout=0.0)
            small_enc.eval()
            batch = _make_synthetic_batch(bsz=2, m_max=6, h_max=6, seed=55)
            with torch.no_grad():
                out1 = small_enc(
                    batch["hist_emb"],
                    batch["hist_emb_valid"],
                    batch["hist_cat"],
                    batch["hist_et"],
                    batch["hist_src"],
                    batch["hist_age_pos"],
                    batch["hist_valid"],
                    causal=True,
                )
                emb2 = batch["hist_emb"].clone()
                emb2[:, 4:] = -emb2[:, 4:] + 1.0
                out2 = small_enc(
                    emb2,
                    batch["hist_emb_valid"],
                    batch["hist_cat"],
                    batch["hist_et"],
                    batch["hist_src"],
                    batch["hist_age_pos"],
                    batch["hist_valid"],
                    causal=True,
                )
            self.assertTrue(torch.allclose(out1[:, :4], out2[:, :4], atol=1e-6))
            self.assertFalse(torch.allclose(out1[:, 4:], out2[:, 4:], atol=1e-4))

            # 3. Verify dataset chronological old -> new reversal, -1 masking, and H == 0 padding
            mm_dir = Path(tmp) / "memmap"
            _create_synthetic_memmap_dir(mm_dir, n_feeds=6)
            ds = AvitoMemmapDataset(mm_dir, split="val")
            s0 = ds[0]  # H == 0, anon user
            self.assertEqual(s0["hist_len"], 0)
            self.assertEqual(s0["is_anon_user"], 1.0)

            s1 = ds[1]  # H == 4, raw cat [10,20,30,40] -> reversed [40,30,20,10], age_pos [3,2,1,0]
            self.assertEqual(s1["hist_len"], 4)
            np.testing.assert_array_equal(s1["hist_cat"], np.array([40, 30, 20, 10], dtype=np.int64))
            np.testing.assert_array_equal(s1["hist_et"], np.array([4, 3, 2, 1], dtype=np.int64))
            np.testing.assert_array_equal(s1["hist_age_pos"], np.array([3, 2, 1, 0], dtype=np.int64))
            # Raw emb_idx [5, -1, 7, 9] -> reversed [9, 7, -1, 5] -> index 2 is missing!
            np.testing.assert_array_equal(s1["hist_emb_valid"], np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float32))
            self.assertEqual(float(np.abs(s1["hist_emb"][2]).max()), 0.0)

            # Collate H == 0 alone -> L_max >= 1 with hist_valid all False
            c0 = collate_feeds([s0])
            self.assertGreaterEqual(c0["hist_valid"].shape[1], 1)
            self.assertFalse(bool(c0["hist_valid"].any().item()))

            # Sampler covers every feed disjointly across 2 ranks in eval mode
            samp0 = LengthBucketedDDPBatchSampler(ds.feed_lens, ds.hist_lens, batch_size=2, rank=0, world_size=2, shuffle=False, drop_last=False)
            samp1 = LengthBucketedDDPBatchSampler(ds.feed_lens, ds.hist_lens, batch_size=2, rank=1, world_size=2, shuffle=False, drop_last=False)
            seen = [i for b in samp0 for i in b] + [i for b in samp1 for i in b]
            self.assertEqual(sorted(seen), list(range(len(ds))))


if __name__ == "__main__":
    unittest.main()
