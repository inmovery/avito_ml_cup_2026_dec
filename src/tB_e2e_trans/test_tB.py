"""Unit tests for Wave 1 · Track B (tB_e2e_trans).

Covers all mandatory invariants before full GPU launch:
  (a) g_pos strictly zero/ignored on val (use_pos_tower=False).
  (b) bf16 forward/backward finite gradients on H==0, emb_idx==-1, user_id==0, 0-positive feeds,
      plus Track E strict=True contract & causal isolation.
  (c) Exact candidate permutation equivariance on val (max_diff < 1e-4 in fp32) even with f2==0 ties.
  (d) Default config parameter count strictly in [80M, 150M] (~97.86M) and exact hist_encoder count.
  (e) soup_5 weight averaging, Permutation TTA, 0 float32 ties via src/eval_ndcg.py, and memmap dataset invariants.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch

from src.eval_ndcg import ValMeta, assert_early_only, count_float32_ties, evaluate_predictions
from src.tB_e2e_trans.dataset import (
    AvitoMemmapFeedDataset,
    InferenceLengthBucketedBatchSampler,
    LengthBucketedDistributedBatchSampler,
    collate_feeds,
)
from src.tB_e2e_trans.history_encoder import TransformerHistoryEncoder
from src.tB_e2e_trans.model import E2ESetRankTransformer, ListSoftmaxH1Loss, count_parameters
from src.tB_e2e_trans.train import (
    average_state_dicts,
    build_optimizer,
    compute_cooldown_checkpoint_steps,
    load_pretrained_hist_encoder,
    predict_batch_with_tta,
    wsd_lr_multiplier,
)


def _make_small_model() -> E2ESetRankTransformer:
    return E2ESetRankTransformer(
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_hist_layers=2,
        n_cross_layers=2,
        n_setrank_layers=2,
        dropout=0.05,
        pos_dropout=0.4,
    )


def _make_synthetic_batch(
    m_lens: List[int],
    h_lens: List[int],
    seed: int = 123,
    force_all_zero_pos: bool = False,
) -> Dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    bsz = len(m_lens)
    m_max = max(m_lens)
    l_max = max(1, max(h_lens))

    cand_emb = torch.randn((bsz, m_max, 128), generator=g)
    cand_emb = cand_emb / cand_emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cand_emb_valid = torch.ones((bsz, m_max), dtype=torch.float32)
    cand_cat = torch.randint(2, 54, (bsz, m_max), generator=g, dtype=torch.int64)
    cand_f1_f5 = torch.rand((bsz, m_max, 5), generator=g, dtype=torch.float32)
    cand_valid = torch.zeros((bsz, m_max), dtype=torch.bool)
    cand_pos = torch.zeros((bsz, m_max), dtype=torch.int64)
    cand_target = torch.zeros((bsz, m_max), dtype=torch.float32)

    user_emb = torch.randn((bsz, 128), generator=g)
    user_emb = user_emb / user_emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    is_anon_user = torch.zeros((bsz,), dtype=torch.float32)

    hist_emb = torch.randn((bsz, l_max, 128), generator=g)
    hist_emb = hist_emb / hist_emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    hist_emb_valid = torch.zeros((bsz, l_max), dtype=torch.float32)
    hist_cat = torch.zeros((bsz, l_max), dtype=torch.int64)
    hist_et = torch.zeros((bsz, l_max), dtype=torch.int64)
    hist_src = torch.zeros((bsz, l_max), dtype=torch.int64)
    hist_age_pos = torch.zeros((bsz, l_max), dtype=torch.int64)
    hist_valid = torch.zeros((bsz, l_max), dtype=torch.bool)

    for b in range(bsz):
        m = m_lens[b]
        h = h_lens[b]
        cand_valid[b, :m] = True
        cand_emb[b, m:] = 0.0
        cand_emb_valid[b, m:] = 0.0
        cand_f1_f5[b, m:] = 0.0
        cand_pos[b, :m] = torch.arange(m, dtype=torch.int64)
        # Introduce exact f2 == 0 ties to verify tie-safe permutation invariance
        if m >= 3:
            cand_f1_f5[b, 0, 1] = 0.0
            cand_f1_f5[b, 2, 1] = 0.0
            cand_f1_f5[b, 1, 3] = cand_f1_f5[b, 0, 3]
        if not force_all_zero_pos and b % 2 == 0:
            cand_target[b, 0] = 1.0
            if m >= 4:
                cand_target[b, 3] = 1.0

        if h > 0:
            hist_valid[b, :h] = True
            hist_emb_valid[b, :h] = 1.0
            hist_cat[b, :h] = torch.randint(0, 54, (h,), generator=g, dtype=torch.int64)
            hist_et[b, :h] = torch.randint(1, 11, (h,), generator=g, dtype=torch.int64)
            hist_src[b, :h] = torch.randint(0, 31, (h,), generator=g, dtype=torch.int64)
            hist_age_pos[b, :h] = torch.arange(h - 1, -1, -1, dtype=torch.int64)
        hist_emb[b, h:] = 0.0

    # Inject edge cases: anon user + missing cand_emb + missing hist_emb
    is_anon_user[0] = 1.0
    user_emb[0] = 0.0
    if bsz >= 2:
        cand_emb_valid[1, : m_lens[1]] = 0.0
        cand_emb[1] = 0.0
        hist_emb_valid[1] = 0.0
        hist_emb[1] = 0.0

    return {
        "feed_idx": torch.arange(bsz, dtype=torch.int64),
        "cand_len": torch.tensor(m_lens, dtype=torch.int64),
        "cand_emb": cand_emb.to(torch.float16),
        "cand_emb_valid": cand_emb_valid,
        "cand_cat": cand_cat,
        "cand_f1_f5": cand_f1_f5,
        "cand_valid": cand_valid,
        "cand_pos": cand_pos,
        "cand_target": cand_target,
        "user_emb": user_emb.to(torch.float16),
        "is_anon_user": is_anon_user,
        "hist_emb": hist_emb.to(torch.float16),
        "hist_emb_valid": hist_emb_valid,
        "hist_cat": hist_cat,
        "hist_et": hist_et,
        "hist_src": hist_src,
        "hist_age_pos": hist_age_pos,
        "hist_valid": hist_valid,
    }


def _call_model(
    model: E2ESetRankTransformer,
    batch: Dict[str, torch.Tensor],
    use_pos_tower: bool,
    cand_pos_override: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor | None]:
    return model(
        cand_emb=batch["cand_emb"],
        cand_emb_valid=batch["cand_emb_valid"],
        cand_cat=batch["cand_cat"],
        cand_f1_f5=batch["cand_f1_f5"],
        cand_valid=batch["cand_valid"],
        user_emb=batch["user_emb"],
        is_anon_user=batch["is_anon_user"],
        hist_emb=batch["hist_emb"],
        hist_emb_valid=batch["hist_emb_valid"],
        hist_cat=batch["hist_cat"],
        hist_et=batch["hist_et"],
        hist_src=batch["hist_src"],
        hist_age_pos=batch["hist_age_pos"],
        hist_valid=batch["hist_valid"],
        cand_pos=cand_pos_override if cand_pos_override is not None else batch.get("cand_pos"),
        use_pos_tower=use_pos_tower,
    )


class TestTrackBE2ETrans(unittest.TestCase):
    def test_a_g_pos_strictly_ignored_on_val(self) -> None:
        """(a) g_pos is strictly None and completely ignored when use_pos_tower=False."""
        torch.manual_seed(951)
        model = _make_small_model().eval()
        batch = _make_synthetic_batch(m_lens=[8, 12, 6, 10], h_lens=[0, 5, 10, 4])

        pos_a = batch["cand_pos"].clone()
        pos_b = (batch["cand_pos"].max() - batch["cand_pos"]).clamp_min(0)

        with torch.no_grad():
            out_a = _call_model(model, batch, use_pos_tower=False, cand_pos_override=pos_a)
            out_b = _call_model(model, batch, use_pos_tower=False, cand_pos_override=pos_b)
            out_none = model(
                cand_emb=batch["cand_emb"],
                cand_emb_valid=batch["cand_emb_valid"],
                cand_cat=batch["cand_cat"],
                cand_f1_f5=batch["cand_f1_f5"],
                cand_valid=batch["cand_valid"],
                user_emb=batch["user_emb"],
                is_anon_user=batch["is_anon_user"],
                hist_emb=batch["hist_emb"],
                hist_emb_valid=batch["hist_emb_valid"],
                hist_cat=batch["hist_cat"],
                hist_et=batch["hist_et"],
                hist_src=batch["hist_src"],
                hist_age_pos=batch["hist_age_pos"],
                hist_valid=batch["hist_valid"],
                cand_pos=None,
                use_pos_tower=False,
            )

        self.assertIsNone(out_a["g_pos"])
        self.assertEqual(out_a["logits"].dtype, torch.float32)
        self.assertTrue(torch.equal(out_a["logits"], out_a["f_rel"]))
        self.assertTrue(torch.equal(out_a["logits"], out_b["logits"]))
        self.assertTrue(torch.equal(out_a["logits"], out_none["logits"]))

        # Even if pos_tower weights are blown up to +1e4, val output must remain bit-for-bit identical.
        with torch.no_grad():
            for p in model.head.pos_tower.parameters():
                p.fill_(1e4)
            out_after = _call_model(model, batch, use_pos_tower=False, cand_pos_override=pos_a)
            self.assertTrue(torch.equal(out_a["logits"], out_after["logits"]))

            # Whereas on train (use_pos_tower=True), g_pos IS active and changes logits.
            out_train_a = _call_model(model, batch, use_pos_tower=True, cand_pos_override=pos_a)
            out_train_b = _call_model(model, batch, use_pos_tower=True, cand_pos_override=pos_b)
            self.assertIsNotNone(out_train_a["g_pos"])
            self.assertEqual(out_train_a["logits"].dtype, torch.float32)
            self.assertGreater((out_train_a["logits"] - out_train_b["logits"]).abs().max().item(), 1.0)

    def test_b_bf16_finite_gradients_edge_cases_and_hist_contract(self) -> None:
        """(b) bf16 forward/backward finite gradients on H==0, emb_idx==-1, user_id==0, 0-positive feeds."""
        torch.manual_seed(951)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_dev = "cuda" if device.type == "cuda" else "cpu"

        model = _make_small_model().to(device).train()
        criterion = ListSoftmaxH1Loss(label_smoothing=0.05, h1_weight=0.5, h1_top_k=10)

        # Case 1: Mixed batch with H==0, all-missing emb_idx==-1, user_id==0, and 0-positive feeds
        batch = _make_synthetic_batch(m_lens=[7, 11, 5, 14], h_lens=[0, 5, 9, 12], seed=42)
        batch_dev = {k: v.to(device) for k, v in batch.items()}

        with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16, enabled=True):
            out = _call_model(model, batch_dev, use_pos_tower=True)
        loss, metrics = criterion(
            logits=out["logits"],
            f_rel=out["f_rel"],
            targets=batch_dev["cand_target"],
            cand_valid=batch_dev["cand_valid"],
            g_pos=out["g_pos"],
            cand_pos=batch_dev["cand_pos"],
        )
        self.assertEqual(out["logits"].dtype, torch.float32)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss).item(), f"Non-finite loss: {loss}")
        self.assertTrue(torch.isfinite(out["logits"]).all().item())
        self.assertTrue(torch.isfinite(metrics["loss_list"]).item())
        self.assertTrue(torch.isfinite(metrics["loss_h1"]).item())

        model.zero_grad(set_to_none=True)
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all().item(), f"Non-finite grad in {name}")

        # Case 2: Extreme degenerate batch — ALL feeds have H==0 and ALL feeds have 0 positives!
        batch_zero = _make_synthetic_batch(
            m_lens=[5, 6], h_lens=[0, 0], seed=99, force_all_zero_pos=True
        )
        batch_zero["cand_emb_valid"].zero_()
        batch_zero["cand_emb"].zero_()
        batch_zero["is_anon_user"].fill_(1.0)
        batch_zero["user_emb"].zero_()
        batch_zero_dev = {k: v.to(device) for k, v in batch_zero.items()}

        with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16, enabled=True):
            out_z = _call_model(model, batch_zero_dev, use_pos_tower=True)
        loss_z, _ = criterion(
            logits=out_z["logits"],
            f_rel=out_z["f_rel"],
            targets=batch_zero_dev["cand_target"],
            cand_valid=batch_zero_dev["cand_valid"],
            g_pos=out_z["g_pos"],
            cand_pos=batch_zero_dev["cand_pos"],
        )
        self.assertTrue(torch.isfinite(loss_z).item())
        self.assertEqual(float(loss_z.item()), 0.0)
        model.zero_grad(set_to_none=True)
        loss_z.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all().item(), f"Non-finite grad on zero-pos batch in {name}")

        # Case 3: TransformerHistoryEncoder exact Track E contract + pad/H==0 zero output + causal isolation
        he = model.hist_encoder.eval()
        expected_top = {
            "item_proj", "cat_emb", "et_emb", "src_emb", "age_emb",
            "cont_proj", "input_proj", "input_norm", "layers", "final_norm",
        }
        self.assertEqual(set(dict(he.named_children()).keys()), expected_top)
        expected_blk = {"norm1", "qkv", "proj", "resid_drop", "norm2", "fc1", "fc2", "ffn_drop"}
        self.assertEqual(set(dict(he.layers[0].named_children()).keys()), expected_blk)

        with torch.no_grad():
            for causal in (False, True):
                h_out = he(
                    hist_emb=batch_dev["hist_emb"],
                    hist_emb_valid=batch_dev["hist_emb_valid"],
                    hist_cat=batch_dev["hist_cat"],
                    hist_et=batch_dev["hist_et"],
                    hist_src=batch_dev["hist_src"],
                    hist_age_pos=batch_dev["hist_age_pos"],
                    hist_valid=batch_dev["hist_valid"],
                    causal=causal,
                )
                self.assertTrue(torch.isfinite(h_out).all().item())
                # Feed 0 has H == 0 -> output must be strictly zero
                self.assertEqual(h_out[0].abs().max().item(), 0.0)
                # Padded slots must be strictly zero
                pad_mask = ~batch_dev["hist_valid"]
                if pad_mask.any():
                    self.assertEqual(h_out[pad_mask].abs().max().item(), 0.0)

            # Causal isolation: modifying newest token at index 11 must not alter outputs at 0..10
            h_base = he(
                hist_emb=batch_dev["hist_emb"],
                hist_emb_valid=batch_dev["hist_emb_valid"],
                hist_cat=batch_dev["hist_cat"],
                hist_et=batch_dev["hist_et"],
                hist_src=batch_dev["hist_src"],
                hist_age_pos=batch_dev["hist_age_pos"],
                hist_valid=batch_dev["hist_valid"],
                causal=True,
            )
            mod_emb = batch_dev["hist_emb"].clone()
            mod_emb[3, 11] = -mod_emb[3, 11] + 5.0
            h_mod = he(
                hist_emb=mod_emb,
                hist_emb_valid=batch_dev["hist_emb_valid"],
                hist_cat=batch_dev["hist_cat"],
                hist_et=batch_dev["hist_et"],
                hist_src=batch_dev["hist_src"],
                hist_age_pos=batch_dev["hist_age_pos"],
                hist_valid=batch_dev["hist_valid"],
                causal=True,
            )
            prefix_diff = (h_base[3, :11] - h_mod[3, :11]).abs().max().item()
            self.assertLess(prefix_diff, 1e-5, f"Causal leakage detected: {prefix_diff}")

    def test_c_candidate_permutation_equivariance_val(self) -> None:
        """(c) Exact candidate permutation equivariance on val (max_diff < 1e-4 in fp32)."""
        torch.manual_seed(951)
        model = _make_small_model().eval()
        m_lens = [6, 15, 11, 20]
        batch = _make_synthetic_batch(m_lens=m_lens, h_lens=[0, 8, 14, 3], seed=777)

        with torch.no_grad():
            orig_logits = _call_model(model, batch, use_pos_tower=False)["logits"]

        rng = np.random.default_rng(2026)
        perm_batch = {k: v.clone() for k, v in batch.items()}
        perms: List[np.ndarray] = []
        for b, m in enumerate(m_lens):
            p = rng.permutation(m)
            perms.append(p)
            p_t = torch.from_numpy(p).long()
            perm_batch["cand_emb"][b, :m] = batch["cand_emb"][b, p_t]
            perm_batch["cand_emb_valid"][b, :m] = batch["cand_emb_valid"][b, p_t]
            perm_batch["cand_cat"][b, :m] = batch["cand_cat"][b, p_t]
            perm_batch["cand_f1_f5"][b, :m] = batch["cand_f1_f5"][b, p_t]

        with torch.no_grad():
            perm_logits = _call_model(model, perm_batch, use_pos_tower=False)["logits"]

        max_diff = 0.0
        for b, (m, p) in enumerate(zip(m_lens, perms)):
            inv_p = np.empty(m, dtype=np.int64)
            inv_p[p] = np.arange(m, dtype=np.int64)
            unperm = perm_logits[b, torch.from_numpy(inv_p)]
            diff = (orig_logits[b, :m] - unperm).abs().max().item()
            max_diff = max(max_diff, diff)

        self.assertLess(max_diff, 1e-4, f"Permutation equivariance violated: max_diff={max_diff}")

    def test_d_default_param_count_in_80m_150m(self) -> None:
        """(d) Default E2ESetRankTransformer parameter count is in [80M, 150M] (~97.86M)."""
        try:
            with torch.device("meta"):
                model = E2ESetRankTransformer()
        except Exception:
            model = E2ESetRankTransformer()

        total_params = count_parameters(model)
        hist_params = count_parameters(model.hist_encoder)
        self.assertGreaterEqual(total_params, 80_000_000, f"Too few params: {total_params:,}")
        self.assertLessEqual(total_params, 150_000_000, f"Too many params: {total_params:,}")
        self.assertEqual(hist_params, 22_845_792, f"Unexpected hist_encoder params: {hist_params:,}")
        self.assertEqual(total_params, 97_855_438, f"Unexpected total params: {total_params:,}")

        # Verify separate weight decay groups (0.05 on pos_tower vs 0.01 on main)
        small = _make_small_model()
        opt = build_optimizer(small, lr=3e-4, weight_decay=0.01, pos_weight_decay=0.05)
        wd_by_name = {g["group_name"]: g["weight_decay"] for g in opt.param_groups}
        self.assertAlmostEqual(wd_by_name["main_decay"], 0.01)
        self.assertAlmostEqual(wd_by_name["pos_decay"], 0.05)
        self.assertAlmostEqual(wd_by_name["main_no_decay"], 0.0)

        # Verify WSD & cooldown steps
        cd_steps = compute_cooldown_checkpoint_steps(total_steps=1000, warmup_frac=0.05, cooldown_frac=0.20)
        self.assertEqual(len(cd_steps), 5)
        self.assertEqual(cd_steps, [840, 880, 920, 960, 1000])
        self.assertAlmostEqual(wsd_lr_multiplier(50, 1000), 1.0)
        self.assertLess(wsd_lr_multiplier(999, 1000), 0.1)

    def test_e_soup5_tta_eval_ndcg_and_memmap_dataset(self) -> None:
        """(e) soup_5 averaging, Permutation TTA, 0 float32 ties via eval_ndcg.py, and memmap dataset contract."""
        torch.manual_seed(951)
        model = _make_small_model().eval()

        # 1. Exact float32 soup_5 weight average check
        base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        scales = [0.8, 0.9, 1.0, 1.1, 1.2]  # exact mean = 1.0
        sds = [{k: (v * s if torch.is_floating_point(v) else v.clone()) for k, v in base_sd.items()} for s in scales]
        soup_sd = average_state_dicts(sds)
        for k in base_sd:
            if torch.is_floating_point(base_sd[k]):
                self.assertEqual(soup_sd[k].dtype, torch.float32)
                self.assertLess((soup_sd[k] - base_sd[k].float()).abs().max().item(), 1e-6)

        # 2. Permutation TTA determinism & agreement with single-pass fp32
        m_lens = [10, 14, 8, 12, 16, 9, 11, 7]
        h_lens = [0, 4, 12, 6, 0, 9, 3, 15]
        batch = _make_synthetic_batch(m_lens=m_lens, h_lens=h_lens, seed=555)
        logits_1 = predict_batch_with_tta(model, batch, tta_k=1, tta_seed=951, use_amp=False)
        logits_6a = predict_batch_with_tta(model, batch, tta_k=6, tta_seed=951, use_amp=False)
        logits_6b = predict_batch_with_tta(model, batch, tta_k=6, tta_seed=951, use_amp=False)
        self.assertEqual(logits_6a.dtype, torch.float32)
        self.assertTrue(torch.equal(logits_6a, logits_6b))
        self.assertLess((logits_1 - logits_6a).abs().max().item(), 1e-4)

        # 3. Evaluate via src/eval_ndcg.py with locked late feeds and verify 0 float32 ties
        feed_indptr = np.zeros(len(m_lens) + 1, dtype=np.int64)
        feed_indptr[1:] = np.cumsum(m_lens)
        flat_scores = np.concatenate([logits_6a[b, :m].numpy() for b, m in enumerate(m_lens)]).astype(np.float32)
        n_rows = int(feed_indptr[-1])
        item_ids = np.arange(1000, 1000 + n_rows, dtype=np.int64)
        early_mask = np.array([True, True, True, True, True, False, False, False], dtype=np.bool_)
        targets = np.zeros(n_rows, dtype=np.int8)
        for f in range(5):  # ONLY early feeds have positive labels; late feeds strictly 0
            targets[feed_indptr[f]] = 1
        meta = ValMeta(
            feed_indptr=feed_indptr,
            item_id=item_ids,
            target=targets,
            early_mask=early_mask,
            is_w4=np.array([False, True, True, False, False, False, True, False], dtype=np.bool_),
            is_w4_clean=np.array([False, True, False, False, False, False, True, False], dtype=np.bool_),
            d36_fold=np.array([0, 1, 2, 3, 4, 0, 1, 2], dtype=np.int8),
        )
        assert_early_only(meta)
        rep = evaluate_predictions(flat_scores, meta)
        self.assertFalse(rep["late_labels_used"])
        self.assertEqual(rep["n_ties_float32"], 0)
        self.assertEqual(count_float32_ties(flat_scores, feed_indptr, early_mask)["n_ties_float32"], 0)

        # 4. Synthetic memmap dataset + reversal + -1 masking + strict early-only val + DDP samplers + Track E load
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            root = Path(tmpdir)
            val_dir = root / "val"
            val_dir.mkdir(parents=True, exist_ok=True)
            n_feeds = 6
            cand_lens = np.array([5, 8, 6, 12, 7, 9], dtype=np.int32)
            hist_lens = np.array([0, 4, 3, 2, 0, 5], dtype=np.int32)
            f_ind = np.concatenate([[0], np.cumsum(cand_lens)]).astype(np.int64)
            h_ind = np.concatenate([[0], np.cumsum(hist_lens)]).astype(np.int64)
            nc = int(f_ind[-1])
            nh = int(h_ind[-1])

            rng = np.random.default_rng(123)
            item_emb = rng.standard_normal((20, 128)).astype(np.float16)
            user_emb = rng.standard_normal((n_feeds, 128)).astype(np.float16)
            np.save(val_dir / "feed_indptr.npy", f_ind)
            np.save(val_dir / "hist_indptr.npy", h_ind)
            np.save(val_dir / "user_id.npy", np.array([0, 10, 20, 30, 0, 40], dtype=np.int64))
            np.save(val_dir / "user_emb_fp16.npy", user_emb)
            np.save(val_dir / "item_emb_fp16.npy", item_emb)
            np.save(val_dir / "cand_item_id.npy", np.arange(nc, dtype=np.int64))
            np.save(val_dir / "cand_cat_id.npy", np.full(nc, 5, dtype=np.int16))
            c_eidx = np.arange(nc, dtype=np.int32) % 20
            c_eidx[0] = -1
            np.save(val_dir / "cand_emb_idx.npy", c_eidx)
            np.save(val_dir / "cand_f1_f5.npy", rng.random((nc, 5)).astype(np.float32))
            # Deliberately create ONLY cand_target_early_only.npy (NO locked_full file!)
            np.save(val_dir / "cand_target_early_only.npy", np.zeros(nc, dtype=np.int8))

            # Raw history newest-first: e.g. feed 1 has cats [10, 20, 30, 40] -> old->new MUST be [40, 30, 20, 10]
            h_cat = np.arange(nh, dtype=np.int16)
            h_cat[h_ind[1] : h_ind[2]] = np.array([10, 20, 30, 40], dtype=np.int16)
            h_eidx = np.arange(nh, dtype=np.int32) % 20
            h_eidx[h_ind[1]] = -1  # newest event has missing embedding -> ends up at index H-1=3 after reversal!
            np.save(val_dir / "hist_cat_id.npy", h_cat)
            np.save(val_dir / "hist_event_type.npy", np.ones(nh, dtype=np.int8))
            np.save(val_dir / "hist_source.npy", np.zeros(nh, dtype=np.int8))
            np.save(val_dir / "hist_emb_idx.npy", h_eidx)

            ds = AvitoMemmapFeedDataset(root, split="val")
            s0 = ds[0]
            s1 = ds[1]
            self.assertEqual(s0["hist_len"], 0)
            self.assertEqual(s0["is_anon_user"], 1.0)
            self.assertEqual(s0["cand_emb_valid"][0], 0.0)
            self.assertEqual(float(np.abs(s0["cand_emb"][0]).max()), 0.0)

            self.assertEqual(s1["hist_cat"].tolist(), [40, 30, 20, 10])
            self.assertEqual(s1["hist_age_pos"].tolist(), [3, 2, 1, 0])
            self.assertEqual(s1["hist_emb_valid"].tolist(), [1.0, 1.0, 1.0, 0.0])
            self.assertEqual(float(np.abs(s1["hist_emb"][3]).max()), 0.0)

            # Collate all-H==0 batch must still have L == 1 and hist_valid all False
            collated_empty = collate_feeds([ds[0], ds[4]])
            self.assertEqual(collated_empty["hist_valid"].shape, (2, 1))
            self.assertFalse(collated_empty["hist_valid"].any().item())

            # Inference sampler across 4 ranks: exact disjoint coverage of all feeds
            seen: List[int] = []
            for r in range(4):
                inf_s = InferenceLengthBucketedBatchSampler(cand_lens, batch_size=2, num_replicas=4, rank=r)
                for b_ids in inf_s:
                    seen.extend(b_ids)
            self.assertEqual(sorted(seen), list(range(n_feeds)))

            # Training DDP length-bucketed sampler: equal step counts across all ranks
            lens_big = np.array([10, 20, 30, 40, 50, 60, 70, 80] * 4, dtype=np.int32)
            step_counts = []
            for r in range(4):
                tr_s = LengthBucketedDistributedBatchSampler(lens_big, batch_size=2, num_replicas=4, rank=r, seed=951)
                tr_s.set_epoch(0)
                batches = list(tr_s)
                step_counts.append(len(batches))
            self.assertEqual(len(set(step_counts)), 1)
            self.assertGreater(step_counts[0], 0)

            # Track E strict=True pretrained hist encoder round-trip
            pretrain_path = root / "pretrained_hist_transformer.pt"
            he_src = TransformerHistoryEncoder(d_model=64, n_layers=2, n_heads=4, d_ff=128)
            torch.save(he_src.state_dict(), pretrain_path)
            model_loaded = _make_small_model()
            load_pretrained_hist_encoder(model_loaded, pretrain_path)
            for k, v in he_src.state_dict().items():
                self.assertTrue(torch.equal(v, model_loaded.hist_encoder.state_dict()[k]))


if __name__ == "__main__":
    unittest.main()
