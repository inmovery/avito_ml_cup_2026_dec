"""Unit tests for Wave 1 · Track E (`tE_pretrain`).

Covers:
(a) Zero references to forbidden candidate/target memmaps in `dataset.py`,
    `train_pretrain.py`, `encoders.py`, and `__init__.py`.
(b) `user_id == 0` deduplication guard preserves distinct anonymous histories
    while collapsing exact duplicate history snapshots; verifies chronological
    `old -> new` reversal, `age_pos`, and length-bucketed DDP sampler.
(c) Strict causal masking for both `TransformerHistoryEncoder` and
    `HSTUHistoryEncoder`: mutating future event `t+1` does not change `0..t`.
(d) Strict `-1` (`hist_emb_idx == -1`) masking in `float32` `InfoNCE` with
    finite `bf16` gradients (causal for both arches + MLM for transformer),
    including false-negative `item_id` masking and all-missing embedding batch.
(e) `H == 0` and `H == 1` safety (zero NaNs in forward/backward, exact zeros
    on invalid slots) for both encoders and batch collation.
(f) Held-out `val` `Recall@10` / `MRR` evaluation and pure float32 CPU
    `state_dict` export/reload with `strict=True` (54 Transformer keys,
    68 HSTU keys).
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

try:
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    HAS_ML_DEPS = True
except ImportError:  # pragma: no cover - local static-check environment
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    HAS_ML_DEPS = False

if HAS_ML_DEPS:
    from dataset import (
        HistoryPretrainDataset,
        LengthBucketedDistributedSampler,
        ValHistoryEvalDataset,
        build_val_candidate_pool,
        collate_history_batch,
        collate_val_eval_batch,
        deduplicate_history_feeds,
    )
    from encoders import (
        HSTUHistoryEncoder,
        TransformerHistoryEncoder,
        build_history_encoder,
    )
    from train_pretrain import (
        PretrainWrapper,
        evaluate_val_histories,
        save_encoder_state_dict,
    )


def _write_synthetic_history_split(
    split_dir: Path,
    histories: List[Tuple[int, int, List[Tuple[int, int, int, int, int]]]],
    item_emb_fp16: "np.ndarray",
) -> None:
    """Write a synthetic history-only memmap split (raw newest -> oldest order).

    Each feed tuple: `(feed_id, user_id, events)` where each event is
    `(item_id, cat_id, event_type, source, emb_idx)`.
    """
    split_dir.mkdir(parents=True, exist_ok=True)
    n_feeds = len(histories)
    feed_id = np.empty(n_feeds, dtype=np.int64)
    user_id = np.empty(n_feeds, dtype=np.int64)
    hist_indptr = np.zeros(n_feeds + 1, dtype=np.int64)

    flat_item: List[int] = []
    flat_cat: List[int] = []
    flat_et: List[int] = []
    flat_src: List[int] = []
    flat_eidx: List[int] = []

    ptr = 0
    for i, (fid, uid, events) in enumerate(histories):
        feed_id[i] = fid
        user_id[i] = uid
        for it, cat, et, src, eidx in events:
            flat_item.append(it)
            flat_cat.append(cat)
            flat_et.append(et)
            flat_src.append(src)
            flat_eidx.append(eidx)
        ptr += len(events)
        hist_indptr[i + 1] = ptr

    np.save(split_dir / "feed_id.npy", feed_id)
    np.save(split_dir / "user_id.npy", user_id)
    np.save(split_dir / "hist_indptr.npy", hist_indptr)
    np.save(split_dir / "hist_item_id.npy", np.asarray(flat_item, dtype=np.int64))
    np.save(split_dir / "hist_cat_id.npy", np.asarray(flat_cat, dtype=np.int16))
    np.save(split_dir / "hist_event_type.npy", np.asarray(flat_et, dtype=np.int8))
    np.save(split_dir / "hist_source.npy", np.asarray(flat_src, dtype=np.int8))
    np.save(split_dir / "hist_emb_idx.npy", np.asarray(flat_eidx, dtype=np.int32))
    np.save(split_dir / "item_emb_fp16.npy", item_emb_fp16.astype(np.float16))


class TestTrackEZeroTargetLeakage(unittest.TestCase):
    """(a) Static check: zero references to forbidden target/candidate files."""

    def test_zero_references_to_cand_target_and_candidate_files(self) -> None:
        forbidden = (
            "cand_" + "target",
            "cand_" + "item_id",
            "cand_" + "f1_f5",
            "cand_" + "pos",
            "cand_" + "cat_id",
            "cand_" + "emb_idx",
            "feed_" + "indptr",
        )
        checked_files = ("dataset.py", "train_pretrain.py", "encoders.py", "__init__.py")
        for fname in checked_files:
            src = (THIS_DIR / fname).read_text(encoding="utf-8")
            for token in forbidden:
                self.assertNotIn(
                    token,
                    src,
                    msg=f"Forbidden target/candidate reference {token!r} found in {fname}",
                )


@unittest.skipUnless(HAS_ML_DEPS, "Requires torch and numpy")
class TestTrackEPretrain(unittest.TestCase):
    """Tests (b)-(f) for dataset dedup, causality, InfoNCE/bf16, edge lengths, and eval/export."""

    def _make_normed_embs(self, n_items: int, seed: int = 123) -> "np.ndarray":
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((n_items, 128)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        return x.astype(np.float16)

    def test_b_anon_user_zero_dedup_guard_and_chronological_reversal(self) -> None:
        """(b) `user_id == 0` distinct anonymous histories must NOT be collapsed."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            embs = self._make_normed_embs(32)

            # Feeds in raw newest -> oldest order:
            # 0: anon user A, [10, 20, 30]
            # 1: anon user B, [40, 50, 60] (distinct -> MUST KEEP)
            # 2: anon user C, [10, 30, 20] (different order -> MUST KEEP)
            # 3: anon dup of A, [10, 20, 30] (exact duplicate -> collapsed)
            # 4: known user 77, [10, 20, 30] (distinct user_id -> MUST KEEP)
            # 5: known user 77 dup, [10, 20, 30] (exact duplicate -> collapsed)
            # 6: known user 77 later snapshot, [11, 10, 20, 30] (new event -> MUST KEEP)
            # 7: short H=1 feed (filtered out by min_len=2)
            # 8: empty H=0 feed (filtered out by min_len=2)
            feeds = [
                (100, 0, [(10, 1, 2, 3, 1), (20, 2, 3, 4, -1), (30, 3, 4, 5, 3)]),
                (101, 0, [(40, 4, 1, 2, 4), (50, 5, 2, 3, 5), (60, 6, 3, 4, 6)]),
                (102, 0, [(10, 1, 2, 3, 1), (30, 3, 4, 5, 3), (20, 2, 3, 4, -1)]),
                (103, 0, [(10, 1, 2, 3, 1), (20, 2, 3, 4, -1), (30, 3, 4, 5, 3)]),
                (104, 77, [(10, 1, 2, 3, 1), (20, 2, 3, 4, -1), (30, 3, 4, 5, 3)]),
                (105, 77, [(10, 1, 2, 3, 1), (20, 2, 3, 4, -1), (30, 3, 4, 5, 3)]),
                (106, 77, [(11, 1, 2, 3, 2), (10, 1, 2, 3, 1), (20, 2, 3, 4, -1), (30, 3, 4, 5, 3)]),
                (107, 88, [(99, 1, 1, 1, 7)]),
                (108, 0, []),
            ]
            _write_synthetic_history_split(root / "train", feeds, embs)

            sp_idx, f_idx, eff_lens, stats = deduplicate_history_feeds(
                data_dir=root,
                splits=("train",),
                min_len=2,
                max_len=256,
                dedup=True,
            )

            self.assertEqual(stats.total_raw_feeds, 9)
            self.assertEqual(stats.total_after_min_len, 7)
            self.assertEqual(stats.anon_user_before_dedup, 4)
            # 3 distinct anonymous histories preserved (NOT collapsed to 1!)
            self.assertEqual(stats.anon_user_after_dedup, 3)
            self.assertEqual(stats.known_user_before_dedup, 3)
            self.assertEqual(stats.known_user_after_dedup, 2)
            self.assertEqual(stats.total_after_dedup, 5)
            self.assertEqual(f_idx.tolist(), [0, 1, 2, 4, 6])

            # Verify chronological old -> new reversal & age_pos convention on feed 0
            ds = HistoryPretrainDataset(root, ("train",), sp_idx, f_idx, eff_lens)
            item0 = ds[0]
            # Raw was [10 (newest), 20 (mid, emb=-1), 30 (oldest)] -> reversed [30, 20, 10]
            self.assertEqual(item0["hist_item_id"].tolist(), [30, 20, 10])
            self.assertEqual(item0["hist_age_pos"].tolist(), [2, 1, 0])
            self.assertEqual(item0["hist_emb_valid"].tolist(), [1.0, 0.0, 1.0])
            self.assertTrue(np.allclose(item0["hist_emb"][1], 0.0))

            # Verify LengthBucketedDistributedSampler synchronizes across ranks
            sampler_r0 = LengthBucketedDistributedSampler(
                eff_lens, batch_size=2, num_replicas=2, rank=0, shuffle=True, drop_last=True, seed=951
            )
            sampler_r1 = LengthBucketedDistributedSampler(
                eff_lens, batch_size=2, num_replicas=2, rank=1, shuffle=True, drop_last=True, seed=951
            )
            b0 = list(sampler_r0)
            b1 = list(sampler_r1)
            self.assertEqual(len(b0), len(b1))
            self.assertGreaterEqual(len(b0), 1)
            # Batches for rank 0 and rank 1 are disjoint within a super-batch
            for row0, row1 in zip(b0, b1):
                self.assertTrue(set(row0).isdisjoint(set(row1)))

    def test_c_causal_masking_no_future_leakage(self) -> None:
        """(c) Mutating future event t+1 must NOT change causal encoder output at 0..t."""
        torch.manual_seed(951)
        bsz, seq_len = 3, 12
        t_cut = 5

        hist_emb = torch.randn(bsz, seq_len, 128)
        hist_emb_valid = torch.ones(bsz, seq_len)
        hist_emb_valid[:, 2] = 0.0
        hist_emb[:, 2] = 0.0
        hist_cat = torch.randint(0, 54, (bsz, seq_len))
        hist_et = torch.randint(1, 11, (bsz, seq_len))
        hist_src = torch.randint(0, 31, (bsz, seq_len))
        hist_age_pos = torch.arange(seq_len - 1, -1, -1).unsqueeze(0).expand(bsz, -1).clone()
        hist_valid = torch.ones(bsz, seq_len, dtype=torch.bool)
        hist_valid[2, 9:] = False

        # Mutate future positions t_cut+1 .. seq_len-1
        mut_emb = hist_emb.clone()
        mut_emb[:, t_cut + 1 :] = torch.randn_like(mut_emb[:, t_cut + 1 :]) * 5.0
        mut_emb_valid = hist_emb_valid.clone()
        mut_emb_valid[:, t_cut + 1 :] = 1.0 - mut_emb_valid[:, t_cut + 1 :]
        mut_cat = hist_cat.clone()
        mut_cat[:, t_cut + 1 :] = (mut_cat[:, t_cut + 1 :] + 7) % 54
        mut_et = hist_et.clone()
        mut_et[:, t_cut + 1 :] = ((mut_et[:, t_cut + 1 :] + 3) % 10) + 1
        mut_src = hist_src.clone()
        mut_src[:, t_cut + 1 :] = (mut_src[:, t_cut + 1 :] + 5) % 31
        mut_age_pos = hist_age_pos.clone()
        mut_age_pos[:, t_cut + 1 :] = 0

        encoders = [
            TransformerHistoryEncoder(d_model=64, n_layers=2, n_heads=4, d_ff=128, dropout=0.0),
            HSTUHistoryEncoder(d_model=64, n_layers=2, n_heads=4, dropout=0.0),
        ]
        for enc in encoders:
            enc.eval()
            with torch.no_grad():
                out1 = enc(
                    hist_emb, hist_emb_valid, hist_cat, hist_et, hist_src, hist_age_pos, hist_valid, causal=True
                )
                out2 = enc(
                    mut_emb, mut_emb_valid, mut_cat, mut_et, mut_src, mut_age_pos, hist_valid, causal=True
                )
                max_diff = float((out1[:, : t_cut + 1] - out2[:, : t_cut + 1]).abs().max().item())
                self.assertLess(
                    max_diff,
                    1e-5,
                    msg=f"{enc.__class__.__name__} leaked future token into 0..{t_cut}: max_diff={max_diff}",
                )

                # Sanity check: bidirectional mode SHOULD reflect future mutation
                bi1 = enc(
                    hist_emb, hist_emb_valid, hist_cat, hist_et, hist_src, hist_age_pos, hist_valid, causal=False
                )
                bi2 = enc(
                    mut_emb, mut_emb_valid, mut_cat, mut_et, mut_src, mut_age_pos, hist_valid, causal=False
                )
                bi_diff = float((bi1[:, : t_cut + 1] - bi2[:, : t_cut + 1]).abs().max().item())
                self.assertGreater(
                    bi_diff,
                    1e-4,
                    msg=f"{enc.__class__.__name__} bidirectional mode did not attend to future tokens",
                )

    def test_d_missing_emb_masked_in_infonce_and_finite_bf16_grads(self) -> None:
        """(d) `hist_emb_idx == -1` cleanly masked in InfoNCE with finite bf16 grads."""
        torch.manual_seed(951)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        bsz, seq_len = 4, 16

        embs = torch.randn(bsz, seq_len, 128, device=device)
        embs = torch.nn.functional.normalize(embs, dim=-1)
        emb_valid = torch.ones(bsz, seq_len, device=device)
        # Mark ~40% of positions as missing (-1) and zero their vectors
        missing_mask = (torch.arange(seq_len, device=device).unsqueeze(0) % 3 == 0).expand(bsz, -1)
        emb_valid[missing_mask] = 0.0
        embs[missing_mask] = 0.0

        # Include repeated item_ids to exercise false-negative masking in InfoNCE
        item_ids = torch.randint(1, 8, (bsz, seq_len), device=device)
        batch = {
            "hist_emb": embs,
            "hist_emb_valid": emb_valid,
            "hist_cat": torch.randint(0, 54, (bsz, seq_len), device=device),
            "hist_et": torch.randint(1, 11, (bsz, seq_len), device=device),
            "hist_src": torch.randint(0, 31, (bsz, seq_len), device=device),
            "hist_age_pos": torch.arange(seq_len - 1, -1, -1, device=device).unsqueeze(0).expand(bsz, -1),
            "hist_valid": torch.ones(bsz, seq_len, dtype=torch.bool, device=device),
            "hist_item_id": item_ids,
        }

        expected_valid_nce_pairs = int((emb_valid[:, 1:] > 0.5).sum().item())

        configs = [
            ("transformer", TransformerHistoryEncoder(d_model=64, n_layers=2, n_heads=4, d_ff=128), ("causal", "mlm")),
            ("hstu", HSTUHistoryEncoder(d_model=64, n_layers=2, n_heads=4), ("causal",)),
        ]
        for name, enc, modes in configs:
            wrapper = PretrainWrapper(enc, d_model=64).to(device=device)
            for mode in modes:
                wrapper.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
                    loss, stats = wrapper(batch, mode=mode, max_queries=4096, mlm_mask_ratio=0.25)

                self.assertTrue(torch.isfinite(loss).item(), msg=f"{name}/{mode} non-finite loss")
                if mode == "causal":
                    self.assertEqual(int(stats["n_nce_pairs"]), expected_valid_nce_pairs)
                loss.backward()

                for pname, p in wrapper.named_parameters():
                    self.assertIsNotNone(p.grad, msg=f"{name}/{mode} missing grad for {pname}")
                    self.assertTrue(
                        torch.isfinite(p.grad).all().item(),
                        msg=f"{name}/{mode} non-finite grad for {pname}",
                    )

            # Edge case: ALL embeddings missing (-1) in a batch must stay finite
            all_missing = dict(batch)
            all_missing["hist_emb"] = torch.zeros_like(embs)
            all_missing["hist_emb_valid"] = torch.zeros_like(emb_valid)
            wrapper.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
                loss_m, stats_m = wrapper(all_missing, mode="causal")
            self.assertTrue(torch.isfinite(loss_m).item(), msg=f"{name} all-missing non-finite loss")
            self.assertEqual(int(stats_m["n_nce_pairs"]), 0)
            loss_m.backward()
            for pname, p in wrapper.named_parameters():
                self.assertIsNotNone(p.grad, msg=f"{name} all-missing missing grad for {pname}")
                self.assertTrue(torch.isfinite(p.grad).all().item())

    def test_e_zero_and_one_length_history_safety(self) -> None:
        """(e) `H == 0` and `H == 1` histories must produce zero NaNs in forward & backward."""
        torch.manual_seed(951)

        # Verify collate_history_batch with H == 0 always pads to L >= 1
        empty_sample = {
            "length": 0,
            "hist_emb": np.zeros((0, 128), dtype=np.float32),
            "hist_emb_valid": np.zeros((0,), dtype=np.float32),
            "hist_cat": np.zeros((0,), dtype=np.int64),
            "hist_et": np.zeros((0,), dtype=np.int64),
            "hist_src": np.zeros((0,), dtype=np.int64),
            "hist_age_pos": np.zeros((0,), dtype=np.int64),
            "hist_item_id": np.zeros((0,), dtype=np.int64),
        }
        collated_empty = collate_history_batch([empty_sample, empty_sample])
        self.assertEqual(tuple(collated_empty["hist_emb"].shape), (2, 1, 128))
        self.assertFalse(collated_empty["hist_valid"].any().item())

        # Mixed lengths: H=0, H=1, H=5 padded to L=5
        bsz, seq_len = 3, 5
        hist_emb = torch.randn(bsz, seq_len, 128)
        hist_emb_valid = torch.zeros(bsz, seq_len)
        hist_valid = torch.zeros(bsz, seq_len, dtype=torch.bool)
        # row 0: H=0 (all False)
        # row 1: H=1
        hist_valid[1, :1] = True
        hist_emb_valid[1, :1] = 1.0
        # row 2: H=5
        hist_valid[2, :] = True
        hist_emb_valid[2, :] = 1.0

        hist_cat = torch.randint(0, 54, (bsz, seq_len))
        hist_et = torch.randint(1, 11, (bsz, seq_len))
        hist_src = torch.randint(0, 31, (bsz, seq_len))
        hist_age_pos = torch.zeros(bsz, seq_len, dtype=torch.long)
        hist_age_pos[2] = torch.tensor([4, 3, 2, 1, 0])

        for enc in (
            TransformerHistoryEncoder(d_model=64, n_layers=2, n_heads=4, d_ff=128),
            HSTUHistoryEncoder(d_model=64, n_layers=2, n_heads=4),
        ):
            for causal in (True, False):
                # Test 1: all-empty batch (H=0, L=1)
                enc.zero_grad(set_to_none=True)
                out_e = enc(
                    collated_empty["hist_emb"],
                    collated_empty["hist_emb_valid"],
                    collated_empty["hist_cat"],
                    collated_empty["hist_et"],
                    collated_empty["hist_src"],
                    collated_empty["hist_age_pos"],
                    collated_empty["hist_valid"],
                    causal=causal,
                )
                self.assertTrue(torch.isfinite(out_e).all().item())
                self.assertEqual(float(out_e.abs().max().item()), 0.0)
                out_e.sum().backward()
                for p in enc.parameters():
                    if p.grad is not None:
                        self.assertTrue(torch.isfinite(p.grad).all().item())

                # Test 2: mixed H=0, H=1, H=5
                enc.zero_grad(set_to_none=True)
                out_m = enc(
                    hist_emb, hist_emb_valid, hist_cat, hist_et, hist_src, hist_age_pos, hist_valid, causal=causal
                )
                self.assertTrue(torch.isfinite(out_m).all().item())
                self.assertEqual(float(out_m[~hist_valid].abs().max().item()), 0.0)
                out_m.sum().backward()
                for p in enc.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all().item())

    def test_f_val_eval_recall_mrr_and_pure_state_dict_strict_reload(self) -> None:
        """(f) Held-out val Recall@10/MRR evaluation and pure strict=True state_dict export."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            n_items = 64
            embs = self._make_normed_embs(n_items, seed=951)

            # Build synthetic val histories: 12 feeds, 10 eligible (H>=2 & newest emb_idx>=0),
            # 1 ineligible with newest emb_idx == -1, 1 ineligible with H == 1.
            val_feeds = []
            for i in range(10):
                t_id = i + 1
                events = [
                    (t_id, i % 10, (i % 5) + 1, i % 8, t_id),  # newest target
                    (t_id + 10, (i + 1) % 10, 2, 1, t_id + 10),
                    (t_id + 20, (i + 2) % 10, 3, 2, -1),
                    (t_id + 30, (i + 3) % 10, 4, 3, t_id + 30),
                ]
                val_feeds.append((1000 + i, 500 + i, events))
            val_feeds.append((1010, 510, [(50, 1, 1, 1, -1), (51, 2, 2, 2, 51)]))  # newest missing
            val_feeds.append((1011, 511, [(52, 1, 1, 1, 52)]))  # H=1
            _write_synthetic_history_split(root / "val", val_feeds, embs)

            val_ds = ValHistoryEvalDataset(root / "val", max_len=256)
            self.assertEqual(len(val_ds), 10)
            pool_embs_np, pool_ids_np = build_val_candidate_pool(root / "val", pool_size=4096, seed=951)
            self.assertGreaterEqual(len(pool_ids_np), 20)

            val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, collate_fn=collate_val_eval_batch)
            device = torch.device("cpu")

            expected_key_sets = {
                "transformer": {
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
                    *{
                        f"layers.{i}.{suffix}"
                        for i in range(4)
                        for suffix in (
                            "norm1.weight",
                            "norm1.bias",
                            "qkv.weight",
                            "proj.weight",
                            "norm2.weight",
                            "norm2.bias",
                            "fc1.weight",
                            "fc1.bias",
                            "fc2.weight",
                            "fc2.bias",
                        )
                    },
                },
                "hstu": {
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
                    *{
                        f"layers.{i}.{suffix}"
                        for i in range(6)
                        for suffix in (
                            "norm_in.weight",
                            "norm_in.bias",
                            "uvqk.weight",
                            "uvqk.bias",
                            "rel_pos_bias.weight",
                            "norm_out.weight",
                            "norm_out.bias",
                            "out_proj.weight",
                            "out_proj.bias",
                        )
                    },
                },
            }

            for arch, expected_keys in (("transformer", 54), ("hstu", 68)):
                enc = build_history_encoder(arch)
                self.assertEqual(len(enc.state_dict()), expected_keys)
                self.assertEqual(set(enc.state_dict().keys()), expected_key_sets[arch])
                wrapper = PretrainWrapper(enc, d_model=enc.d_model)

                metrics = evaluate_val_histories(
                    wrapper=wrapper,
                    val_loader=val_loader,
                    pool_embs=torch.from_numpy(pool_embs_np),
                    pool_item_ids=torch.from_numpy(pool_ids_np),
                    device=device,
                    use_bf16=False,
                )
                self.assertEqual(int(metrics["n_eval"]), 10)
                for key in ("recall_at_1", "recall_at_10", "mrr", "cat_acc", "et_acc"):
                    self.assertGreaterEqual(metrics[key], 0.0)
                    self.assertLessEqual(metrics[key], 1.0)
                self.assertLessEqual(metrics["recall_at_1"], metrics["recall_at_10"])

                # Save pure encoder state_dict and reload into fresh canonical encoder with strict=True
                ckpt_path = root / f"pretrained_hist_{arch}.pt"
                info = save_encoder_state_dict(enc, ckpt_path)
                self.assertEqual(info["n_keys"], expected_keys)

                loaded_sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                self.assertIsInstance(loaded_sd, dict)
                self.assertEqual(len(loaded_sd), expected_keys)
                for k, v in loaded_sd.items():
                    self.assertEqual(v.dtype, torch.float32, msg=f"{arch} key {k} not float32")
                    self.assertEqual(v.device.type, "cpu", msg=f"{arch} key {k} not CPU tensor")
                    self.assertFalse(k.startswith("module."), msg=f"Unexpected DDP prefix in {k}")
                    self.assertFalse(k.startswith("encoder."), msg=f"Unexpected wrapper prefix in {k}")

                fresh = build_history_encoder(arch)
                fresh.load_state_dict(loaded_sd, strict=True)
                enc.eval()
                fresh.eval()
                sample_batch = next(iter(val_loader))
                with torch.no_grad():
                    y1 = enc(
                        sample_batch["hist_emb"],
                        sample_batch["hist_emb_valid"],
                        sample_batch["hist_cat"],
                        sample_batch["hist_et"],
                        sample_batch["hist_src"],
                        sample_batch["hist_age_pos"],
                        sample_batch["hist_valid"],
                        causal=True,
                    )
                    y2 = fresh(
                        sample_batch["hist_emb"],
                        sample_batch["hist_emb_valid"],
                        sample_batch["hist_cat"],
                        sample_batch["hist_et"],
                        sample_batch["hist_src"],
                        sample_batch["hist_age_pos"],
                        sample_batch["hist_valid"],
                        causal=True,
                    )
                self.assertTrue(torch.equal(y1, y2))

            # Verify exact rank math on a perfect predictor (outputs exact target embedding of feed 0)
            oracle_enc = TransformerHistoryEncoder(d_model=128, n_layers=1, n_heads=4, d_ff=128, dropout=0.0)
            oracle = PretrainWrapper(oracle_enc, d_model=128)
            with torch.no_grad():
                oracle.emb_head[0].weight.zero_()
                oracle.emb_head[0].bias.zero_()
                oracle.emb_head[2].weight.zero_()
                # Constant prediction equal to item 1's embedding -> feed 0 (target=item 1) gets rank 1
                oracle.emb_head[2].bias.copy_(torch.from_numpy(embs[1].astype(np.float32)))

            single_val_loader = DataLoader(
                [val_ds[0]], batch_size=1, shuffle=False, collate_fn=collate_val_eval_batch
            )
            perfect_metrics = evaluate_val_histories(
                wrapper=oracle,
                val_loader=single_val_loader,
                pool_embs=torch.from_numpy(pool_embs_np),
                pool_item_ids=torch.from_numpy(pool_ids_np),
                device=device,
                use_bf16=False,
            )
            self.assertAlmostEqual(perfect_metrics["recall_at_1"], 1.0, places=6)
            self.assertAlmostEqual(perfect_metrics["recall_at_10"], 1.0, places=6)
            self.assertAlmostEqual(perfect_metrics["mrr"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
