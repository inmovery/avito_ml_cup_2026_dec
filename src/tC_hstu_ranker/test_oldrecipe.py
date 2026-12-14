"""Tests of the old-recipe training mode (`oldrecipe_core.py`, `oldrecipe_optim.py`, T-C smoke run).

Run from the repo root (CPU is enough, ~1-2 min):

    python -m pytest -q src/tC_hstu_ranker/test_oldrecipe.py src/tB_e2e_trans/test_oldrecipe.py
"""
from __future__ import annotations

import copy
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from src.tC_hstu_ranker.oldrecipe_core import (
    DEFAULT_RECIPE,
    ExtraColumn,
    OldRecipeDataset,
    RunArgs,
    RunBatchSampler,
    _deep_merge,
    collate_oldrecipe,
    distillation_target,
    exploration_pool,
    listwise_loss,
    load_for_inference,
    plan_batches,
    predict_feeds,
    production_order_loss,
    production_order_target,
    read_exploration_probability,
    resolve_extras,
    run_training,
)
from src.tC_hstu_ranker.oldrecipe_optim import (
    FallbackMuon,
    Schedule,
    build_optimizers,
    muon_parameter_names,
    position_weight,
)

TC_SMALL = dict(d_hist=32, n_hist_layers=1, n_hist_heads=2, d_dcn=32, n_dcn_layers=1, d_set=32, n_cross_layers=1,
                n_set_layers=1, n_set_heads=2, d_ff=64, dropout=0.0)


# =============================================================================== synthetic data
def make_synthetic_root(root: Path, n_feeds: Dict[str, int] = None, seed: int = 7) -> Dict[str, Any]:
    """Write a tiny v2 memmap tree (train/val/test + val_meta.npz), extras, a teacher and a prandom file."""
    n_feeds = n_feeds or {"train": 160, "val": 24, "test": 20}
    rng = np.random.default_rng(seed)
    n_emb = 300
    item_emb = rng.standard_normal((n_emb, 128)).astype(np.float32)
    item_emb /= np.linalg.norm(item_emb, axis=1, keepdims=True)
    mm = root / "memmap"
    ex_root = root / "extras"
    info: Dict[str, Any] = {"memmap": mm, "extras": ex_root, "rows": {}}
    for split, nf in n_feeds.items():
        d = mm / split
        d.mkdir(parents=True, exist_ok=True)
        sizes = rng.integers(5, 40, size=nf)
        sizes[: max(1, nf // 4)] = rng.integers(50, 90, size=max(1, nf // 4))  # long feeds for the exploration pool
        hl = rng.integers(0, 30, size=nf)
        hl[0] = 0
        fi = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        hi = np.concatenate([[0], np.cumsum(hl)]).astype(np.int64)
        n, h = int(fi[-1]), int(hi[-1])
        info["rows"][split] = n
        np.save(d / "feed_indptr.npy", fi)
        np.save(d / "hist_indptr.npy", hi)
        uid = rng.integers(1, 1000, size=nf).astype(np.int64)
        uid[1] = 0
        np.save(d / "user_id.npy", uid)
        np.save(d / "user_emb_fp16.npy", rng.standard_normal((nf, 128)).astype(np.float16) * np.float16(0.1))
        np.save(d / "item_emb_fp16.npy", item_emb.astype(np.float16))
        np.save(d / "cand_item_id.npy", rng.permutation(n * 3)[:n].astype(np.int64))
        np.save(d / "cand_cat_id.npy", rng.integers(0, 60, size=n).astype(np.int16))
        eidx = rng.integers(0, n_emb, size=n).astype(np.int32)
        eidx[::9] = -1
        np.save(d / "cand_emb_idx.npy", eidx)
        np.save(d / "cand_f1_f5.npy", rng.random((n, 5), dtype=np.float32))
        np.save(d / "hist_cat_id.npy", rng.integers(0, 60, size=h).astype(np.int16))
        np.save(d / "hist_event_type.npy", rng.integers(1, 11, size=h).astype(np.int8))
        np.save(d / "hist_source.npy", rng.integers(0, 31, size=h).astype(np.int8))
        heidx = rng.integers(0, n_emb, size=h).astype(np.int32)
        heidx[::5] = -1
        np.save(d / "hist_emb_idx.npy", heidx)
        target = np.zeros(n, dtype=np.int8)
        for f in range(nf):
            if rng.random() < 0.7:
                s = int(fi[f])
                target[s + rng.integers(0, sizes[f], size=rng.integers(1, 3))] = 1
        if split == "train":
            pos = np.concatenate([rng.permutation(int(m)) for m in sizes]).astype(np.int16)
            np.save(d / "cand_pos.npy", pos)
            np.save(d / "cand_target.npy", target)
            np.save(root / "teacher.npy", rng.standard_normal(n).astype(np.float32))
            p = rng.random(nf).astype(np.float32)
            p[::7] = np.nan
            np.savez(root / "train_prandom.npz", fidx=np.arange(nf), p_random=p,
                     z=np.zeros(nf, np.float32), gap_share=np.zeros(nf, np.float32))
        elif split == "val":
            early = np.zeros(nf, dtype=bool)
            early[: nf * 2 // 3] = True
            for f in np.flatnonzero(~early):
                target[int(fi[f]):int(fi[f + 1])] = 0
            np.save(d / "cand_target_early_only.npy", target)
            np.savez(mm / "val_meta.npz", early_mask=early, is_w4=(np.arange(nf) % 3 == 0),
                     is_w4_clean=(np.arange(nf) % 6 == 0), d36_fold=(np.arange(nf) % 5).astype(np.int8))
        e = ex_root / split
        e.mkdir(parents=True, exist_ok=True)
        cnt = rng.poisson(3.0, size=n).astype(np.float32)
        cnt[::11] = np.nan
        np.save(e / "cnt.npy", cnt)
        np.save(e / "zz.npy", (rng.standard_normal(n) * 8).astype(np.float32))
        np.save(e / "v2_x1.npy", rng.standard_normal(n).astype(np.float32))
        np.save(e / "v2_x2.npy", rng.standard_normal(n).astype(np.float32))
    info["teacher"] = root / "teacher.npy"
    info["prandom"] = root / "train_prandom.npz"
    return info


EXTRA_ENTRIES = [
    {"name": "cnt", "dir": "ex", "scaling": "log_count", "rank_and_z": True},
    {"name": "cnt", "dir": "ex", "scaling": "presence"},
    {"name": "zz", "dir": "ex", "scaling": "clip_5"},
    {"glob": "v2_*", "dir": "ex", "scaling": "clip_10", "rank_and_z": True, "keep_raw": False},
]


def smoke_recipe(model_cfg: Dict[str, Any], family: str) -> Dict[str, Any]:
    return _deep_merge(DEFAULT_RECIPE, {
        "family": family, "name": f"{family}_smoke", "model": model_cfg,
        "wrapper": {"domain_embedding": True, "position_head_hidden": 32, "extra_hidden": 32},
        "targets": {"teacher_weight": 0.5, "position_weight": 0.5, "position_weight_end": 0.1},
        "schedule": {"epochs": 6, "learning_rate": 2e-3, "warmup_steps": 5, "exploration_probability": 0.3},
        "batches": {"max_candidates": 512, "max_feeds": 16, "eval_max_candidates": 1024, "eval_max_feeds": 32,
                    "num_workers": 0, "dense_stat_batches": 4},
        "eval": {"eval_every": 30, "log_every": 10},
        "extras": EXTRA_ENTRIES,
    })


def run_smoke(test: unittest.TestCase, adapter, model_cfg: Dict[str, Any], family: str) -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        info = make_synthetic_root(root)
        recipe = smoke_recipe(model_cfg, family)
        args = RunArgs(memmap_dir=info["memmap"], out_dir=root / "out", seed=951, teacher=str(info["teacher"]),
                       exploration=str(info["prandom"]), extra_dirs={"ex": str(info["extras"])}, device="cpu")
        torch.manual_seed(0)
        summary = run_training(adapter, recipe, args)
        test.assertGreaterEqual(summary["total_steps"], 50)
        test.assertGreater(summary["exploration_batches"], 0)
        val = np.load(summary["files"]["val"])
        tst = np.load(summary["files"]["test"])
        test.assertEqual(val.shape, (info["rows"]["val"],))
        test.assertEqual(tst.shape, (info["rows"]["test"],))
        test.assertEqual(val.dtype, np.float32)
        test.assertTrue(np.all(np.isfinite(val)) and np.all(np.isfinite(tst)))
        test.assertTrue(np.isfinite(summary["val_early_ndcg"]["last"]))
        # the checkpoint rebuilds the same model: same val scores (up to the tie guard's 1-ulp nudges)
        model, ck, extras = load_for_inference(adapter, Path(summary["files"]["checkpoint"]))
        ds = OldRecipeDataset(info["memmap"], "val", extras)
        again = predict_feeds(model, ds, np.arange(len(ds)), torch.device("cpu"), 1024, 32, num_workers=0)
        np.testing.assert_allclose(again, val, rtol=1e-5, atol=1e-5)


# =============================================================================== tests
class TestLosses(unittest.TestCase):
    def setUp(self) -> None:
        g = torch.Generator().manual_seed(3)
        self.scores = torch.randn(4, 9, generator=g)
        self.mask = torch.zeros(4, 9, dtype=torch.bool)
        for b, m in enumerate([9, 6, 5, 7]):
            self.mask[b, :m] = True
        self.clicks = torch.zeros(4, 9)
        self.clicks[0, [1, 4]] = 1
        self.clicks[1, 0] = 1
        self.clicks[3, [2, 3, 6]] = 1   # feed 2 has no click

    def test_listwise_ce_equals_manual(self) -> None:
        max_feeds = 16
        got = float(listwise_loss(self.scores, self.clicks, self.mask, max_feeds))
        total = 0.0
        for b in range(4):
            m = int(self.mask[b].sum())
            s = self.scores[b, :m].double().numpy()
            y = self.clicks[b, :m].double().numpy()
            if y.sum() == 0:
                continue
            logp = s - (np.log(np.exp(s - s.max()).sum()) + s.max())
            total += -(y / y.sum() * logp).sum()
        self.assertAlmostEqual(got, total / max_feeds, places=5)

    def test_padding_and_no_click_feeds_are_ignored(self) -> None:
        s2 = self.scores.clone()
        s2[~self.mask] = 1e3          # padded slots must not matter
        s2[2] = torch.randn(9) * 50   # feed without a click must not matter
        a = listwise_loss(self.scores, self.clicks, self.mask, 16)
        b = listwise_loss(s2, self.clicks, self.mask, 16)
        self.assertAlmostEqual(float(a), float(b), places=5)

    def test_kd_target_mixing(self) -> None:
        teacher = torch.randn(4, 9)
        tgt = distillation_target(self.clicks, teacher, self.mask, 0.5)
        for b in range(4):
            m = int(self.mask[b].sum())
            y = self.clicks[b, :m]
            if y.sum() == 0:
                self.assertEqual(float(tgt[b].abs().sum()), 0.0)
                continue
            soft = torch.softmax(teacher[b, :m], 0)
            exp = 0.5 * y / y.sum() + 0.5 * soft
            torch.testing.assert_close(tgt[b, :m], exp)
            self.assertAlmostEqual(float(tgt[b].sum()), 1.0, places=5)
            self.assertEqual(float(tgt[b, m:].abs().sum()), 0.0)
        # teacher centring per feed changes nothing (softmax is shift-invariant)
        shifted = teacher + torch.randn(4, 1) * 10
        torch.testing.assert_close(distillation_target(self.clicks, shifted, self.mask, 0.5), tgt)

    def test_position_target_and_loss(self) -> None:
        pos = torch.zeros(4, 9, dtype=torch.long)
        for b in range(4):
            m = int(self.mask[b].sum())
            pos[b, :m] = torch.randperm(m)
        tgt = production_order_target(pos, self.mask, 10.0)
        for b in range(4):
            m = int(self.mask[b].sum())
            exp = torch.softmax(-pos[b, :m].float() / 10.0, 0)
            torch.testing.assert_close(tgt[b, :m], exp)
            self.assertTrue(int(torch.argmax(tgt[b, :m])) == int((pos[b, :m] == 0).nonzero()[0]))
        fw = torch.tensor([1.0, 0.0, 0.4, 0.9])   # 1 - p_random
        got = float(production_order_loss(self.scores, pos, self.mask, fw, 10.0, 0.5))
        per = []
        for b in range(4):
            m = int(self.mask[b].sum())
            lp = torch.log_softmax(self.scores[b, :m], 0)
            per.append(float(-(tgt[b, :m] * lp).sum()))
        exp = 0.5 * sum(w * x for w, x in zip(fw.tolist(), per)) / float(fw.sum())
        self.assertAlmostEqual(got, exp, places=5)


class TestScheduleAndExploration(unittest.TestCase):
    def test_schedule_shape(self) -> None:
        s = Schedule.from_fraction(10_000, 2e-3, 500, 0.2)
        self.assertEqual(s.cooldown_start, 8000)
        self.assertAlmostEqual(s.learning_rate(0), 2e-3 / 500)
        self.assertAlmostEqual(s.learning_rate(249), 2e-3 * 250 / 500)
        self.assertAlmostEqual(s.learning_rate(499), 2e-3)
        for step in (500, 4000, 7999):
            self.assertAlmostEqual(s.learning_rate(step), 2e-3)
        self.assertAlmostEqual(s.learning_rate(8000), 2e-3)
        mid = s.learning_rate(9000)   # progress 0.5
        self.assertAlmostEqual(mid, 2e-3 * (0.03 + 0.97 * (1 - math.sqrt(0.5))))
        lrs = [s.learning_rate(t) for t in range(8000, 10_000)]
        self.assertTrue(all(a >= b for a, b in zip(lrs, lrs[1:])))
        self.assertAlmostEqual(s.learning_rate(9999), 2e-3 * (0.03 + 0.97 * (1 - math.sqrt(1999 / 2000))))
        self.assertGreater(s.learning_rate(9999), 0.03 * 2e-3)
        self.assertLess(s.learning_rate(9999), 0.06 * 2e-3)

    def test_position_weight_follows_lr(self) -> None:
        s = Schedule.from_fraction(10_000, 2e-3, 500, 0.2)
        self.assertEqual(position_weight(s, 0, 0.5, 0.1), 0.5)
        self.assertEqual(position_weight(s, 7999, 0.5, 0.1), 0.5)
        self.assertAlmostEqual(position_weight(s, 8000, 0.5, 0.1), 0.5)
        w9000 = position_weight(s, 9000, 0.5, 0.1)
        self.assertAlmostEqual(w9000, 0.1 + 0.4 * (1 - math.sqrt(0.5)), places=6)
        self.assertLess(abs(position_weight(s, 9999, 0.5, 0.1) - 0.1), 0.02)

    def test_plan_batches_caps_and_cover(self) -> None:
        rng = np.random.default_rng(0)
        sizes = rng.integers(5, 300, size=5000)
        feeds = np.arange(5000)
        plan = plan_batches(sizes, feeds, 4096, 64, shuffle=True, rng=rng)
        flat = np.concatenate(plan)
        self.assertEqual(sorted(flat.tolist()), feeds.tolist())
        for b in plan:
            padded = int(-(-sizes[b].max() // 16) * 16)
            self.assertLessEqual(len(b), 64)
            self.assertLessEqual(len(b) * padded, 4096)
            self.assertEqual(len(set(((sizes[b] + 15) // 16).tolist())), 1)   # one size bucket per batch

    def test_read_exploration_probability(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            p = np.array([0.9, np.nan, 0.7, 0.2, 0.95], dtype=np.float32)
            sizes = np.array([60, 80, 30, 100, 55])
            np.savez(Path(tmp) / "a.npz", fidx=np.arange(5), p_random=p)
            np.save(Path(tmp) / "b.npy", p)
            for f in ("a.npz", "b.npy"):
                got = read_exploration_probability(Path(tmp) / f, sizes, 50)
                np.testing.assert_allclose(got, [0.9, 0.0, 0.0, 0.2, 0.95])
            pool = exploration_pool(np.arange(5), got, 0.5)
            self.assertEqual(pool.tolist(), [0, 4])

    def test_exploration_batch_sampling_rate(self) -> None:
        rng = np.random.default_rng(1)
        n = 200_000
        sizes = rng.integers(5, 200, size=n)
        p = np.where(sizes >= 50, rng.random(n), 0.0).astype(np.float32)
        feeds = np.arange(n)
        pool = exploration_pool(feeds, p, 0.5)
        sampler = RunBatchSampler(sizes, feeds, pool, epochs=10, max_candidates=2048, max_feeds=32, seed=951,
                                  exploration_probability=0.02)
        sched = Schedule.from_fraction(sampler.total, 2e-3, 500, 0.2)
        sampler.configure(sched.cooldown_start)
        flags = sampler.explore_flags
        self.assertFalse(flags[: sched.cooldown_start].any())
        cool = flags[sched.cooldown_start:]
        rate = cool.mean()
        sd = math.sqrt(0.02 * 0.98 / len(cool))
        self.assertLess(abs(rate - 0.02), 5 * sd, f"rate {rate} over {len(cool)} cooldown steps")
        pool_set = set(pool.tolist())
        n_steps = 0
        for step, batch in enumerate(sampler):
            n_steps += 1
            if flags[step]:
                self.assertTrue(set(batch) <= pool_set)
                self.assertTrue(all(sizes[f] >= 50 and p[f] > 0.5 for f in batch))
        self.assertEqual(n_steps, sampler.total)
        self.assertEqual(sampler.used, int(flags.sum()))
        self.assertEqual(sampler.total, sampler.steps_per_epoch * 10)


class TestExtrasAndOptim(unittest.TestCase):
    def test_extra_scaling_and_alignment(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            info = make_synthetic_root(Path(tmp))
            cols = resolve_extras(EXTRA_ENTRIES, {"ex": str(info["extras"])})
            self.assertEqual([c.name for c in cols], ["cnt", "cnt", "zz", "v2_x1", "v2_x2"])
            ds = OldRecipeDataset(info["memmap"], "train", cols, info["teacher"], np.zeros(160, np.float32))
            raw = {n: np.load(info["extras"] / "train" / f"{n}.npy") for n in ("cnt", "zz", "v2_x1")}
            teacher = np.load(info["teacher"])
            for f in (0, 5, 77):
                s = ds[f]
                cs, ce = int(ds.feed_indptr[f]), int(ds.feed_indptr[f + 1])
                x = raw["cnt"][cs:ce]
                np.testing.assert_allclose(s["extra"][:, 0], np.nan_to_num(np.log1p(np.maximum(x, 0))), rtol=1e-6)
                np.testing.assert_array_equal(s["extra"][:, 1], (~np.isnan(x)).astype(np.float32))
                np.testing.assert_allclose(s["extra"][:, 2], np.clip(raw["zz"][cs:ce], -5, 5))
                np.testing.assert_allclose(s["extra"][:, 3], raw["v2_x1"][cs:ce])
                np.testing.assert_array_equal(s["teacher"], teacher[cs:ce])
            batch = collate_oldrecipe([ds[i] for i in (3, 4, 9)])
            self.assertEqual(batch["extra"].shape[-1], 5)
            self.assertEqual(float(batch["extra"][~batch["cand_valid"]].abs().sum()), 0.0)

    def test_dense_block_rank_and_z(self) -> None:
        from src.tC_hstu_ranker.train_oldrecipe import TC_ADAPTER
        from src.tC_hstu_ranker.oldrecipe_core import OldRecipeRanker
        cols = [ExtraColumn("a", "x", "clip_10", rank_and_z=True), ExtraColumn("b", "x", "clip_10", True, False)]
        model = OldRecipeRanker(TC_ADAPTER.build_base(TC_SMALL), TC_ADAPTER, cols, {"position_head_hidden": 16})
        self.assertEqual(model.n_dense, 1 + 4)
        extra = torch.tensor([[[1.0, 3.0], [2.0, 1.0], [2.0, 2.0], [9.0, 9.0]]])
        valid = torch.tensor([[True, True, True, False]])
        block = model.extra_block(extra, valid)
        np.testing.assert_allclose(block[0, :3, 0].numpy(), [1, 2, 2])
        np.testing.assert_allclose(block[0, :3, 1].numpy(), [0.0, 0.75, 0.75])     # pct rank of a, ties share
        a = np.array([1.0, 2.0, 2.0])
        np.testing.assert_allclose(block[0, :3, 2].numpy(), (a - a.mean()) / (a.std() + 1e-4), rtol=1e-5)
        np.testing.assert_allclose(block[0, :3, 3].numpy(), [1.0, 0.0, 0.5])        # pct rank of b

    def test_muon_split_and_fallback_matches_torch(self) -> None:
        net = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 1),
                                  torch.nn.LayerNorm(1))
        names = muon_parameter_names(net)
        self.assertEqual(names, {"0.weight"})
        opts = build_optimizers(net, 2e-3, 0.02)
        self.assertEqual(len(opts), 2)
        self.assertEqual(len(opts[1].param_groups[0]["params"]), 1)
        n_adam = sum(len(g["params"]) for g in opts[0].param_groups)
        self.assertEqual(n_adam, 5)   # 0.bias, 2.weight (decay), 2.bias, ln.weight, ln.bias
        if hasattr(torch.optim, "Muon"):
            torch.manual_seed(0)
            w1 = torch.nn.Parameter(torch.randn(24, 40))
            w2 = torch.nn.Parameter(w1.detach().clone())
            o1 = torch.optim.Muon([w1], lr=2e-3, weight_decay=0.02, momentum=0.95, nesterov=True,
                                  adjust_lr_fn="match_rms_adamw")
            o2 = FallbackMuon([w2], lr=2e-3, weight_decay=0.02, momentum=0.95, nesterov=True,
                              adjust_lr_fn="match_rms_adamw")
            for _ in range(3):
                g = torch.randn(24, 40)
                w1.grad, w2.grad = g.clone(), g.clone()
                o1.step()
                o2.step()
            torch.testing.assert_close(w1, w2, rtol=0, atol=0)


class TestSmokeTC(unittest.TestCase):
    def test_tc_oldrecipe_end_to_end_no_nan(self) -> None:
        from src.tC_hstu_ranker.train_oldrecipe import TC_ADAPTER
        run_smoke(self, TC_ADAPTER, TC_SMALL, "tC")

    def test_dry_run_and_hard_label_mode(self) -> None:
        from src.tC_hstu_ranker.train_oldrecipe import TC_ADAPTER
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            info = make_synthetic_root(Path(tmp))
            recipe = smoke_recipe(TC_SMALL, "tC")
            recipe["extras"] = []
            args = RunArgs(memmap_dir=info["memmap"], out_dir=Path(tmp) / "out", teacher="none",
                           exploration=str(info["prandom"]), device="cpu", dry_run_steps=25)
            res = run_training(TC_ADAPTER, recipe, args)
            self.assertTrue(res["dry_run"])
            self.assertGreater(res["hours_per_epoch"], 0.0)
            self.assertFalse((Path(tmp) / "out" / "checkpoints").exists())


if __name__ == "__main__":
    unittest.main()
