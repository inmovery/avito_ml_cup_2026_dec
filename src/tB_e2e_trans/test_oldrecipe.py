"""Smoke test of T-B v2 with the old recipe (shared code is tested in `src/tC_hstu_ranker/test_oldrecipe.py`).

    python -m pytest -q src/tB_e2e_trans/test_oldrecipe.py
"""
from __future__ import annotations

import unittest

import torch

from src.tB_e2e_trans.train_oldrecipe import TB_ADAPTER
from src.tC_hstu_ranker.oldrecipe_core import OldRecipeRanker
from src.tC_hstu_ranker.test_oldrecipe import run_smoke

TB_SMALL = dict(d_model=32, n_heads=2, d_ff=64, n_hist_layers=1, n_cross_layers=1, n_setrank_layers=1, dropout=0.0)


class TestSmokeTB(unittest.TestCase):
    def test_hooks_attach(self) -> None:
        model = OldRecipeRanker(TB_ADAPTER.build_base(TB_SMALL), TB_ADAPTER, (), {"position_head_hidden": 16})
        self.assertEqual(model.position_head[0].normalized_shape, (96,))
        self.assertIsNone(model.extra_mlp)
        self.assertEqual(tuple(model.domain.weight.shape), (2, 32))

    def test_tb_oldrecipe_end_to_end_no_nan(self) -> None:
        torch.manual_seed(0)
        run_smoke(self, TB_ADAPTER, TB_SMALL, "tB")


if __name__ == "__main__":
    unittest.main()
