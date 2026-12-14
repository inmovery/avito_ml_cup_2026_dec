"""T-C v2 (`HSTUDCNSetRanker`) trained with the old winning recipe (see `oldrecipe_core.py`).

Launch (from the repo root, one seed on one GPU):

    python -m src.tC_hstu_ranker.train_oldrecipe --recipe configs/oldrecipe/tC_v2_oldrecipe.toml \
        --memmap-dir data/memmap --out-dir data/oldrecipe --seed 951 \
        --prandom /root/w/repo/artifacts/exploration/train_prandom.npz \
        --teacher /root/w/repo/artifacts/teachers/teacher_mean11.npy

How the wrapper attaches to the backbone:
* extras + domain vector are added to the output of `dcn_fusion` (the candidate representation
  `cand_dcn`, width `d_set`, before the history cross-attention and SetRank);
* the position head reads the input of `f_rel` (`[set_out, cand_dcn]`, width `2 * d_set`);
* the position tower `g_pos` of wave 1 is never used (`use_pos_tower=False`): the production order
  is learned by the auxiliary head instead, as in the old recipe.
"""
from __future__ import annotations

import argparse
from typing import Any, Dict

import torch.nn as nn
from torch import Tensor

try:
    from src.tC_hstu_ranker.model import HSTUDCNSetRanker
    from src.tC_hstu_ranker.oldrecipe_core import (
        FamilyAdapter,
        add_cli_args,
        load_recipe,
        run_args_from_cli,
        run_training,
    )
except ImportError:  # pragma: no cover
    from model import HSTUDCNSetRanker  # type: ignore
    from oldrecipe_core import FamilyAdapter, add_cli_args, load_recipe, run_args_from_cli, run_training  # type: ignore


def _build(cfg: Dict[str, Any]) -> nn.Module:
    return HSTUDCNSetRanker(**cfg)


def _forward_rel(base: nn.Module, batch: Dict[str, Tensor]) -> Tensor:
    return base(batch, use_pos_tower=False)


TC_ADAPTER = FamilyAdapter(
    name="tC",
    build_base=_build,
    forward_rel=_forward_rel,
    inject_module=lambda m: m.dcn_fusion,
    inject_dim=lambda m: m.d_set,
    head_module=lambda m: m.f_rel,
    head_dim=lambda m: 2 * m.d_set,
)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="T-C v2 with the old winning training recipe")
    add_cli_args(parser)
    ns = parser.parse_args(argv)
    recipe = load_recipe(ns.recipe, ns.extras)
    if recipe.get("family", "tC") not in ("", "tC"):
        raise SystemExit(f"recipe family is {recipe['family']!r}, this entry point trains tC")
    run_training(TC_ADAPTER, recipe, run_args_from_cli(ns))


if __name__ == "__main__":
    main()
