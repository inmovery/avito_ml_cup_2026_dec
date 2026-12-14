"""T-B v2 (`E2ESetRankTransformer`) trained with the old winning recipe.

The recipe code (losses, Muon + cooldown schedule, exploration batches, distillation target, extra
inputs, dataset, prediction) lives in `src/tC_hstu_ranker/oldrecipe_core.py` and is shared with T-C;
this module only says how to attach to the T-B backbone:

* extras + domain vector are added to the output of `cand_encoder` (`h_cand`, width `d_model`,
  before the cross-attention and SetRank blocks);
* the position head reads the input of `head.rel_head` (`[h_setrank, h_cross, h_cand]`, `3 * d_model`);
* the wave-1 position tower is never used (`use_pos_tower=False`).

The T-B model is fed by the T-C memmap dataset: both read the same memmaps, reverse the history to
old -> new with the same clipping, and produce the same tensor names.

Launch (from the repo root):

    python -m src.tB_e2e_trans.train_oldrecipe --recipe configs/oldrecipe/tB_v2_oldrecipe.toml \
        --memmap-dir data/memmap --out-dir data/oldrecipe --seed 951 --prandom <train_prandom.npz> \
        --teacher <teacher_mean11.npy>
"""
from __future__ import annotations

import argparse
from typing import Any, Dict

import torch.nn as nn
from torch import Tensor

from src.tB_e2e_trans.model import E2ESetRankTransformer
from src.tC_hstu_ranker.oldrecipe_core import (
    FamilyAdapter,
    add_cli_args,
    load_recipe,
    run_args_from_cli,
    run_training,
)

_KEYS = ("cand_emb", "cand_emb_valid", "cand_cat", "cand_f1_f5", "cand_valid", "user_emb", "is_anon_user",
         "hist_emb", "hist_emb_valid", "hist_cat", "hist_et", "hist_src", "hist_age_pos", "hist_valid")


def _build(cfg: Dict[str, Any]) -> nn.Module:
    return E2ESetRankTransformer(**cfg)


def _forward_rel(base: nn.Module, batch: Dict[str, Tensor]) -> Tensor:
    out = base(**{k: batch[k] for k in _KEYS}, cand_pos=None, use_pos_tower=False)
    return out["f_rel"]


TB_ADAPTER = FamilyAdapter(
    name="tB",
    build_base=_build,
    forward_rel=_forward_rel,
    inject_module=lambda m: m.cand_encoder,
    inject_dim=lambda m: m.d_model,
    head_module=lambda m: m.head.rel_head,
    head_dim=lambda m: 3 * m.d_model,
)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="T-B v2 with the old winning training recipe")
    add_cli_args(parser)
    ns = parser.parse_args(argv)
    recipe = load_recipe(ns.recipe, ns.extras)
    if recipe.get("family", "tB") not in ("", "tB"):
        raise SystemExit(f"recipe family is {recipe['family']!r}, this entry point trains tB")
    run_training(TB_ADAPTER, recipe, run_args_from_cli(ns))


if __name__ == "__main__":
    main()
