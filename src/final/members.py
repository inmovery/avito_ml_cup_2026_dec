"""Загрузка участников ансамбля и z-пулы семейств.

Семейство задаётся в TOML секцией ``[families.<имя>]`` со списками файлов ``val`` и ``test``
(T-B и T-C по сидам, T-D по библиотекам). Пул семейства — среднее z-оценок участников внутри ленты.
Пример: src/final/final_ensemble.example.toml.

Запуск:  python -m src.final.members --config src/final/final_ensemble.toml
Пишет <out_dir>/pools/<family>_{val,test}.npy (float32, порядок строк memmap) и отчёт по val.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.final.common import (
    Layout,
    feed_zscore,
    fmt_paired,
    load_layout,
    load_toml,
    ndcg_per_feed,
    paired,
    resolve,
    save_npy,
)

SPLITS = ("val", "test")


def pool_z(layout: Layout, arrays) -> np.ndarray:
    """Среднее z-оценок участников."""
    arrays = list(arrays)
    if not arrays:
        raise ValueError("empty member list")
    return np.mean([feed_zscore(layout, a) for a in arrays], 0)


@dataclass
class Plan:
    root: Path
    out_dir: Path
    memmap: Path
    sample_submission: Path
    base_family: str | None
    families: dict[str, dict]            # name -> {"val": [..], "test": [..]}
    raw: dict


def load_plan(config_path: str | Path) -> Plan:
    cfg = load_toml(config_path)
    root = Path(cfg.get("root", Path.cwd()))
    R = lambda p: resolve(p, root)  # noqa: E731
    data = cfg.get("data", {})
    fams = {}
    for name, f in cfg.get("families", {}).items():
        fams[name] = {s: [R(p) for p in f[s]] for s in SPLITS}
        if len(fams[name]["val"]) != len(fams[name]["test"]):
            raise ValueError(f"family {name}: {len(f['val'])} val files but {len(f['test'])} test files")
    return Plan(
        root=root, out_dir=R(cfg.get("out_dir", "data/final")), memmap=R(data.get("memmap", "data/memmap")),
        sample_submission=R(data.get("sample_submission", "sample_submission.parquet")),
        base_family=cfg.get("blend", {}).get("base"), families=fams, raw=cfg,
    )


def build_family_pools(plan: Plan, split: str, allow_missing: bool = False, log=print) -> dict[str, np.ndarray]:
    """Пулы всех семейств одного сплита (float32)."""
    layout = load_layout(plan.memmap / split)
    pools: dict[str, np.ndarray] = {}
    for name, f in plan.families.items():
        miss = [p for p in f[split] if not p.exists()]
        if miss:
            msg = f"[members] {name}/{split}: {len(miss)} files missing, e.g. {miss[0]}"
            if not allow_missing:
                raise FileNotFoundError(msg)
            log(msg + " -> skipped")
            continue
        arrays = []
        for p in f[split]:
            a = np.load(p)
            if len(a) != layout.n_rows:
                raise ValueError(f"{p}: {len(a)} rows, {split} has {layout.n_rows}")
            arrays.append(a)
        pools[name] = pool_z(layout, arrays)
        if not np.isfinite(pools[name]).all():
            raise ValueError(f"family {name}/{split} has NaN/inf")
        log(f"[members] {name}/{split}: {len(arrays)} files")
    return pools


def load_val_labels(memmap: Path) -> tuple[np.ndarray, np.ndarray]:
    """(y[int8, строки val], early_mask[bool, ленты val])."""
    y = np.asarray(np.load(memmap / "val" / "cand_target_locked_full.npy")).astype(np.int8)
    meta = np.load(memmap / "val_meta.npz")
    return y, np.asarray(meta["early_mask"], bool)


def report_pools(plan: Plan, pools: dict[str, np.ndarray], log=print) -> dict:
    v2 = load_layout(plan.memmap / "val")
    y, early = load_val_labels(plan.memmap)
    nd = {k: ndcg_per_feed(v2, v, y) for k, v in pools.items()}
    base = plan.base_family if plan.base_family in nd else None
    out = {}
    for k, v in nd.items():
        row = {"all": float(v.mean()), "early": float(v[early].mean()), "late": float(v[~early].mean())}
        if base and k != base:
            row["vs_base"] = paired(v, nd[base])
            log(f"  {k:<24} all={row['all']:.5f} early={row['early']:.5f} late={row['late']:.5f} "
                f"vs {base}: {fmt_paired(row['vs_base'])}")
        else:
            log(f"  {k:<24} all={row['all']:.5f} early={row['early']:.5f} late={row['late']:.5f}")
        out[k] = row
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--allow-missing", action="store_true", help="пропускать семейства с недостающими файлами")
    ap.add_argument("--splits", default="val,test")
    args = ap.parse_args(argv)
    plan = load_plan(args.config)
    out = plan.out_dir / "pools"
    for split in args.splits.split(","):
        pools = build_family_pools(plan, split, args.allow_missing)
        for k, v in pools.items():
            save_npy(out / f"{k}_{split}.npy", v.astype(np.float32))
        if split == "val":
            print("[members] val NDCG per family pool:")
            rep = report_pools(plan, pools)
            (plan.out_dir / "reports").mkdir(parents=True, exist_ok=True)
            with open(plan.out_dir / "reports" / "pools_val.json", "w", encoding="utf-8") as fh:
                json.dump(rep, fh, indent=2, ensure_ascii=False)
    print(f"[members] pools written to {out}")


if __name__ == "__main__":
    main()
