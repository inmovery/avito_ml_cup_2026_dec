"""Загрузка участников ансамбля, перевод в порядок v2, z-пулы семейств.

Семейства (см. TOML, пример: src/final/final_ensemble.example.toml):

* ``oldrecipe`` — точное воспроизведение пула старого пакета (avito_ranker/ensemble/build.py):
    pool_b(S) = mean_m z(m, ветка b)                      b ∈ {finetuned, train_only}
    w         = 0.4 на лентах < 50 кандидатов, иначе 0.2   (float32 на строку)
    B_b       = (1 - w) z(pool_b(full_view)) + w z(pool_b(popularity_light))
    final     = 0.5 z(B_ft) + 0.5 z(B_to)
  Считается в порядке строк пакета на его раскладке лент (тот же float32-кернел numba и тот же
  порядок суммирования), затем переводится в порядок v2 через pkg2v2.
* ``old_<группа>`` — дополнительные группы студентов старого рецепта ([oldrecipe.groups], например
  v2plus, gen2): mean z по участникам в каждой ветке, затем 0.5 z(ft) + 0.5 z(to). Группы из
  ``fold_into_full_view`` вместо этого добавляются в full-view пул базового oldrecipe.
* ``[families.<имя>]`` — любые другие участники (T-C v2, T-B v2 по сидам, T-D xgb/cat/lgb): mean z.

Запуск:  python -m src.final.members --config src/final/final_ensemble.toml
Пишет <out_dir>/pools/<family>_{val,test}.npy (float32, порядок v2) и отчёт по val.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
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
BRANCHES = ("finetuned", "train_only")
DEFAULT_PATTERNS = {
    ("finetuned", "val"): "nn_{member}_{tag}_val_oof.npy",
    ("finetuned", "test"): "nn_{member}_{tag}_test.npy",
    ("train_only", "val"): "nn_{member}_trainonly_val.npy",
    ("train_only", "test"): "nn_{member}_trainonly_test.npy",
}


# ----------------------------------------------------------------------------------------- pkg -> v2
def check_permutation(pkg2v2: np.ndarray, n: int) -> None:
    if len(pkg2v2) != n:
        raise ValueError(f"pkg2v2 has {len(pkg2v2)} rows, expected {n}")
    if pkg2v2.min() < 0 or pkg2v2.max() >= n or np.bincount(pkg2v2, minlength=n).max() != 1:
        raise ValueError("pkg2v2 is not a permutation of the v2 rows")


def pkg_to_v2(x_pkg: np.ndarray, pkg2v2: np.ndarray) -> np.ndarray:
    """x_v2[pkg2v2[i]] = x_pkg[i]."""
    x_pkg = np.asarray(x_pkg)
    if len(x_pkg) != len(pkg2v2):
        raise ValueError(f"{len(x_pkg)} package rows, mapping has {len(pkg2v2)}")
    x_v2 = np.empty_like(x_pkg)
    x_v2[pkg2v2] = x_pkg
    return x_v2


def package_layout(pkg2v2: np.ndarray, v2: Layout) -> Layout:
    """Раскладка лент в порядке пакета, выведенная из pkg2v2 (ленты пакета обязаны лежать подряд)."""
    fr = v2.feed_of_row[pkg2v2]
    starts = np.flatnonzero(np.concatenate([[True], fr[1:] != fr[:-1]]))
    if len(starts) != v2.n_feeds:
        raise ValueError(f"package order is not feed-contiguous: {len(starts)} runs for {v2.n_feeds} feeds")
    sizes = np.diff(np.concatenate([starts, [len(fr)]]))
    if not np.array_equal(np.sort(fr[starts]), np.arange(v2.n_feeds)):
        raise ValueError("a feed appears in two runs of the package order")
    return Layout.from_sizes(sizes)


# ----------------------------------------------------------------------------------------- pooling
def pool_z(layout: Layout, arrays) -> np.ndarray:
    """mean_m z(m) — как pool_members старого пакета (np.mean по стеку float32, порядок рецепта)."""
    arrays = list(arrays)
    if not arrays:
        raise ValueError("empty member list")
    return np.mean([feed_zscore(layout, a) for a in arrays], 0)


def light_weight(layout: Layout, w_long: float, w_short: float | None, short_below: int | None):
    """Вес popularity-light: константа или float32 на строку по правилу размера ленты."""
    if short_below is None or w_short is None:
        return w_long
    size_of_row = np.repeat(layout.sizes, layout.sizes)
    return np.where(size_of_row >= short_below, w_long, w_short).astype(np.float32)


def mix_views(layout: Layout, full: np.ndarray, light: np.ndarray, w) -> np.ndarray:
    return (1 - w) * feed_zscore(layout, full) + w * feed_zscore(layout, light)


def mix_branches(layout: Layout, ft: np.ndarray, to: np.ndarray, w_ft: float) -> np.ndarray:
    return w_ft * feed_zscore(layout, ft) + (1 - w_ft) * feed_zscore(layout, to)


@dataclass
class OldRecipe:
    """Параметры пула старого рецепта и путь к файлам участников."""

    dir: Path
    finetune_tag: str
    full_view: list[str]
    popularity_light: list[str]
    w_light: float = 0.2
    w_light_short: float | None = 0.4
    short_below: int | None = 50
    w_finetuned: float = 0.5
    patterns: dict = field(default_factory=lambda: dict(DEFAULT_PATTERNS))
    overrides: dict = field(default_factory=dict)  # member -> (folder, tag) для групп, влитых в full_view

    def file(self, member: str, branch: str, split: str, folder: Path | None = None, tag: str | None = None) -> Path:
        if member in self.overrides:
            folder, tag = self.overrides[member]
        name = self.patterns[(branch, split)].format(member=member, tag=tag or self.finetune_tag, split=split)
        return Path(folder or self.dir) / name


def build_oldrecipe_pkg(rec: OldRecipe, layout: Layout, split: str, loader=np.load) -> dict[str, np.ndarray]:
    """Пул старого рецепта на одном сплите в порядке строк пакета: {'finetuned','train_only','final'}."""
    w = light_weight(layout, rec.w_light, rec.w_light_short, rec.short_below)
    out = {}
    for b in BRANCHES:
        full = pool_z(layout, (loader(rec.file(m, b, split)) for m in rec.full_view))
        if rec.popularity_light:
            light = pool_z(layout, (loader(rec.file(m, b, split)) for m in rec.popularity_light))
            out[b] = mix_views(layout, full, light, w)
        else:
            out[b] = full
    out["final"] = mix_branches(layout, out["finetuned"], out["train_only"], rec.w_finetuned)
    return out


def build_group_pkg(files_by_branch: dict[str, list[Path]], layout: Layout, w_ft: float, loader=np.load) -> np.ndarray:
    """Доп. группа старого рецепта: mean z в каждой ветке, затем w z(ft) + (1-w) z(to); одна ветка — просто её пул."""
    pools = {b: pool_z(layout, (loader(p) for p in fs)) for b, fs in files_by_branch.items() if fs}
    if set(pools) == set(BRANCHES):
        return mix_branches(layout, pools["finetuned"], pools["train_only"], w_ft)
    (only,) = pools.values()
    return only


# ----------------------------------------------------------------------------------------- config
@dataclass
class Plan:
    root: Path
    out_dir: Path
    memmap: Path
    sample_submission: Path
    base_family: str
    oldrecipe: OldRecipe | None
    pkg2v2: dict[str, Path]
    old_groups: dict[str, dict]          # name -> {"files": {split: {branch: [paths]}}, "into_full": bool}
    families: dict[str, dict]            # name -> {"order": "v2"|"package", "val": [..], "test": [..]}
    check_pools: dict[str, Path]         # "finetuned_val" -> stored package-order pool, для сверки
    raw: dict


def load_plan(config_path: str | Path) -> Plan:
    cfg = load_toml(config_path)
    root = Path(cfg.get("root", Path.cwd()))
    R = lambda p: resolve(p, root)  # noqa: E731
    data = cfg.get("data", {})
    memmap = R(data.get("memmap", "data/memmap"))
    rec = None
    pkg2v2 = {}
    old_groups: dict[str, dict] = {}
    check = {}
    oc = cfg.get("oldrecipe")
    if oc:
        pats = dict(DEFAULT_PATTERNS)
        for key, val in oc.get("patterns", {}).items():  # finetuned_val = "...", train_only_test = "..."
            b, s = key.rsplit("_", 1)
            pats[(b, s)] = val
        into = set(oc.get("fold_into_full_view", []))
        rec = OldRecipe(
            dir=R(oc["dir"]), finetune_tag=oc.get("finetune_tag", ""),
            full_view=list(oc["full_view"]), popularity_light=list(oc.get("popularity_light", [])),
            w_light=float(oc.get("popularity_light_weight", 0.2)),
            w_light_short=oc.get("popularity_light_short", 0.4),
            short_below=oc.get("short_feed_below", 50),
            w_finetuned=float(oc.get("finetuned_branch", 0.5)), patterns=pats,
        )
        for s in SPLITS:
            if f"pkg2v2_{s}" in oc:
                pkg2v2[s] = R(oc[f"pkg2v2_{s}"])
        for name, g in oc.get("groups", {}).items():
            if isinstance(g, list):
                g = {"members": g}
            folder = R(g["dir"]) if "dir" in g else rec.dir
            tag = g.get("finetune_tag", rec.finetune_tag)
            branches = g.get("branches", list(BRANCHES))
            files = {s: {b: [rec.file(m, b, s, folder, tag) for m in g["members"]] for b in branches} for s in SPLITS}
            old_groups[name] = {"files": files, "into_full": name in into, "members": g["members"],
                                "folder": folder, "tag": tag}
        for key, p in oc.get("check_pools", {}).items():
            check[key] = R(p)
    fams = {}
    for name, f in cfg.get("families", {}).items():
        order = f.get("order", "v2")
        if order not in ("v2", "package"):
            raise ValueError(f"family {name}: order must be v2 or package")
        fams[name] = {"order": order, "val": [R(p) for p in f["val"]], "test": [R(p) for p in f["test"]]}
        if len(fams[name]["val"]) != len(fams[name]["test"]):
            raise ValueError(f"family {name}: {len(f['val'])} val files but {len(f['test'])} test files")
    return Plan(
        root=root, out_dir=R(cfg.get("out_dir", "data/final")), memmap=memmap,
        sample_submission=R(data.get("sample_submission", "sample_submission.parquet")),
        base_family=cfg.get("blend", {}).get("base", "oldrecipe"),
        oldrecipe=rec, pkg2v2=pkg2v2, old_groups=old_groups, families=fams, check_pools=check, raw=cfg,
    )


# ----------------------------------------------------------------------------------------- build
def build_family_pools(plan: Plan, split: str, allow_missing: bool = False, log=print) -> dict[str, np.ndarray]:
    """Все пулы семейств одного сплита в порядке v2 (float32, ещё не пере-z-нутые)."""
    v2 = load_layout(plan.memmap / split)
    pools: dict[str, np.ndarray] = {}
    mapping = None
    pkg_layout = None

    def need_mapping():
        nonlocal mapping, pkg_layout
        if mapping is None:
            if split not in plan.pkg2v2:
                raise ValueError(f"oldrecipe.pkg2v2_{split} is required for package-order members")
            mapping = np.asarray(np.load(plan.pkg2v2[split]), np.int64)
            check_permutation(mapping, v2.n_rows)
            pkg_layout = package_layout(mapping, v2)
        return mapping, pkg_layout

    def missing(paths):
        return [p for p in paths if not Path(p).exists()]

    if plan.oldrecipe is not None:
        rec = plan.oldrecipe
        into = [g for g in plan.old_groups.values() if g["into_full"]]
        base_files = [rec.file(m, b, split) for m in rec.full_view + rec.popularity_light for b in BRANCHES]
        for g in into:
            base_files += [p for fs in g["files"][split].values() for p in fs]
        miss = missing(base_files)
        if miss:
            msg = f"[members] oldrecipe/{split}: {len(miss)} files missing, e.g. {miss[0]}"
            if not allow_missing:
                raise FileNotFoundError(msg)
            log(msg + " -> skipped")
        else:
            m, L = need_mapping()
            t0 = time.time()
            if into:  # добавить группы в full-view: те же формулы, расширенный список, свой каталог/тег
                extra = {mem: (g["folder"], g["tag"]) for g in into for mem in g["members"]}
                rec2 = OldRecipe(**{**rec.__dict__, "full_view": rec.full_view + list(extra), "overrides": extra})
                res = build_oldrecipe_pkg(rec2, L, split)
            else:
                res = build_oldrecipe_pkg(rec, L, split)
            if plan.check_pools:
                for b in BRANCHES:
                    key = f"{b}_{split}"
                    if key in plan.check_pools and plan.check_pools[key].exists():
                        ref = np.load(plan.check_pools[key])
                        same = int((ref == res[b]).sum())
                        log(f"[members] check {key}: {same}/{len(ref)} bit-identical, "
                            f"max|Δ|={float(np.abs(ref.astype(np.float64) - res[b]).max()):.3g}")
            pools["oldrecipe"] = pkg_to_v2(res["final"], m)
            pools["oldrecipe_ft"] = pkg_to_v2(res["finetuned"], m)
            pools["oldrecipe_to"] = pkg_to_v2(res["train_only"], m)
            log(f"[members] oldrecipe/{split}: {len(rec.full_view)}+{len(rec.popularity_light)} members "
                f"(+{sum(len(g['members']) for g in into)} folded) in {time.time() - t0:.1f}s")
        for name, g in plan.old_groups.items():
            if g["into_full"]:
                continue
            files = g["files"][split]
            miss = missing([p for fs in files.values() for p in fs])
            if miss:
                msg = f"[members] old_{name}/{split}: {len(miss)} files missing, e.g. {miss[0]}"
                if not allow_missing:
                    raise FileNotFoundError(msg)
                log(msg + " -> skipped")
                continue
            m, L = need_mapping()
            pools[f"old_{name}"] = pkg_to_v2(build_group_pkg(files, L, rec.w_finetuned), m)
            log(f"[members] old_{name}/{split}: {len(g['members'])} members")

    for name, f in plan.families.items():
        files = f[split]
        miss = missing(files)
        if miss:
            msg = f"[members] {name}/{split}: {len(miss)} files missing, e.g. {miss[0]}"
            if not allow_missing:
                raise FileNotFoundError(msg)
            log(msg + " -> skipped")
            continue
        if f["order"] == "package":
            m, L = need_mapping()
            pools[name] = pkg_to_v2(pool_z(L, (np.load(p) for p in files)), m)
        else:
            arrays = []
            for p in files:
                a = np.load(p)
                if len(a) != v2.n_rows:
                    raise ValueError(f"{p}: {len(a)} rows, {split} has {v2.n_rows}")
                arrays.append(a)
            pools[name] = pool_z(v2, arrays)
        log(f"[members] {name}/{split}: {len(files)} files")
    for k, v in pools.items():
        if not np.isfinite(v).all():
            raise ValueError(f"family {k}/{split} has NaN/inf")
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
