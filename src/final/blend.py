"""Подбор весов семейств с честной валидацией.

score(w) = w_base · z(pool_base) + Σ_f w_f · z(pool_f),  w_f из сетки (по умолчанию 0, .05, .1, .2, .3, .5),
w_base = 1 - Σ w_f ≥ 1 - max_other (симплекс). Для каждой точки сетки считается NDCG каждой val-ленты
ОДИН раз; дальше любой протокол — это выбор argmax на одних лентах и чтение на других:

* halves:  выбор на ранних лентах (early_mask) → чтение на поздних, и наоборот;
* cv5:     5 фолдов по пользователю (user 0 → каждая лента своя группа), выбор на 4, чтение на 5-м,
           OOF-вектор NDCG по всем лентам;
* final:   argmax на всём val (это и есть веса для test; его in-sample Δ оптимистичен, не для решения).

Всё сравнивается с базой (base, по умолчанию старый пул ``oldrecipe``): парный Δ по лентам, SE,
z' = Δ / sqrt(SE² + 0.00096²). Правило принятия: held-out Δ > 0 в обоих направлениях halves И
OOF Δ(cv5) > 0 (и z'(cv5) ≥ [blend].min_zprime, по умолчанию 0); иначе финальный пул = база.

Запуск:  python -m src.final.blend --config src/final/final_ensemble.toml
Пишет <out_dir>/blend/: blend_{val,test}.npy (принятый пул), blend_val_halves.npy, blend_val_cv.npy
(честные val-скоры для сравнения с ветками), weights.json, report.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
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
    user_folds,
)

DEFAULT_GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)


def simplex_grid(n_other: int, grid=DEFAULT_GRID, max_other: float = 0.7) -> np.ndarray:
    """Все наборы весов [w_base, w_1..w_n] с w_i из grid и Σ w_i ≤ max_other; w_base = 1 - Σ.
    Порядок: сначала меньший суммарный вес «прочих» (при равном NDCG argmax берёт более простую точку)."""
    combos = [c for c in itertools.product(grid, repeat=n_other) if sum(c) <= max_other + 1e-9]
    combos.sort(key=lambda c: (round(sum(c), 9), sum(x > 0 for x in c)))
    W = np.array([[1.0 - sum(c), *c] for c in combos], np.float64)
    return W


def blend_scores(Z: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Z: [K, n_rows] float32 (z-оценки семейств), w: [K] → float32 скор."""
    out = np.zeros(Z.shape[1], np.float32)
    for k in range(len(w)):
        if w[k] != 0:
            out += np.float32(w[k]) * Z[k]
    return out


def per_feed_matrix(layout: Layout, Z: np.ndarray, y: np.ndarray, W: np.ndarray, log=print) -> np.ndarray:
    """NDCG каждой ленты для каждой точки сетки: [n_combos, n_feeds] float32."""
    N = np.empty((len(W), layout.n_feeds), np.float32)
    t0 = time.time()
    for i, w in enumerate(W):
        N[i] = ndcg_per_feed(layout, blend_scores(Z, w), y)
        if i == 0 or (i + 1) % 200 == 0:
            log(f"[blend] grid {i + 1}/{len(W)} ({time.time() - t0:.0f}s)")
    return N


def choose(N: np.ndarray, feed_mask: np.ndarray) -> int:
    """argmax среднего NDCG на выбранных лентах (при равенстве — первая, т.е. более простая точка)."""
    return int(np.argmax(N[:, feed_mask].astype(np.float64).mean(1)))


def honest_protocols(N: np.ndarray, base_idx: int, early: np.ndarray, folds: np.ndarray) -> dict:
    """halves (обе стороны), cv по фолдам, full-val argmax; всё против строки base_idx."""
    base = N[base_idx]
    res: dict = {}
    c_e = choose(N, early)
    c_l = choose(N, ~early)
    res["halves"] = {
        "early_to_late": {"combo": c_e, **paired(N[c_e], base, ~early)},
        "late_to_early": {"combo": c_l, **paired(N[c_l], base, early)},
    }
    hs = np.where(early, N[c_l], N[c_e])  # честный per-feed NDCG половин
    res["halves"]["both"] = paired(hs, base)
    oof = np.empty(N.shape[1], np.float32)
    combos = []
    for k in np.unique(folds):
        te = folds == k
        c = choose(N, ~te)
        combos.append(c)
        oof[te] = N[c, te]
    res["cv"] = {"combos": combos, **paired(oof, base),
                 "early": paired(oof, base, early), "late": paired(oof, base, ~early)}
    c_all = choose(N, np.ones(N.shape[1], bool))
    res["full_in_sample"] = {"combo": c_all, **paired(N[c_all], base)}
    return res


def adopt(res: dict, min_zprime: float = 0.0) -> bool:
    """Δ > 0 в обоих направлениях halves, OOF Δ(cv) > 0 и z'(cv) ≥ min_zprime (по умолчанию 0)."""
    h = res["halves"]
    return (h["early_to_late"]["delta"] > 0 and h["late_to_early"]["delta"] > 0 and res["cv"]["delta"] > 0
            and res["cv"]["z_prime"] >= min_zprime)


def load_pools(pool_dir: Path, families: list[str], split: str, layout: Layout) -> np.ndarray:
    Z = np.empty((len(families), layout.n_rows), np.float32)
    for k, f in enumerate(families):
        x = np.load(pool_dir / f"{f}_{split}.npy")
        if len(x) != layout.n_rows:
            raise ValueError(f"{f}_{split}: {len(x)} rows, layout has {layout.n_rows}")
        Z[k] = feed_zscore(layout, x)
    return Z


def discover_families(pool_dir: Path, base: str) -> list[str]:
    names = sorted({p.name[:-len("_val.npy")] for p in pool_dir.glob("*_val.npy")
                    if (pool_dir / p.name.replace("_val.npy", "_test.npy")).exists()})
    names = [n for n in names if n not in (f"{base}_ft", f"{base}_to") and n != base]
    return [base] + names


def run(cfg: dict, root: Path, log=print) -> dict:
    R = lambda p: resolve(p, root)  # noqa: E731
    out_dir = R(cfg.get("out_dir", "data/final"))
    memmap = R(cfg.get("data", {}).get("memmap", "data/memmap"))
    bc = cfg.get("blend", {})
    base = bc.get("base", "oldrecipe")
    pool_dir = out_dir / "pools"
    families = bc.get("families") or discover_families(pool_dir, base)
    if families[0] != base:
        families = [base] + [f for f in families if f != base]
    grid = tuple(bc.get("grid", DEFAULT_GRID))
    max_other = float(bc.get("max_other", 0.7))
    n_folds = int(bc.get("n_folds", 5))
    seed = int(bc.get("seed", 0))

    lv = load_layout(memmap / "val")
    lt = load_layout(memmap / "test")
    y = np.asarray(np.load(memmap / "val" / "cand_target_locked_full.npy")).astype(np.int8)
    early = np.asarray(np.load(memmap / "val_meta.npz")["early_mask"], bool)
    folds = user_folds(np.load(memmap / "val" / "user_id.npy"), n_folds, seed)

    Zv = load_pools(pool_dir, families, "val", lv)
    W = simplex_grid(len(families) - 1, grid, max_other)
    log(f"[blend] families={families} grid={grid} max_other={max_other} -> {len(W)} points")
    N = per_feed_matrix(lv, Zv, y, W, log)
    base_idx = 0  # первая точка сетки = (1, 0, ..., 0) = база
    assert W[0, 0] == 1.0
    res = honest_protocols(N, base_idx, early, folds)
    wd = lambda i: {f: round(float(W[i, k]), 4) for k, f in enumerate(families)}  # noqa: E731

    log(f"[blend] base {base}: val NDCG all={N[0].mean():.5f} early={N[0][early].mean():.5f} "
        f"late={N[0][~early].mean():.5f}")
    for side in ("early_to_late", "late_to_early"):
        r = res["halves"][side]
        log(f"[blend] halves {side:<14} w={wd(r['combo'])}\n         {fmt_paired(r)}")
    log(f"[blend] halves both-sides       {fmt_paired(res['halves']['both'])}")
    log(f"[blend] cv{n_folds} OOF                 {fmt_paired(res['cv'])}")
    for k, c in enumerate(res["cv"]["combos"]):
        log(f"         fold {k}: w={wd(c)}")
    r = res["full_in_sample"]
    log(f"[blend] full-val argmax (in-sample, optimistic) w={wd(r['combo'])}\n         {fmt_paired(r)}")
    ok = adopt(res, float(bc.get("min_zprime", 0.0)))
    force = bc.get("force_weights")
    if force:
        w_final = np.array([float(force.get(f, 0.0)) for f in families])
        decision = "forced"
    elif ok:
        w_final = W[res["full_in_sample"]["combo"]]
        decision = "adopted"
    else:
        w_final = W[0]
        decision = "rejected -> base"
    log(f"[blend] decision: {decision}; final weights {dict(zip(families, map(float, w_final)))}")

    # честные val-скоры (для сравнения веток): halves и cv
    c_e, c_l = res["halves"]["early_to_late"]["combo"], res["halves"]["late_to_early"]["combo"]
    row_early = np.repeat(early, lv.sizes)
    s_e, s_l = blend_scores(Zv, W[c_e]), blend_scores(Zv, W[c_l])
    val_halves = np.where(row_early, s_l, s_e)
    row_fold = np.repeat(folds, lv.sizes)
    val_cv = np.zeros(lv.n_rows, np.float32)
    for k, c in zip(np.unique(folds), res["cv"]["combos"]):
        sel = row_fold == k
        val_cv[sel] = blend_scores(Zv, W[c])[sel]
    if decision != "adopted" and not force:  # база принята: честные скоры = база
        val_halves = val_cv = Zv[0].copy()
    val_final = blend_scores(Zv, w_final)
    del Zv
    Zt = load_pools(pool_dir, families, "test", lt)
    test_final = blend_scores(Zt, w_final)

    bd = out_dir / "blend"
    save_npy(bd / "blend_val.npy", val_final)
    save_npy(bd / "blend_test.npy", test_final)
    save_npy(bd / "blend_val_halves.npy", val_halves.astype(np.float32))
    save_npy(bd / "blend_val_cv.npy", val_cv)
    save_npy(bd / "folds_val.npy", folds)
    report = {
        "families": families, "grid": list(grid), "max_other": max_other, "n_points": len(W),
        "decision": decision, "weights": dict(zip(families, map(float, w_final))),
        "protocols": _jsonable(res, W, families),
    }
    with open(bd / "weights.json", "w", encoding="utf-8") as fh:
        json.dump(report["weights"], fh, indent=2)
    with open(bd / "report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    log(f"[blend] wrote {bd}")
    return report


def _jsonable(res: dict, W: np.ndarray, families: list[str]) -> dict:
    def conv(o):
        if isinstance(o, dict):
            d = {k: conv(v) for k, v in o.items()}
            if "combo" in o:
                d["weights"] = {f: float(W[o["combo"], k]) for k, f in enumerate(families)}
            if "combos" in o:
                d["weights"] = [{f: float(W[c, k]) for k, f in enumerate(families)} for c in o["combos"]]
            return d
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return o

    return conv(res)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_toml(args.config)
    root = Path(cfg.get("root", Path.cwd()))
    run(cfg, root)


if __name__ == "__main__":
    main()
