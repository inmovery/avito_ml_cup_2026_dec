"""sigsearch.consistency · проверка состоятельности каждого набора признаков (без обучения ранкера).

Для каждой группы из CACHE/columns.json:
  1. покрытие: доля непропущенных значений по частям train / hold / val / test;
  2. сдвиг val -> test: KS-статистика по каждой колонке (медиана и максимум по группе)
     и AUC классификатора «val или test» только на колонках группы (LightGBM, 3 фолда по лентам);
     AUC близко к 0.5 — группа одинаково устроена на val и test, > 0.6 — ведёт себя иначе на test;
  3. сдвиг train -> val: тот же AUC (train строится по-другому — показ в продакшен-порядке);
  4. одиночная сила: NDCG на val сортировкой по лучшей колонке группы (официальные ничьи);
  5. устаревание: если есть val_stale, средний |Δ| между свежим и устаревшим видом.

Запуск:  python -m src.sigsearch.consistency  -> OUT/consistency.json и .md
"""
from __future__ import annotations

import json

import numpy as np

from .common import CACHE, OUT, log, ndcg_feeds, save_json


def ks(a: np.ndarray, b: np.ndarray) -> float:
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 100 or len(b) < 100:
        return float("nan")
    a = np.sort(a[np.random.default_rng(0).choice(len(a), min(len(a), 200_000), replace=False)])
    b = np.sort(b[np.random.default_rng(1).choice(len(b), min(len(b), 200_000), replace=False)])
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, "right") / len(a) - np.searchsorted(b, grid, "right") / len(b))))


def adv_auc(xa: np.ndarray, xb: np.ndarray, fa: np.ndarray, fb: np.ndarray, n: int = 300_000) -> float:
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    ia = rng.choice(len(xa), min(n, len(xa)), replace=False)
    ib = rng.choice(len(xb), min(n, len(xb)), replace=False)
    X = np.vstack([xa[ia], xb[ib]]).astype(np.float32)
    y = np.r_[np.zeros(len(ia)), np.ones(len(ib))]
    grp = np.r_[fa[ia], fb[ib] + 10 ** 9] % 3  # фолды по лентам
    pred = np.zeros(len(y))
    for k in range(3):
        tr, te = grp != k, grp == k
        m = lgb.train(dict(objective="binary", learning_rate=0.1, num_leaves=31, min_data_in_leaf=200,
                           feature_fraction=0.9, verbose=-1, num_threads=16), lgb.Dataset(X[tr], y[tr]), 120)
        pred[te] = m.predict(X[te])
    return float(roc_auc_score(y, pred))


def main() -> None:
    cols = __import__("src.sigsearch.common", fromlist=["load_columns"]).load_columns()
    parts = [p for p in ("train", "hold", "val", "test") if (CACHE / f"{p}__indptr.npy").exists()]
    ip = {p: np.load(CACHE / f"{p}__indptr.npy") for p in parts}
    rf = {p: np.repeat(np.arange(len(ip[p]) - 1), np.diff(ip[p])) for p in parts}
    yv = np.load(CACHE / "val__y.npy")
    R = {}
    for g, names in cols.items():
        if not all((CACHE / f"{p}__{g}.npy").exists() for p in parts):
            continue
        X = {p: np.load(CACHE / f"{p}__{g}.npy") for p in parts}
        r = {"n_cols": len(names), "coverage": {p: float(np.mean(~np.isnan(X[p]))) for p in parts}}
        k = [ks(X["val"][:, j], X["test"][:, j]) for j in range(len(names))]
        r["ks_val_test_median"] = float(np.nanmedian(k)) if np.any(np.isfinite(k)) else None
        r["ks_val_test_max"] = float(np.nanmax(k)) if np.any(np.isfinite(k)) else None
        r["ks_worst_col"] = names[int(np.nanargmax(k))] if np.any(np.isfinite(k)) else None
        try:
            r["auc_val_vs_test"] = adv_auc(X["val"], X["test"], rf["val"], rf["test"])
            r["auc_train_vs_val"] = adv_auc(X["train"], X["val"], rf["train"], rf["val"])
        except Exception as ex:  # noqa
            r["auc_error"] = repr(ex)
        best = -1.0
        for j in range(len(names)):
            x = np.nan_to_num(X["val"][:, j].astype(np.float64), nan=-1e9)
            for s in (1.0, -1.0):
                v = float(ndcg_feeds(s * x, yv, ip["val"]).mean())
                if v > best:
                    best, r["solo_best_col"], r["solo_dir"] = v, names[j], "desc" if s > 0 else "asc"
        r["solo_best_ndcg"] = best
        fs = CACHE / f"val_stale__{g}.npy"
        if fs.exists():
            st = np.load(fs)
            r["stale_mean_abs_diff"] = float(np.nanmean(np.abs(st - X["val"])))
            r["stale_changed_share"] = float(np.mean(~np.isclose(st, X["val"], equal_nan=True)))
        R[g] = r
        log(g, json.dumps({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in r.items() if kk != "coverage"})[:300])
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(R, OUT / "consistency.json")
    md = ["| Группа | Колонок | Покрытие train / val / test | AUC val↔test | AUC train↔val | KS max (колонка) | Лучшая одиночная колонка (NDCG) | Меняется при устаревании |",
          "|---|---:|---|---:|---:|---|---|---:|"]
    for g, r in R.items():
        c = r["coverage"]
        md.append(f"| {g} | {r['n_cols']} | {c.get('train', 0):.2f} / {c.get('val', 0):.2f} / {c.get('test', 0):.2f} | "
                  f"{r.get('auc_val_vs_test', float('nan')):.3f} | {r.get('auc_train_vs_val', float('nan')):.3f} | "
                  f"{(r.get('ks_val_test_max') or 0):.3f} ({r.get('ks_worst_col')}) | {r.get('solo_best_col')} {r.get('solo_dir')} "
                  f"({r['solo_best_ndcg']:.4f}) | {r.get('stale_changed_share', 0):.2f} |")
    (OUT / "consistency.md").write_text("\n".join(md), encoding="utf-8")
    log("CONSISTENCY DONE")


if __name__ == "__main__":
    main()
