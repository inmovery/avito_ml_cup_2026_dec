"""sigsearch.build_rel · волна 2: относительные (внутри ленты) версии признаков.

Гипотеза: re_comp (относительная близость кандидата к истории против соседей по ленте) дал втрое больше прогноза,
а метрика считается внутри ленты. Деревья плохо строят «ранг внутри группы» из сырых значений, поэтому даём его явно.

rel_B: для каждой из 29 колонок группы B (косинусы кандидата к истории) — перцентильный ранг внутри ленты (0..1)
и отставание от максимума ленты (x - max). NaN остаётся NaN. 58 колонок.
rel_A: то же для 10 колонок группы A с наибольшим вкладом в базе (f1..f5 и их произведения).

Запуск: python -m src.sigsearch.build_rel   (читает кэш CACHE, пишет группы rel_B и rel_A)
"""
from __future__ import annotations

import json

import numpy as np
from numba import njit, prange

from .build import put
from .common import CACHE, load_columns, log


@njit(parallel=True, cache=False)
def _rel(x, ip, rk, gap):
    n = len(ip) - 1
    for f in prange(n):
        s, e = ip[f], ip[f + 1]
        mx = -np.inf
        cnt = 0
        for i in range(s, e):
            if not np.isnan(x[i]):
                cnt += 1
                if x[i] > mx:
                    mx = x[i]
        for i in range(s, e):
            v = x[i]
            if np.isnan(v):
                rk[i] = np.nan
                gap[i] = np.nan
                continue
            less = 0
            eq = 0
            for j in range(s, e):
                w = x[j]
                if not np.isnan(w):
                    if w < v:
                        less += 1
                    elif w == v:
                        eq += 1
            rk[i] = (less + 0.5 * (eq - 1)) / max(cnt - 1, 1)
            gap[i] = v - mx


def build(group: str, out_group: str, cols_sel=None) -> None:
    cols = load_columns()[group]
    idx = list(range(len(cols))) if cols_sel is None else [cols.index(c) for c in cols_sel]
    for p in ("train", "hold", "val", "test"):
        if (CACHE / f"{p}__{out_group}.npy").exists():
            continue
        ip = np.load(CACHE / f"{p}__indptr.npy").astype(np.int64)
        X = np.load(CACHE / f"{p}__{group}.npy", mmap_mode="r")
        out = np.empty((X.shape[0], 2 * len(idx)), np.float32)
        names = []
        for k, j in enumerate(idx):
            x = np.ascontiguousarray(X[:, j], np.float64)
            rk = np.empty(len(x), np.float64)
            gp = np.empty(len(x), np.float64)
            _rel(x, ip, rk, gp)
            out[:, 2 * k] = rk
            out[:, 2 * k + 1] = gp
            names += [f"rk:{cols[j]}", f"gap:{cols[j]}"]
        put(p, out_group, out, names)
        log(f"{out_group} {p}: {out.shape}")


def main() -> None:
    build("v2_B", "rel_B")
    # для A берём 10 колонок с наибольшим вкладом в базе по последнему отчёту скрининга
    top = []
    try:
        from .common import OUT
        rep = json.load(open(sorted(OUT.glob("sigsearch_*.json"))[0]))
        cols_a = load_columns()["v2_A"]
        top = [k.split(".", 1)[1] if "." in k else k for k, _ in rep["base"]["top_gain"]]
        top = [c for c in top if c in cols_a][:10]
    except Exception as ex:  # noqa
        log("rel_A: top_gain not found", repr(ex))
    if not top:
        top = load_columns()["v2_A"][:10]
    log("rel_A columns", top)
    build("v2_A", "rel_A", top)
    log("REL DONE")


if __name__ == "__main__":
    main()
