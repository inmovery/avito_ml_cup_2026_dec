#!/usr/bin/env python3
"""W3U · Инкрементальные проверки: линейная добавка признака к базе (вес подбирается на раннем val,
проверяется на позднем и наоборот), бленды старого якоря с v2, покрытие "будущих" сигналов на test,
регуляризованный стекер. Читает feat_val.npz / feat_test_BC.npz из unlocked_checks.py."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from unlocked_checks import (feed_z, ndcg_per_feed, paired, subset, load_split, log,  # noqa: E402
                             lgb_rank)

import os as _os
from pathlib import Path as _P
_ROOT = _os.environ.get("AVITO_ROOT", str(_P(__file__).resolve().parents[2] / "data"))
_OLD = _os.environ.get("OLD_ROOT", "/workspace")
ROOT = _ROOT
MM = f"{ROOT}/memmap"
OUT = f"{ROOT}/w3u"
GRID = [-2.0, -1.0, -0.5, -0.25, -0.1, -0.05, 0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]


def main():
    V = load_split(MM, "val")
    Te = load_split(MM, "test")
    ip = V["feed_indptr"]
    y = V["target"].astype(np.float64)
    meta = np.load(f"{MM}/val_meta.npz")
    early = meta["early_mask"].astype(bool)
    R = {}

    # ---- bases
    import pyarrow.parquet as pq
    rm = pq.read_table(f"{_OLD}/canonical/val_rowmap.parquet").to_pydict()
    okeys = (np.asarray(rm["feed_id"], np.int64) << 31) | np.asarray(rm["item_id"], np.int64)
    vk = (V["feed_id"][V["row_feed"]].astype(np.int64) << 31) | V["cand_item_id"].astype(np.int64)
    o = np.argsort(okeys)
    p = np.searchsorted(okeys[o], vk)
    assert np.array_equal(okeys[o][p], vk)
    old_dir = f"{_OLD}/r395/stage10/members10"
    osc = np.load(f"{old_dir}/anchor_s8_m2_fdxB_l04_val.npy")[np.asarray(rm["canonical_row_idx"], np.int64)]
    Z = {"old": feed_z(osc[o][p], ip)}
    for m in ("hstu", "sasrec", "tt", "ease", "lgcn"):
        a = np.load(f"{old_dir}/nn_pt_{m}_trainonly_val.npy")[np.asarray(rm["canonical_row_idx"], np.int64)]
        Z[f"old_pt_{m}"] = feed_z(a[o][p], ip)
    P = {"tC": np.load(f"{ROOT}/tC/val_pred_s951.npy"), "tB": np.load(f"{ROOT}/tB/val_pred_s951.npy"),
         "tD": np.load(f"{ROOT}/tD/val_pred_blend_s951.npy"), "xgb": np.load(f"{ROOT}/tD/val_pred_xgb_s951.npy")}
    for k, v in P.items():
        Z[k] = feed_z(v, ip)
    Z["W1"] = feed_z(0.4 * Z["tC"] + 0.5 * Z["tD"] + 0.1 * Z["tB"], ip)
    nd = {k: ndcg_per_feed(v, y, ip) for k, v in Z.items()}
    R["bases"] = {k: {"early": float(v[early].mean()), "late": float(v[~early].mean()), "full": float(v.mean())}
                  for k, v in nd.items()}
    log("bases", json.dumps(R["bases"]))

    def tune(base, x, name):
        """score = base + a * x ; a по early -> late и по late -> early."""
        res = {}
        cache = {}
        for a in GRID:
            cache[a] = ndcg_per_feed(base + a * x, y, ip)
        be = max(GRID, key=lambda a: cache[a][early].mean())
        bl = max(GRID, key=lambda a: cache[a][~early].mean())
        b0 = cache[0.0]
        res["a_early"] = be
        res["late_with_a_early"] = paired(cache[be][~early], b0[~early])
        res["a_late"] = bl
        res["early_with_a_late"] = paired(cache[bl][early], b0[early])
        res["full_best"] = {str(a): round(float(cache[a].mean() - b0.mean()), 6) for a in GRID}
        return res

    # ---- old + v2 blends
    blends = {}
    for comp in ("W1", "tC", "tD", "xgb", "tB", "old_pt_hstu", "old_pt_sasrec", "old_pt_tt", "old_pt_ease", "old_pt_lgcn"):
        blends[comp] = tune(Z["old"], Z[comp], comp)
        log("old+", comp, json.dumps({k: v for k, v in blends[comp].items() if k != "full_best"}))
    R["old_plus"] = blends

    # ---- incremental features over old anchor and over W1
    fv = np.load(f"{OUT}/feat_val.npz")
    incr = {}
    for k in fv.files:
        x = np.asarray(fv[k], np.float64)
        if np.all(x == x[0]):
            continue
        if k.startswith(("it_", "te_tr_item_imp", "te_tr_item_clk", "fu_new_cnt", "fu_later_cand_cnt",
                         "te_tr_uc_imp", "te_tr_ui_imp", "te_va_item_imp", "te_va_uc_imp")):
            x = np.log1p(np.maximum(x, 0))
        xz = feed_z(x, ip)
        incr[k] = {"over_old": tune(Z["old"], xz, k), "over_W1": tune(Z["W1"], xz, k)}
        log("incr", k, json.dumps({b: {kk: incr[k][b][kk] for kk in ("a_early", "late_with_a_early", "a_late",
                                                                       "early_with_a_late")} for b in incr[k]})[:600])
    R["incr"] = incr

    # ---- user-future: число лент и эффект
    hl = np.asarray(fv["fd_has_later"]) > 0
    feed_hl = np.zeros(V["n_feeds"], bool)
    feed_hl[V["row_feed"][hl]] = True
    ft = np.load(f"{OUT}/feat_test_BC.npz")
    thl = np.zeros(Te["n_feeds"], bool)
    thl[Te["row_feed"][np.asarray(ft["fd_has_later"]) > 0]] = True
    tnew = np.zeros(Te["n_feeds"], bool)
    tnew[Te["row_feed"][np.asarray(ft["fu_new_any"]) > 0]] = True
    vnew = np.zeros(V["n_feeds"], bool)
    vnew[V["row_feed"][np.asarray(fv["fu_new_any"]) > 0]] = True
    pub = Te["feed_ts"] <= np.quantile(Te["feed_ts"], 0.30)
    R["user_future_counts"] = {
        "val_feeds_has_later": int(feed_hl.sum()), "val_feeds_with_new_cand": int(vnew.sum()),
        "test_feeds_has_later": int(thl.sum()), "test_feeds_with_new_cand": int(tnew.sum()),
        "test_public_feeds_with_new_cand": int((tnew & pub).sum()), "test_private_feeds_with_new_cand": int((tnew & ~pub).sum()),
        "test_feeds": int(Te["n_feeds"]),
        "val_users_multi_feed_share": float(np.mean(np.unique(V["user_id"][V["user_id"] > 0], return_counts=True)[1] > 1)),
        "test_users_multi_feed_share": float(np.mean(np.unique(Te["user_id"][Te["user_id"] > 0], return_counts=True)[1] > 1)),
    }
    # верхняя оценка вклада на test: ленты с new-cand -> NDCG ~1.0 вместо ~0.40
    R["user_future_counts"]["test_ceiling_gain_if_perfect"] = float(tnew.mean() * (1.0 - 0.40))
    log("user future", json.dumps(R["user_future_counts"]))

    # ---- regularized LGB stacker on top of old anchor (early -> late)
    fresh = np.load(f"{ROOT}/tA/fresh_lf_val.npy", mmap_mode="r")
    cols = {"old": Z["old"], "W1": Z["W1"], "tC": Z["tC"], "tD": Z["tD"], "tB": Z["tB"]}
    cols.update({f"f{i + 1}": V["cand_f1_f5"][:, i] for i in range(5)})
    X0 = np.column_stack([np.asarray(v, np.float32) for v in cols.values()])
    extra = {k: np.asarray(fv[k], np.float32) for k in fv.files if k.startswith(("it_", "te_"))}
    X1 = np.column_stack([X0] + [v[:, None] for v in extra.values()] + [np.asarray(fresh, np.float32)])
    rtr, gtr = subset(ip, np.flatnonzero(early))
    rte, gte = subset(ip, np.flatnonzero(~early))
    import lightgbm as lgb
    ST = {}
    for nm, X in (("reg_base", X0), ("reg_all", X1)):
        params = dict(objective="lambdarank", learning_rate=0.03, num_leaves=7, min_data_in_leaf=3000,
                      feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=100.0,
                      lambdarank_truncation_level=60, num_threads=32, verbose=-1, seed=0)
        bst = lgb.train(params, lgb.Dataset(X[rtr], y[rtr].astype(np.int32), group=np.diff(gtr)), 600)
        r = {}
        for it in (50, 100, 200, 400, 600):
            pr = bst.predict(X[rte], num_iteration=it)
            ndl = ndcg_per_feed(pr, y[rte], gte)
            r[str(it)] = paired(ndl, nd["old"][~early])
        ST[nm] = r
        log("regstack", nm, json.dumps({k: (round(v["delta"], 5), round(v["z"], 2)) for k, v in r.items()}))
    R["reg_stack_vs_old"] = ST
    with open(f"{OUT}/incr_report.json", "w") as f:
        json.dump(R, f, indent=1)
    log("DONE")


if __name__ == "__main__":
    main()
