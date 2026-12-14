#!/usr/bin/env python3
"""W3U · (1) fresh_lf поверх старого якоря (линейная добавка, вес по early -> late);
(2) жёсткий оверрайд "будущих" кликов того же пользователя (fu_new_any) поверх якоря на val;
(3) сборка сабмита: якорь s8_m2_fdxB_l04 (test) + оверрайд, строгий join к sample_submission, 0 ничьих."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from unlocked_checks import feed_z, ndcg_per_feed, paired, load_split, log  # noqa: E402

import os as _os
from pathlib import Path as _P
_ROOT = _os.environ.get("AVITO_ROOT", str(_P(__file__).resolve().parents[2] / "data"))
_OLD = _os.environ.get("OLD_ROOT", "/workspace")
ROOT = _ROOT
MM = f"{ROOT}/memmap"
OUT = f"{ROOT}/w3u"
OLD = f"{_OLD}/r395/stage10/members10"
GRID = [-0.5, -0.25, -0.1, -0.05, 0.0, 0.05, 0.1, 0.25, 0.5]


def join_old(split, S):
    import pyarrow.parquet as pq
    rm = pq.read_table(f"{_OLD}/canonical/{split}_rowmap.parquet").to_pydict()
    okeys = (np.asarray(rm["feed_id"], np.int64) << 31) | np.asarray(rm["item_id"], np.int64)
    sk = (S["feed_id"][S["row_feed"]].astype(np.int64) << 31) | S["cand_item_id"].astype(np.int64)
    o = np.argsort(okeys)
    p = np.searchsorted(okeys[o], sk)
    assert np.array_equal(okeys[o][p], sk)
    a = np.load(f"{OLD}/anchor_s8_m2_fdxB_l04_{split}.npy")[np.asarray(rm["canonical_row_idx"], np.int64)]
    return a[o][p]


def main():
    V = load_split(MM, "val")
    Te = load_split(MM, "test")
    ip = V["feed_indptr"]
    y = V["target"].astype(np.float64)
    early = np.load(f"{MM}/val_meta.npz")["early_mask"].astype(bool)
    R = {}
    zo = feed_z(join_old("val", V), ip)
    nd0 = ndcg_per_feed(zo, y, ip)

    # (1) fresh_lf over old anchor
    fr = np.load(f"{ROOT}/tA/fresh_lf_val.npy", mmap_mode="r")
    names = [f"fresh_{i}" for i in range(fr.shape[1])]
    try:
        man = json.load(open(f"{ROOT}/tA/manifest.json"))
        for key in ("feature_names", "features", "columns", "names"):
            if isinstance(man, dict) and isinstance(man.get(key), list) and len(man[key]) == fr.shape[1]:
                names = [str(n) if not isinstance(n, dict) else str(n.get("name")) for n in man[key]]
                break
    except Exception:  # noqa
        pass
    res = {}
    for j in range(fr.shape[1]):
        x = feed_z(np.asarray(fr[:, j], np.float64), ip)
        cache = {a: ndcg_per_feed(zo + a * x, y, ip) for a in GRID}
        be = max(GRID, key=lambda a: cache[a][early].mean())
        bl = max(GRID, key=lambda a: cache[a][~early].mean())
        res[names[j] if j < len(names) else f"fresh_{j}"] = {
            "a_early": be, "late": paired(cache[be][~early], nd0[~early]),
            "a_late": bl, "early": paired(cache[bl][early], nd0[early])}
    R["fresh_over_old"] = res
    good = {k: v for k, v in res.items() if v["late"]["z"] > 2 and v["early"]["z"] > 2}
    log("fresh over old: both-halves z>2:", json.dumps({k: (v["late"]["delta"], v["early"]["delta"]) for k, v in good.items()}))

    # (2) hard override on val
    fv = np.load(f"{OUT}/feat_val.npz")
    flag = np.asarray(fv["fu_new_any"]) > 0
    prox = np.asarray(fv["fu_new_prox"])
    for boost in (0.5, 2.0, 100.0):
        s = zo + boost * flag + 0.01 * prox
        nd = ndcg_per_feed(s, y, ip)
        R[f"override_val_boost{boost}"] = {"early": paired(nd[early], nd0[early]), "late": paired(nd[~early], nd0[~early]),
                                           "full": paired(nd, nd0)}
    log("override val", json.dumps({k: v["full"]["delta"] for k, v in R.items() if k.startswith("override")}))

    # (3) submission: old anchor test + override
    tip = Te["feed_indptr"]
    zt = feed_z(join_old("test", Te), tip)
    ft = np.load(f"{OUT}/feat_test_BC.npz")
    tflag = np.asarray(ft["fu_new_any"]) > 0
    tprox = np.asarray(ft["fu_new_prox"])
    st = zt + 100.0 * tflag + 0.01 * tprox
    # гарантия 0 ничьих float32: микросдвиг по рангу внутри ленты
    st32 = st.astype(np.float32)
    ties = 0
    for f in range(Te["n_feeds"]):
        a, b = tip[f], tip[f + 1]
        seg = np.sort(st32[a:b])
        ties += int(np.sum(seg[1:] == seg[:-1]))
    if ties:
        order_eps = np.zeros(len(st))
        for f in range(Te["n_feeds"]):
            a, b = tip[f], tip[f + 1]
            r = np.argsort(np.argsort(st[a:b]))
            order_eps[a:b] = r * 1e-4
        st32 = (st + order_eps).astype(np.float32)
    import pyarrow as pa
    import pyarrow.parquet as pq
    sub = pq.read_table(f"{ROOT}/raw/competition/sample_submission.parquet", columns=["feed_id", "item_id"]).to_pydict()
    sk = (np.asarray(sub["feed_id"], np.int64) << 31) | np.asarray(sub["item_id"], np.int64)
    tk = (Te["feed_id"][Te["row_feed"]].astype(np.int64) << 31) | Te["cand_item_id"].astype(np.int64)
    o = np.argsort(tk)
    p = np.searchsorted(tk[o], sk)
    assert np.array_equal(tk[o][p], sk)
    score = st32[o][p]
    assert np.all(np.isfinite(score)) and len(score) == 2904806
    out = f"{OUT}/sub_old_anchor_userfuture.parquet"
    pq.write_table(pa.table({"feed_id": pa.array(sub["feed_id"], pa.int32()), "item_id": pa.array(sub["item_id"], pa.int32()),
                             "score": pa.array(score, pa.float32())}), out,
                   compression="zstd", use_dictionary=["feed_id"])
    pub = Te["feed_ts"] <= np.quantile(Te["feed_ts"], 0.30)
    fl_feed = np.zeros(Te["n_feeds"], bool)
    fl_feed[Te["row_feed"][tflag]] = True
    R["submission"] = {"path": out, "rows": int(len(score)), "ties_before_fix": ties,
                       "override_feeds": int(fl_feed.sum()), "override_feeds_public": int((fl_feed & pub).sum()),
                       "override_rows": int(tflag.sum()),
                       "corr_with_anchor": float(np.corrcoef(zt, st)[0, 1])}
    log("submission", json.dumps(R["submission"]))
    json.dump(R, open(f"{OUT}/override_report.json", "w"), indent=1)
    log("DONE")


if __name__ == "__main__":
    main()
