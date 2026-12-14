#!/usr/bin/env python3
"""L1 · Утечка времени в user_emb.

Вопрос: эмбеддинг пользователя ленты f посчитан ДО показа (только история) или ПОСЛЕ (знает клики самой f)?
  1) Структура: как меняется user_emb между соседними лентами одного пользователя (по разрыву во времени).
  2) Тест на train (метки есть): на кандидатах ленты f сравниваем NDCG ранжирования cos(u_X, cand) для
     X = p (предыдущая лента), f (сама лента), g (следующая). Без утечки: N_p ≈ N_f < N_g.
     С утечкой: N_f заметно > N_p и N_f ≈ N_g.
  3) Использование на val: cos(u_f, cand), cos(u_p, cand), их разность и cos(u_f - u_p, cand) как добавка
     к опорному ансамблю (вес по early -> проверка на late и наоборот).
  4) Совпадают ли таблицы item_emb разных сплитов для одного item_id.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from unlocked_checks import feed_z, ndcg_per_feed, paired, load_split, log  # noqa: E402
from override_and_submit import join_old  # noqa: E402

import os as _os
from pathlib import Path as _P
_ROOT = _os.environ.get("AVITO_ROOT", str(_P(__file__).resolve().parents[2] / "data"))
_OLD = _os.environ.get("OLD_ROOT", "/workspace")
ROOT = _ROOT
MM = f"{ROOT}/memmap"
OUT = f"{ROOT}/w3u"
GRID = [-1.0, -0.5, -0.25, -0.1, -0.05, 0.0, 0.05, 0.1, 0.25, 0.5, 1.0]
SPLITS = ("train", "val", "test")


def load_users():
    U = {}
    for i, s in enumerate(SPLITS):
        d = f"{MM}/{s}"
        U[s] = {"uid": np.load(f"{d}/user_id.npy"), "ts": np.load(f"{d}/feed_ts.npy"),
                "emb": np.load(f"{d}/user_emb_fp16.npy", mmap_mode="r")}
    uid = np.concatenate([U[s]["uid"] for s in SPLITS])
    ts = np.concatenate([U[s]["ts"] for s in SPLITS])
    sp = np.concatenate([np.full(len(U[s]["uid"]), i, np.int8) for i, s in enumerate(SPLITS)])
    loc = np.concatenate([np.arange(len(U[s]["uid"])) for s in SPLITS])
    emb = np.concatenate([np.asarray(U[s]["emb"], np.float16) for s in SPLITS])
    return uid, ts, sp, loc, emb


def prev_next(uid, ts):
    """Для каждой ленты: индекс последней ленты того же user_id с ts строго меньше и первой со строго большим (-1 если нет)."""
    n = len(uid)
    o = np.lexsort((ts, uid))
    us, tss = uid[o], ts[o]
    newrun = np.ones(n, bool)
    newrun[1:] = (us[1:] != us[:-1]) | (tss[1:] != tss[:-1])
    run_id = np.cumsum(newrun) - 1
    run_start = np.flatnonzero(newrun)
    run_end = np.append(run_start[1:], n)  # exclusive
    rs = run_start[run_id]
    re_ = run_end[run_id]
    prev_sorted = rs - 1
    next_sorted = re_
    okp = (prev_sorted >= 0)
    okp[okp] &= us[prev_sorted[okp]] == us[okp]
    okn = next_sorted < n
    okn[okn] &= us[np.minimum(next_sorted[okn], n - 1)] == us[okn]
    valid = us > 0
    prev = np.full(n, -1, np.int64)
    nxt = np.full(n, -1, np.int64)
    prev[o[okp & valid]] = o[prev_sorted[okp & valid]]
    nxt[o[okn & valid]] = o[next_sorted[okn & valid]]
    return prev, nxt


def cosrows(E, a, b):
    A = E[a].astype(np.float32)
    B = E[b].astype(np.float32)
    return (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-9)


def main():
    t0 = time.time()
    R = {}
    uid, ts, sp, loc, E = load_users()
    prev, nxt = prev_next(uid, ts)
    off = {s: int(np.flatnonzero(sp == i)[0]) for i, s in enumerate(SPLITS)}
    log("users loaded", len(uid), "with prev", int((prev >= 0).sum()))

    # ---------- 1) структура user_emb между соседними лентами
    i = np.flatnonzero(prev >= 0)
    c = cosrows(E, i, prev[i])
    gap = (ts[i] - ts[prev[i]]) / 3600.0
    buckets = [(0, 1 / 6), (1 / 6, 1), (1, 6), (6, 24), (24, 72), (72, 1e9)]
    st = {}
    for lo, hi in buckets:
        m = (gap > lo) & (gap <= hi)
        if m.any():
            st[f"{lo:.2f}-{hi:.0f}h"] = {"n": int(m.sum()), "cos_mean": float(c[m].mean()),
                                         "cos_p10": float(np.quantile(c[m], 0.1)),
                                         "identical_share": float((c[m] > 0.99999).mean())}
    R["user_emb_consecutive"] = st
    R["share_with_prev_by_split"] = {s: float((prev[sp == k] >= 0).mean()) for k, s in enumerate(SPLITS)}
    log("struct", json.dumps(st))

    # ---------- 2) train: N_p, N_f, N_g на кандидатах ленты f
    d = f"{MM}/train"
    ip = np.load(f"{d}/feed_indptr.npy")
    tgt = np.load(f"{d}/cand_target.npy", mmap_mode="r")
    ce = np.load(f"{d}/cand_emb_idx.npy", mmap_mode="r")
    ntr = len(ip) - 1
    gidx = np.arange(ntr) + off["train"]
    has = (prev[gidx] >= 0) & (nxt[gidx] >= 0)
    rng = np.random.default_rng(0)
    cand_f = np.flatnonzero(has)
    rng.shuffle(cand_f)
    cand_f = np.sort(cand_f[:200_000])
    rows_s = ip[cand_f]
    rows_e = ip[cand_f + 1]
    lens = rows_e - rows_s
    rows = np.concatenate([np.arange(a, b) for a, b in zip(rows_s, rows_e)])
    y = np.asarray(tgt[rows], np.float64)
    sub_ip = np.concatenate([[0], np.cumsum(lens)])
    npos = np.add.reduceat(y, sub_ip[:-1])
    keep = npos > 0
    log("train sample feeds", len(cand_f), "with pos", int(keep.sum()))
    eidx = np.asarray(ce[rows])
    log("loading train item_emb into RAM ...")
    IE = np.load(f"{d}/item_emb_fp16.npy")  # ~21 GB sequential read
    IV = np.load(f"{d}/item_emb_valid.npy")
    log("item_emb loaded", IE.shape)
    ok = (eidx >= 0) & IV[np.maximum(eidx, 0)]
    C = np.zeros((len(rows), 128), np.float32)
    C[ok] = IE[eidx[ok]].astype(np.float32)
    del IE
    feed_of_row = np.repeat(np.arange(len(cand_f)), lens)
    res2 = {}
    scores = {}
    for name, src in (("p", prev[gidx[cand_f]]), ("f", gidx[cand_f]), ("g", nxt[gidx[cand_f]])):
        U = E[src].astype(np.float32)
        U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-9
        s = np.empty(len(rows), np.float32)
        step = 2_000_000
        for a0 in range(0, len(rows), step):
            b0 = min(len(rows), a0 + step)
            s[a0:b0] = np.einsum("ij,ij->i", C[a0:b0], U[feed_of_row[a0:b0]])
        scores[name] = s
    nd = {k: ndcg_per_feed(v, y, sub_ip) for k, v in scores.items()}
    gp = (ts[gidx[cand_f]] - ts[prev[gidx[cand_f]]]) / 3600.0
    gn = (ts[nxt[gidx[cand_f]]] - ts[gidx[cand_f]]) / 3600.0
    for tag, m in (("all", keep), ("gap_p<1h&gap_g<1h", keep & (gp < 1) & (gn < 1)),
                   ("gap_p>24h", keep & (gp > 24)), ("gap_g>24h", keep & (gn > 24))):
        res2[tag] = {"n": int(m.sum()), "N_p": float(nd["p"][m].mean()), "N_f": float(nd["f"][m].mean()),
                     "N_g": float(nd["g"][m].mean()),
                     "f_minus_p": paired(nd["f"][m], nd["p"][m]), "g_minus_f": paired(nd["g"][m], nd["f"][m])}
    # random baseline
    rnd = ndcg_per_feed(rng.random(len(y)), y, sub_ip)
    res2["random_all"] = float(rnd[keep].mean())
    R["train_pfg"] = res2
    log("train p/f/g", json.dumps(res2))

    # ---------- 3) val: признаки на основе user_emb поверх опорного ансамбля
    V = load_split(MM, "val")
    vip = V["feed_indptr"]
    yv = V["target"].astype(np.float64)
    early = np.load(f"{MM}/val_meta.npz")["early_mask"].astype(bool)
    zo = feed_z(join_old("val", V), vip)
    nd0 = ndcg_per_feed(zo, yv, vip)
    vg = np.arange(V["n_feeds"]) + off["val"]
    vp = prev[vg]
    vemb = V["emb"]
    ce = V["cand_emb_idx"]
    okv = (ce >= 0) & V["emb_valid"][np.maximum(ce, 0)]
    Cv = np.zeros((len(ce), 128), np.float32)
    Cv[okv] = np.asarray(vemb[ce[okv]], np.float32)
    rf = V["row_feed"]
    Uf = E[vg].astype(np.float32)
    Uf /= np.linalg.norm(Uf, axis=1, keepdims=True) + 1e-9
    hasp = vp >= 0
    Up = np.zeros_like(Uf)
    Up[hasp] = E[vp[hasp]].astype(np.float32)
    Up[hasp] /= np.linalg.norm(Up[hasp], axis=1, keepdims=True) + 1e-9
    D = Uf - Up
    D[hasp] /= np.linalg.norm(D[hasp], axis=1, keepdims=True) + 1e-9
    D[~hasp] = 0
    feats = {"cos_uf": (Cv * Uf[rf]).sum(1), "cos_up": (Cv * Up[rf]).sum(1), "cos_delta": (Cv * D[rf]).sum(1)}
    feats["cos_uf_minus_up"] = np.where(hasp[rf], feats["cos_uf"] - feats["cos_up"], 0.0)
    R["val_has_prev_share"] = {"all": float(hasp.mean()), "early": float(hasp[early].mean()), "late": float(hasp[~early].mean())}
    # N_p vs N_f на val (только ленты с prev)
    ndf = ndcg_per_feed(feats["cos_uf"], yv, vip)
    ndp = ndcg_per_feed(feats["cos_up"], yv, vip)
    R["val_Nf_vs_Np"] = paired(ndf[hasp], ndp[hasp])
    inc = {}
    for k, x in feats.items():
        xz = feed_z(x, vip)
        cache = {a: ndcg_per_feed(zo + a * xz, yv, vip) for a in GRID}
        be = max(GRID, key=lambda a: cache[a][early].mean())
        bl = max(GRID, key=lambda a: cache[a][~early].mean())
        inc[k] = {"solo_full": float(ndcg_per_feed(x, yv, vip).mean()), "a_early": be,
                  "late": paired(cache[be][~early], nd0[~early]), "a_late": bl,
                  "early": paired(cache[bl][early], nd0[early]),
                  "late_hasprev": paired(cache[be][~early & hasp], nd0[~early & hasp])}
        log("val incr", k, json.dumps({kk: (vv if not isinstance(vv, dict) else round(vv["delta"], 5)) for kk, vv in inc[k].items()}))
    R["val_incr_over_old"] = inc

    # ---------- 4) таблицы item_emb между сплитами
    tv = np.load(f"{MM}/val/cand_item_id.npy")
    tt = np.load(f"{MM}/test/cand_item_id.npy")
    te_idx = np.load(f"{MM}/test/cand_emb_idx.npy")
    common, iv, it_ = np.intersect1d(tv, tt, return_indices=True)
    a = ce[iv]
    b = te_idx[it_]
    m = (a >= 0) & (b >= 0)
    TE = np.load(f"{MM}/test/item_emb_fp16.npy", mmap_mode="r")
    ea = np.asarray(vemb[a[m][:200000]], np.float32)
    eb = np.asarray(TE[b[m][:200000]], np.float32)
    cc = (ea * eb).sum(1) / (np.linalg.norm(ea, axis=1) * np.linalg.norm(eb, axis=1) + 1e-9)
    R["item_emb_val_vs_test_same_item"] = {"n": int(len(cc)), "cos_mean": float(cc.mean()),
                                           "identical_share": float((cc > 0.9999).mean())}
    log("item emb tables", json.dumps(R["item_emb_val_vs_test_same_item"]))
    json.dump(R, open(f"{OUT}/l1_report.json", "w"), indent=1)
    log("DONE", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
