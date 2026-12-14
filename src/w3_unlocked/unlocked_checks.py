#!/usr/bin/env python3
"""W3U · Проверка снятых запретов на полном val (14 423 ленты, метки поздних 6 880 открыты).

Блоки:
  B  — будущая история того же пользователя (новые события между лентой f и его более поздними лентами);
  C  — нон-каузальная популярность объявления по всему сплиту (кандидаты/история/новые события, в т.ч. "после t_f");
  D  — target encoding по меткам: train (item, user x cat, user x item) и val cross-time (early <-> late);
  E  — проверки утечек порядка (сырой индекс в ленте, emb_idx, item_id, порядок sample_submission на test);
  F  — стекер LightGBM lambdarank: учим на раннем val -> проверяем на позднем (time-forward, как Public -> Private)
       и 5-fold user-CV на полном val; база сравнения — бленд W1 и якорь старого проекта s8_m2_fdxB_l04.

Будущее берётся только внутри своего сплита (val для val, test для test), чтобы проверка на val повторяла
условия test: ранние ленты ~ Public (много будущего), поздние ~ Private (мало будущего).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


# ----------------------------------------------------------------------------- IO
def load_split(mm, split):
    d = os.path.join(mm, split)

    def L(n, mmap=False):
        a = np.load(os.path.join(d, n + ".npy"), mmap_mode="r")
        return a if mmap else np.asarray(a)

    S = {"split": split}
    for k in ["feed_indptr", "feed_id", "user_id", "feed_ts", "cand_item_id", "cand_cat_id", "cand_emb_idx",
              "hist_indptr", "hist_item_id", "hist_cat_id", "hist_event_type", "hist_source", "hist_emb_idx"]:
        S[k] = L(k)
    S["cand_f1_f5"] = L("cand_f1_f5")
    if split == "val":
        S["target"] = L("cand_target_locked_full").astype(np.int8)
    S["emb"] = L("item_emb_fp16", mmap=True)
    S["emb_valid"] = L("item_emb_valid")
    S["n_feeds"] = len(S["feed_id"])
    S["lens"] = np.diff(S["feed_indptr"])
    S["row_feed"] = np.repeat(np.arange(S["n_feeds"], dtype=np.int64), S["lens"])
    S["row_ts"] = S["feed_ts"][S["row_feed"]]
    S["hrow_feed"] = np.repeat(np.arange(S["n_feeds"], dtype=np.int64), np.diff(S["hist_indptr"]))
    return S


# ----------------------------------------------------------------------------- metric helpers
def feed_z(x, indptr):
    x = np.asarray(x, np.float64)
    lens = np.diff(indptr)
    mu = np.add.reduceat(x, indptr[:-1]) / lens
    d = x - np.repeat(mu, lens)
    sd = np.sqrt(np.add.reduceat(d * d, indptr[:-1]) / lens)
    return d / np.repeat(np.where(sd > 1e-9, sd, 1.0), lens)


def ndcg_per_feed(score, y, indptr, secondary=None):
    """Официальный NDCG: сортировка по убыванию score, при равенстве — негативы раньше позитивов.
    secondary (опц.) — второй ключ сортировки до правила ничьих (для проверки "признак поверх бленда")."""
    n = len(indptr) - 1
    out = np.empty(n)
    maxlen = int(np.diff(indptr).max())
    disc = 1.0 / np.log2(np.arange(2, maxlen + 2))
    for f in range(n):
        s, e = int(indptr[f]), int(indptr[f + 1])
        yy = y[s:e]
        npos = int(yy.sum())
        if npos == 0:
            out[f] = 1.0
            continue
        if secondary is None:
            o = np.lexsort((yy, -score[s:e]))
        else:
            o = np.lexsort((yy, -secondary[s:e], -score[s:e]))
        out[f] = float((yy[o] * disc[: e - s]).sum()) / float(disc[:npos].sum())
    return out


def paired(a, b):
    d = a - b
    se = d.std(ddof=1) / np.sqrt(len(d))
    return {"mean": float(a.mean()), "base": float(b.mean()), "delta": float(d.mean()), "se": float(se),
            "z": float(d.mean() / se) if se > 0 else 0.0}


def subset(indptr, feeds):
    lens = np.diff(indptr)[feeds]
    starts = indptr[feeds]
    rows = np.concatenate([np.arange(s, s + l) for s, l in zip(starts, lens)])
    sub = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    return rows, sub


def count_lookup(keys_sorted, q):
    """Число вхождений q в отсортированном keys_sorted."""
    return np.searchsorted(keys_sorted, q, "right") - np.searchsorted(keys_sorted, q, "left")


# ----------------------------------------------------------------------------- B: same-user future history
ETS = list(range(1, 11))


def same_user_future(S):
    nf = S["n_feeds"]
    uid, ts = S["user_id"], S["feed_ts"]
    ip, hip = S["feed_indptr"], S["hist_indptr"]
    hitem, het, hcat, hemb = S["hist_item_id"], S["hist_event_type"], S["hist_cat_id"], S["hist_emb_idx"]
    citem, ccat, cemb = S["cand_item_id"], S["cand_cat_id"], S["cand_emb_idx"]
    emb, evalid = S["emb"], S["emb_valid"]
    nr = len(citem)
    F = {k: np.zeros(nr, np.float32) for k in
         ["fu_new_any", "fu_new_next_any", "fu_new_cnt", "fu_new_prox", "fu_later_cand", "fu_later_cand_cnt",
          "fu_new_cat", "fu_new_maxcos", "fu_new_et_min"]}
    F["fu_new_etmask"] = np.zeros(nr, np.int64)
    feed = {"has_later": np.zeros(nf, np.float32), "n_new": np.zeros(nf, np.float32),
            "align_fail": np.zeros(nf, np.float32), "dt_next_h": np.full(nf, -1.0, np.float32),
            "n_later": np.zeros(nf, np.float32)}
    pair_items, pair_ts, pair_et = [], [], []

    def key(a, b):
        return a.astype(np.int64) * 512 + (b.astype(np.int64) + 256)

    def new_part(hf, g):
        hg = key(hitem[hip[g]:hip[g + 1]], het[hip[g]:hip[g + 1]])
        if len(hf) == 0:
            return np.arange(len(hg)), len(hg), False
        m = min(8, len(hf))
        if len(hg) >= m:
            cand = np.flatnonzero(hg[: len(hg) - m + 1] == hf[0])
            for k in cand:
                if np.array_equal(hg[k:k + m], hf[:m]):
                    return np.arange(k), int(k), False
        # fallback: события g, айтемов которых нет в истории f
        hf_items = hf // 512
        mask = ~np.isin(hg // 512, hf_items)
        return np.flatnonzero(mask), len(hg), True

    order = np.lexsort((ts, uid))
    us = uid[order]
    b = np.flatnonzero(np.diff(us)) + 1
    starts = np.concatenate([[0], b])
    ends = np.concatenate([b, [nf]])
    for gs, ge in zip(starts, ends):
        if ge - gs < 2 or us[gs] <= 0:
            continue
        fs = order[gs:ge]
        for i in range(len(fs) - 1):
            f = fs[i]
            tf = ts[f]
            later = [g for g in fs[i + 1:] if ts[g] > tf]
            if not later:
                continue
            feed["has_later"][f] = 1
            feed["n_later"][f] = len(later)
            g_next, g_last = later[0], later[-1]
            feed["dt_next_h"][f] = (ts[g_next] - tf) / 3600.0
            hf = key(hitem[hip[f]:hip[f + 1]], het[hip[f]:hip[f + 1]])
            P, k, fail = new_part(hf, g_last)
            Pn, kn, _ = new_part(hf, g_next)
            feed["align_fail"][f] = float(fail)
            feed["n_new"][f] = len(P)
            base = hip[g_last]
            it_new = hitem[base + P]
            et_new = het[base + P]
            cat_new = hcat[base + P]
            emb_new = hemb[base + P]
            prox = 1.0 / (1.0 + (k - 1 - P)) if not fail else np.full(len(P), 0.5)
            it_next = hitem[hip[g_next] + Pn]
            pair_items.append(it_next)
            pair_ts.append(np.full(len(it_next), tf, np.int64))
            pair_et.append(het[hip[g_next] + Pn])

            s, e = int(ip[f]), int(ip[f + 1])
            X = citem[s:e]
            if len(it_new):
                srt = np.argsort(it_new, kind="stable")
                its = it_new[srt]
                cnt = count_lookup(its, X)
                F["fu_new_any"][s:e] = cnt > 0
                F["fu_new_cnt"][s:e] = cnt
                # proximity / event-type mask / min et per item
                for j in np.flatnonzero(cnt > 0):
                    sel = it_new == X[j]
                    F["fu_new_prox"][s + j] = prox[sel].max()
                    F["fu_new_et_min"][s + j] = et_new[sel].min()
                    m = 0
                    for e_ in np.unique(et_new[sel]):
                        m |= 1 << int(e_)
                    F["fu_new_etmask"][s + j] = m
                F["fu_new_cat"][s:e] = np.isin(ccat[s:e], cat_new)
                ce = cemb[s:e]
                ne = np.unique(emb_new[emb_new >= 0])
                ne = ne[evalid[ne]]
                cv = (ce >= 0)
                if len(ne) and cv.any():
                    cv &= evalid[np.where(ce >= 0, ce, 0)]
                    if cv.any():
                        A = np.asarray(emb[ce[cv]], np.float32)
                        Bm = np.asarray(emb[ne], np.float32)
                        mc = (A @ Bm.T).max(1)
                        tmp = np.zeros(e - s, np.float32)
                        tmp[cv] = mc
                        F["fu_new_maxcos"][s:e] = tmp
            if len(it_next):
                F["fu_new_next_any"][s:e] = np.isin(X, it_next)
            lc = np.concatenate([citem[ip[g]:ip[g + 1]] for g in later])
            lcs = np.sort(lc)
            c2 = count_lookup(lcs, X)
            F["fu_later_cand"][s:e] = c2 > 0
            F["fu_later_cand_cnt"][s:e] = c2
    pe = (np.concatenate(pair_items) if pair_items else np.zeros(0, np.int64),
          np.concatenate(pair_ts) if pair_ts else np.zeros(0, np.int64),
          np.concatenate(pair_et) if pair_et else np.zeros(0, np.int8))
    return F, feed, pe


# ----------------------------------------------------------------------------- C: item-level non-causal popularity
def after_before_counts(keys_item, keys_ts, q_item, q_ts):
    comb = (keys_item.astype(np.int64) << 31) | keys_ts.astype(np.int64)
    cs = np.sort(comb)
    q = (q_item.astype(np.int64) << 31) | q_ts.astype(np.int64)
    g0 = np.searchsorted(cs, q_item.astype(np.int64) << 31, "left")
    g1 = np.searchsorted(cs, (q_item.astype(np.int64) + 1) << 31, "left")
    lo = np.searchsorted(cs, q, "left")
    hi = np.searchsorted(cs, q, "right")
    return (g1 - g0).astype(np.float32), (g1 - hi).astype(np.float32), (lo - g0).astype(np.float32)


def item_level(S, pe):
    citem, rts = S["cand_item_id"], S["row_ts"]
    F = {}
    a, af, bf = after_before_counts(citem, rts, citem, rts)
    F["it_cand_all"], F["it_cand_after"], F["it_cand_before"] = a, af, bf
    hitem = S["hist_item_id"]
    hts = S["feed_ts"][S["hrow_feed"]]
    a, af, bf = after_before_counts(hitem, hts, citem, rts)
    F["it_hist_all"], F["it_hist_after"], F["it_hist_before"] = a, af, bf
    huser = S["user_id"][S["hrow_feed"]].astype(np.int64)
    huser = np.where(huser > 0, huser, -(S["hrow_feed"] + 1))
    pairs = np.unique((hitem.astype(np.int64) << 32) + (huser & 0xFFFFFFFF))
    F["it_hist_users"] = count_lookup(np.sort(pairs >> 32), citem.astype(np.int64)).astype(np.float32)
    for e_ in (1, 2, 3, 4, 5):
        m = S["hist_event_type"] == e_
        F[f"it_hist_et{e_}"] = count_lookup(np.sort(hitem[m]), citem).astype(np.float32)
    if len(pe[0]):
        a, af, bf = after_before_counts(pe[0], pe[1], citem, rts)
        F["it_new_all"], F["it_new_after"] = a, af
    else:
        F["it_new_all"] = np.zeros(len(citem), np.float32)
        F["it_new_after"] = np.zeros(len(citem), np.float32)
    F["it_hist_rate"] = F["it_hist_users"] / (F["it_cand_all"] + 1.0)
    F["it_new_rate"] = F["it_new_all"] / (F["it_cand_all"] + 1.0)
    # текущая история самой ленты содержит кандидата (ранее считалось мёртвым)
    hk = np.unique((S["hrow_feed"] << 31) | hitem.astype(np.int64))
    F["cur_hist_has_cand"] = (count_lookup(hk, (S["row_feed"] << 31) | citem.astype(np.int64)) > 0).astype(np.float32)
    return F


# ----------------------------------------------------------------------------- D: target encoding
def te_train(mm, splits):
    d = os.path.join(mm, "train")
    items = np.load(os.path.join(d, "cand_item_id.npy"), mmap_mode="r")
    tgt = np.load(os.path.join(d, "cand_target.npy"), mmap_mode="r")
    cat = np.load(os.path.join(d, "cand_cat_id.npy"), mmap_mode="r")
    indptr = np.load(os.path.join(d, "feed_indptr.npy"))
    uid = np.load(os.path.join(d, "user_id.npy"))
    need_i = np.unique(np.concatenate([S["cand_item_id"] for S in splits]))
    need_u = np.unique(np.concatenate([S["user_id"] for S in splits]))
    need_u = need_u[need_u > 0]
    maxi = int(max(need_i.max(), 120_000_000))
    imap = np.full(maxi + 1, -1, np.int32)
    imap[need_i] = np.arange(len(need_i), dtype=np.int32)
    umax = int(max(uid.max(), need_u.max()))
    ulut = np.zeros(umax + 1, bool)
    ulut[need_u] = True
    imp = np.zeros(len(need_i), np.float64)
    clk = np.zeros(len(need_i), np.float64)
    uc_keys, uc_t, ui_keys, ui_t = [], [], [], []
    n = len(items)
    step = 20_000_000
    fstarts = indptr[:-1]
    for s in range(0, n, step):
        e = min(n, s + step)
        it = np.asarray(items[s:e])
        it = np.where(it <= maxi, it, 0)
        t = np.asarray(tgt[s:e]).astype(np.float64)
        idx = imap[it]
        m = idx >= 0
        imp += np.bincount(idx[m], minlength=len(need_i))
        clk += np.bincount(idx[m], weights=t[m], minlength=len(need_i))
        # user per row for this chunk
        f0 = np.searchsorted(indptr, s, "right") - 1
        f1 = np.searchsorted(indptr, e, "left")
        fr = np.repeat(np.arange(f0, f1), np.diff(np.clip(indptr[f0:f1 + 1], s, e)))
        u = uid[fr]
        mu = ulut[np.clip(u, 0, umax)] & (u > 0)
        if mu.any():
            c = np.asarray(cat[s:e])[mu].astype(np.int64)
            uu = u[mu].astype(np.int64)
            uc_keys.append((uu << 16) | (c & 0xFFFF))
            uc_t.append(t[mu].astype(np.int8))
            ui_keys.append((uu << 31) | it[mu].astype(np.int64))
            ui_t.append(t[mu].astype(np.int8))
        log(f"  te_train chunk {s // step + 1}/{(n + step - 1) // step}")
    uck = np.concatenate(uc_keys); uct = np.concatenate(uc_t)
    uik = np.concatenate(ui_keys); uit = np.concatenate(ui_t)

    def agg(k, t):
        o = np.argsort(k, kind="stable")
        k, t = k[o], t[o]
        u, st = np.unique(k, return_index=True)
        cnt = np.diff(np.append(st, len(k)))
        cl = np.add.reduceat(t.astype(np.float64), st)
        return u, cnt.astype(np.float64), cl

    uc = agg(uck, uct)
    ui = agg(uik, uit)
    gctr = float(clk.sum() / max(imp.sum(), 1))
    return {"need_i": need_i, "imp": imp, "clk": clk, "uc": uc, "ui": ui, "gctr": gctr}


def apply_te_train(T, S, a_item=30.0, a_uc=10.0):
    citem = S["cand_item_id"]
    j = np.searchsorted(T["need_i"], citem)
    imp, clk = T["imp"][j], T["clk"][j]
    F = {"te_tr_item_ctr": ((clk + a_item * T["gctr"]) / (imp + a_item)).astype(np.float32),
         "te_tr_item_imp": np.log1p(imp).astype(np.float32),
         "te_tr_item_clk": np.log1p(clk).astype(np.float32)}
    u = S["user_id"][S["row_feed"]].astype(np.int64)
    kuc = (u << 16) | (S["cand_cat_id"].astype(np.int64) & 0xFFFF)
    for name, (keys, cnt, cl), q in (("uc", T["uc"], kuc), ("ui", T["ui"], (u << 31) | citem.astype(np.int64))):
        p = np.searchsorted(keys, q)
        p = np.clip(p, 0, len(keys) - 1)
        hit = (keys[p] == q) & (u > 0)
        c = np.where(hit, cnt[p], 0.0)
        k = np.where(hit, cl[p], 0.0)
        F[f"te_tr_{name}_imp"] = np.log1p(c).astype(np.float32)
        F[f"te_tr_{name}_clk"] = k.astype(np.float32)
        F[f"te_tr_{name}_ctr"] = ((k + a_uc * T["gctr"]) / (c + a_uc)).astype(np.float32)
    return F


def te_val_cross(S, early_feed, a=20.0):
    """Item / user x cat CTR из другой временной половины val (early <-> late)."""
    citem = S["cand_item_id"].astype(np.int64)
    y = S["target"].astype(np.float64)
    re = early_feed[S["row_feed"]]
    u = S["user_id"][S["row_feed"]].astype(np.int64)
    kuc = (u << 16) | (S["cand_cat_id"].astype(np.int64) & 0xFFFF)
    g = float(y.mean())
    F = {k: np.zeros(len(y), np.float32) for k in
         ["te_va_item_ctr", "te_va_item_imp", "te_va_item_clk", "te_va_uc_ctr", "te_va_uc_imp"]}
    for src_mask, dst_mask in ((re, ~re), (~re, re)):
        for name, keys in (("item", citem), ("uc", kuc)):
            ks = keys[src_mask]
            ys = y[src_mask]
            if name == "uc":
                ok = u[src_mask] > 0
                ks, ys = ks[ok], ys[ok]
            o = np.argsort(ks, kind="stable")
            ks, ys = ks[o], ys[o]
            uk, st = np.unique(ks, return_index=True)
            cnt = np.diff(np.append(st, len(ks))).astype(np.float64)
            cl = np.add.reduceat(ys, st) if len(ks) else np.zeros(0)
            q = keys[dst_mask]
            p = np.clip(np.searchsorted(uk, q), 0, max(len(uk) - 1, 0))
            hit = (uk[p] == q) if len(uk) else np.zeros(len(q), bool)
            if name == "uc":
                hit &= u[dst_mask] > 0
            c = np.where(hit, cnt[p], 0.0)
            k = np.where(hit, cl[p], 0.0)
            F[f"te_va_{name}_ctr"][dst_mask] = (k + a * g) / (c + a)
            F[f"te_va_{name}_imp"][dst_mask] = np.log1p(c)
            if name == "item":
                F["te_va_item_clk"][dst_mask] = k
    return F


# ----------------------------------------------------------------------------- F: stacker
def lgb_rank(Xtr, ytr, gtr, Xte, rounds=(200, 400, 800), seed=0, threads=32):
    import lightgbm as lgb
    params = dict(objective="lambdarank", metric="ndcg", learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=10.0, lambdarank_truncation_level=60, num_threads=threads, verbose=-1, seed=seed)
    ds = lgb.Dataset(Xtr, np.asarray(ytr, np.int32), group=gtr, free_raw_data=False)
    bst = lgb.train(params, ds, num_boost_round=max(rounds))
    preds = {r: bst.predict(Xte, num_iteration=r) for r in rounds}
    imp = dict(zip(bst.feature_name(), bst.feature_importance("gain").tolist()))
    return preds, imp


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    _root = os.environ.get("AVITO_ROOT", str(Path(__file__).resolve().parents[2] / "data"))
    _old = os.environ.get("OLD_ROOT", "/workspace")
    ap.add_argument("--root", default=_root)
    ap.add_argument("--old", default=f"{_old}/r395/stage10/members10")
    ap.add_argument("--canon", default=f"{_old}/canonical")
    ap.add_argument("--out", default=f"{_root}/w3u")
    ap.add_argument("--skip-train-te", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    mm = os.path.join(args.root, "memmap")
    R = {"note": "full val, late labels unlocked; future only within own split"}

    V = load_split(mm, "val")
    Te = load_split(mm, "test")
    meta = np.load(os.path.join(mm, "val_meta.npz"))
    early = meta["early_mask"].astype(bool)
    fold = meta["d36_fold"]
    y = V["target"].astype(np.float64)
    ip = V["feed_indptr"]
    log("loaded val/test", V["n_feeds"], Te["n_feeds"])

    # ---------------- base predictions
    P = {}
    P["tC"] = np.load(f"{args.root}/tC/val_pred_s951.npy")
    P["tB"] = np.load(f"{args.root}/tB/val_pred_s951.npy")
    for k in ("xgb", "lgb", "cb", "blend"):
        P[f"tD_{k}"] = np.load(f"{args.root}/tD/val_pred_{k}_s951.npy")
    Z = {k: feed_z(v, ip) for k, v in P.items()}
    Z["W1"] = feed_z(0.40 * Z["tC"] + 0.50 * Z["tD_blend"] + 0.10 * Z["tB"], ip)
    # old project anchor -> v2 row order via (feed_id, item_id)
    try:
        import pyarrow.parquet as pq
        rm = pq.read_table(os.path.join(args.canon, "val_rowmap.parquet")).to_pydict()
        old = np.load(os.path.join(args.old, "anchor_s8_m2_fdxB_l04_val.npy"))
        okeys = (np.asarray(rm["feed_id"], np.int64) << 31) | np.asarray(rm["item_id"], np.int64)
        osc = old[np.asarray(rm["canonical_row_idx"], np.int64)]
        vk = (V["feed_id"][V["row_feed"]].astype(np.int64) << 31) | V["cand_item_id"].astype(np.int64)
        o = np.argsort(okeys)
        p = np.searchsorted(okeys[o], vk)
        assert np.array_equal(okeys[o][p], vk), "rowmap join failed"
        Z["old_anchor"] = feed_z(osc[o][p], ip)
        Z["W1_old50"] = feed_z(0.5 * Z["W1"] + 0.5 * Z["old_anchor"], ip)
        log("old anchor joined")
    except Exception as ex:  # noqa
        R["old_anchor_error"] = repr(ex)
        log("old anchor FAILED", ex)

    base_nd = {k: ndcg_per_feed(v, y, ip) for k, v in Z.items()}
    R["base"] = {k: {"full": float(v.mean()), "early": float(v[early].mean()), "late": float(v[~early].mean())}
                 for k, v in base_nd.items()}
    log("base", json.dumps(R["base"]))

    # ---------------- B / C features
    FB, feedB, pe = same_user_future(V)
    log("B val done")
    FC = item_level(V, pe)
    log("C val done")
    FBt, feedBt, pet = same_user_future(Te)
    FCt = item_level(Te, pet)
    log("B/C test done")
    for k, v in feedB.items():
        FB[f"fd_{k}"] = v[V["row_feed"]]
    for k, v in feedBt.items():
        FBt[f"fd_{k}"] = v[Te["row_feed"]]

    # coverage & precision
    cov = {}
    base_rate = float(y.mean())
    for k in ("fu_new_any", "fu_new_next_any", "fu_later_cand", "fu_new_cat", "cur_hist_has_cand"):
        x = FB[k] if k in FB else FC[k]
        m = x > 0
        cov[k] = {"row_share": float(m.mean()), "precision": float(y[m].mean()) if m.any() else None,
                  "recall_pos": float(m[y > 0].mean()), "base_rate": base_rate,
                  "row_share_early": float(m[early[V['row_feed']]].mean()),
                  "row_share_late": float(m[~early[V['row_feed']]].mean())}
    for e_ in ETS:
        m = (FB["fu_new_etmask"] >> e_) & 1 > 0
        cov[f"fu_new_et{e_}"] = {"row_share": float(m.mean()), "precision": float(y[m].mean()) if m.any() else None,
                                 "recall_pos": float(m[y > 0].mean())}
    cov["feeds_has_later_val"] = {"all": float(feedB["has_later"].mean()), "early": float(feedB["has_later"][early].mean()),
                                  "late": float(feedB["has_later"][~early].mean()),
                                  "align_fail_share": float(feedB["align_fail"][feedB["has_later"] > 0].mean())}
    # test public/private proxy: первые 30% лент по времени
    tts = Te["feed_ts"]
    thr = np.quantile(tts, 0.30)
    pub = tts <= thr
    cov["feeds_has_later_test"] = {"all": float(feedBt["has_later"].mean()), "public": float(feedBt["has_later"][pub].mean()),
                                   "private": float(feedBt["has_later"][~pub].mean())}
    rpub = pub[Te["row_feed"]]
    cov["test_fu_new_any_rows"] = {"public": float((FBt["fu_new_any"][rpub] > 0).mean()),
                                   "private": float((FBt["fu_new_any"][~rpub] > 0).mean())}
    R["coverage"] = cov
    log("coverage", json.dumps(cov)[:2000])

    # ---------------- D: TE
    FD = te_val_cross(V, early)
    if not args.skip_train_te:
        T = te_train(mm, [V, Te])
        FD.update(apply_te_train(T, V))
        FDt_train = apply_te_train(T, Te)
        np.savez_compressed(os.path.join(args.out, "te_train_test.npz"), **FDt_train)
        log("D train TE done")

    # ---------------- E: order leak checks
    E = {}
    rowpos = (np.arange(len(y)) - ip[V["row_feed"]]).astype(np.float64)
    for name, x in (("raw_pos", rowpos), ("emb_idx", V["cand_emb_idx"].astype(np.float64)),
                    ("item_id", V["cand_item_id"].astype(np.float64))):
        E[name] = {"desc": float(ndcg_per_feed(x, y, ip).mean()), "asc": float(ndcg_per_feed(-x, y, ip).mean())}
    rnd = np.random.default_rng(0).random(len(y))
    E["random"] = float(ndcg_per_feed(rnd, y, ip).mean())
    try:
        import pyarrow.parquet as pq
        sub = pq.read_table(os.path.join(args.root, "raw/competition/sample_submission.parquet"),
                            columns=["feed_id", "item_id"]).to_pydict()
        sf = np.asarray(sub["feed_id"], np.int64)
        si = np.asarray(sub["item_id"], np.int64)
        # позиция строки внутри ленты в порядке sample_submission
        o = np.argsort(sf, kind="stable")
        sfo = sf[o]
        st = np.searchsorted(sfo, sfo, "left")
        pos_sub = np.empty(len(sf))
        pos_sub[o] = np.arange(len(sf)) - st
        sk = (sf << 31) | si
        tk = (Te["feed_id"][Te["row_feed"]].astype(np.int64) << 31) | Te["cand_item_id"].astype(np.int64)
        so = np.argsort(sk)
        p = np.searchsorted(sk[so], tk)
        pos_t = pos_sub[so][p]
        tpred = np.load(f"{args.root}/tC/test_pred_s951.npy").astype(np.float64)
        tip = Te["feed_indptr"]
        rh = []
        rh_mem = []
        memrow = (np.arange(len(tpred)) - tip[Te["row_feed"]]).astype(np.float64)
        for f in range(Te["n_feeds"]):
            s, e = tip[f], tip[f + 1]
            a = np.argsort(np.argsort(tpred[s:e]))
            for arr, acc in ((pos_t, rh), (memrow, rh_mem)):
                b_ = np.argsort(np.argsort(arr[s:e]))
                acc.append(np.corrcoef(a, b_)[0, 1])
        E["test_sample_order_spearman_vs_tC"] = {"mean": float(np.nanmean(rh)), "se": float(np.nanstd(rh) / np.sqrt(len(rh)))}
        E["test_memmap_order_spearman_vs_tC"] = {"mean": float(np.nanmean(rh_mem)), "se": float(np.nanstd(rh_mem) / np.sqrt(len(rh_mem)))}
        E["sample_order_equals_memmap_share"] = float(np.mean(pos_t == memrow))
    except Exception as ex:  # noqa
        E["sample_error"] = repr(ex)
    R["order_checks"] = E
    log("order checks", json.dumps(E))

    # ---------------- solo NDCG of every new feature + "feature over W1" lexicographic
    ALL = {}
    ALL.update(FB)
    ALL.update(FC)
    ALL.update(FD)
    ALL.pop("fu_new_etmask", None)
    solo = {}
    for k, x in ALL.items():
        x = np.asarray(x, np.float64)
        d = ndcg_per_feed(x, y, ip)
        a = ndcg_per_feed(-x, y, ip)
        best = d if d.mean() >= a.mean() else a
        sign = 1.0 if d.mean() >= a.mean() else -1.0
        over = ndcg_per_feed(sign * x, y, ip, secondary=Z["W1"])
        solo[k] = {"dir": "desc" if sign > 0 else "asc", "solo_full": float(best.mean()),
                   "over_W1_early": paired(over[early], base_nd["W1"][early]),
                   "over_W1_late": paired(over[~early], base_nd["W1"][~early])}
    R["solo"] = solo
    log("solo done")

    # ---------------- stacker
    fresh = np.load(f"{args.root}/tA/fresh_lf_val.npy", mmap_mode="r")
    base_cols = {k: Z[k] for k in ("tC", "tB", "tD_xgb", "tD_lgb", "tD_cb")}
    raw = {f"f{i + 1}": V["cand_f1_f5"][:, i] for i in range(5)}
    raw.update({f"fresh_{i}": np.asarray(fresh[:, i]) for i in range(fresh.shape[1])})
    groups = {
        "S0_base": [base_cols],
        "S1_base_raw": [base_cols, raw],
        "S2_+TEtrain": [base_cols, raw, {k: v for k, v in FD.items() if k.startswith("te_tr")}],
        "S3_+TEval": [base_cols, raw, {k: v for k, v in FD.items() if k.startswith("te_va")}],
        "S4_+itemfuture": [base_cols, raw, FC],
        "S5_+userfuture": [base_cols, raw, {k: v for k, v in FB.items() if k != "fu_new_etmask"}],
        "S6_all": [base_cols, raw, FC, FD, {k: v for k, v in FB.items() if k != "fu_new_etmask"}],
    }
    if "old_anchor" in Z:
        groups["S7_all+old"] = groups["S6_all"] + [{"old_anchor": Z["old_anchor"]}]
    early_feeds = np.flatnonzero(early)
    late_feeds = np.flatnonzero(~early)
    rtr, gtr_ip = subset(ip, early_feeds)
    rte, gte_ip = subset(ip, late_feeds)
    ST = {}
    for gname, parts in groups.items():
        cols = {}
        for p_ in parts:
            cols.update(p_)
        names = list(cols)
        X = np.column_stack([np.asarray(cols[n], np.float32) for n in names])
        preds, imp = lgb_rank(X[rtr], y[rtr], np.diff(gtr_ip), X[rte])
        res = {}
        for r, pr in preds.items():
            nd = ndcg_per_feed(pr, y[rte], gte_ip)
            res[f"late_r{r}"] = paired(nd, base_nd["W1"][late_feeds])
            if "old_anchor" in Z:
                res[f"late_r{r}_vs_old"] = paired(nd, base_nd["old_anchor"][late_feeds])
            if r == 400:
                hl = feedB["has_later"][late_feeds] > 0
                res["late_r400_has_later"] = paired(nd[hl], base_nd["W1"][late_feeds][hl])
                res["late_r400_no_later"] = paired(nd[~hl], base_nd["W1"][late_feeds][~hl])
        top = sorted(imp.items(), key=lambda kv: -kv[1])[:25]
        res["top_gain"] = [[k, round(v, 1)] for k, v in top]
        res["n_features"] = len(names)
        ST[gname] = res
        log("stack", gname, json.dumps({k: v for k, v in res.items() if k.startswith("late_r400")}))
    R["stack_early_to_late"] = ST

    # 5-fold user CV on full val for the best two sets
    CV = {}
    for gname in ("S1_base_raw", "S6_all") + (("S7_all+old",) if "S7_all+old" in groups else ()):
        cols = {}
        for p_ in groups[gname]:
            cols.update(p_)
        X = np.column_stack([np.asarray(cols[n], np.float32) for n in cols])
        oof = np.zeros(len(y))
        for k in range(5):
            trf = np.flatnonzero(fold != k)
            tef = np.flatnonzero(fold == k)
            r1, g1 = subset(ip, trf)
            r2, g2 = subset(ip, tef)
            pr, _ = lgb_rank(X[r1], y[r1], np.diff(g1), X[r2], rounds=(400,))
            oof[r2] = pr[400]
        nd = ndcg_per_feed(oof, y, ip)
        CV[gname] = {"full_vs_W1": paired(nd, base_nd["W1"]), "early_vs_W1": paired(nd[early], base_nd["W1"][early]),
                     "late_vs_W1": paired(nd[~early], base_nd["W1"][~early])}
        if "old_anchor" in Z:
            CV[gname]["full_vs_old"] = paired(nd, base_nd["old_anchor"])
        log("cv", gname, json.dumps(CV[gname]))
    R["stack_user_cv5"] = CV

    # save features for reuse
    np.savez_compressed(os.path.join(args.out, "feat_val.npz"), **{k: np.asarray(v) for k, v in ALL.items()})
    np.savez_compressed(os.path.join(args.out, "feat_test_BC.npz"),
                        **{k: np.asarray(v) for k, v in {**FBt, **FCt}.items() if k != "fu_new_etmask"})
    with open(os.path.join(args.out, "checks_report.json"), "w") as f:
        json.dump(R, f, indent=1, ensure_ascii=False)
    log("DONE ->", os.path.join(args.out, "checks_report.json"))


if __name__ == "__main__":
    main()
