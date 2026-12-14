"""sigsearch.build_new2 · волна 4: сигналы, которых нет ни в v2, ни в 70 колонках старого проекта.

n_fdev (7)  — «необычность» f кандидата в этой ленте: f_k минус среднее f_k этого объявления по всем его показам
              (все сплиты, только входы, без меток), log числа показов объявления, средний |отклонения|.
              Идея: f1..f5 — оценки продакшена в контексте ленты; если в этой ленте объявлению дали заметно
              больше, чем обычно, это сигнал персонального соответствия.
n_ftaste (12) — вкус пользователя в пространстве f: для событий истории (последние 32) берём среднее f их
              объявлений (таблица выше); для кандидата — z_k = (f̄_cand,k − mean_hist,k) / (std_hist,k + 0.05)
              по k=1..5, то же по сильным событиям (тип ≠ 1), средний |z| и доля событий с известным f.
n_cattrans (6) — направленные переходы между категориями в историях: P(категория следующего события = c |
              категория текущего). Корпус — последний снимок истории каждого пользователя по всем сплитам;
              переходы собственного снимка пользователя строки вычитаются. Признаки: log P(c | последнее событие),
              среднее по 3 последним, взвешенное 1/(1+j) по 10 последним, по последнему сильному событию,
              лифт к общей частоте c, z внутри ленты.

Запуск: python -m src.sigsearch.build_new2 [--groups n_fdev,n_ftaste,n_cattrans]
"""
from __future__ import annotations

import argparse

import numpy as np
from numba import njit, prange

from .build import put
from .common import CACHE, MM, Part, feed_z, log

PARTS = ("train", "hold", "val", "test")
SPLIT = {"train": "train", "hold": "train", "val": "val", "test": "test"}


def load_parts():
    s = np.load(CACHE / "sample.npz")
    return {"train": Part("train", "train", s["rank"]), "hold": Part("hold", "train", s["hold"]),
            "val": Part("val", "val"), "test": Part("test", "test")}


def have(p, g):
    return (CACHE / f"{p}__{g}.npy").exists()


# ----------------------------------------------------------------------------- таблица среднего f по объявлению
def item_f_table():
    f_out = CACHE.parent / "sig_shared" / "item_fmean.npy"
    c_out = f_out.with_name("item_fcnt.npy")
    if f_out.exists():
        return np.load(f_out, mmap_mode="r"), np.load(c_out, mmap_mode="r")
    NI = 0
    for s in ("train", "val", "test"):
        NI = max(NI, int(np.load(MM / s / "cand_item_id.npy", mmap_mode="r").max()) + 1)
    S = np.zeros((NI, 5), np.float64)
    C = np.zeros(NI, np.int64)
    for s in ("train", "val", "test"):
        ci = np.load(MM / s / "cand_item_id.npy", mmap_mode="r")
        F = np.load(MM / s / "cand_f1_f5.npy", mmap_mode="r")
        step = 40_000_000
        for a in range(0, len(ci), step):
            c = np.asarray(ci[a:a + step])
            f = np.asarray(F[a:a + step], np.float64)
            C += np.bincount(c, minlength=NI)[:NI]
            for k in range(5):
                S[:, k] += np.bincount(c, weights=f[:, k], minlength=NI)[:NI]
        log(f"item f table: {s} done")
    M = (S / np.maximum(C, 1)[:, None]).astype(np.float32)
    M[C == 0] = np.nan
    f_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(f_out, M)
    np.save(c_out, C.astype(np.int32))
    log(f"item f table: NI={NI:,} items with impressions={int((C > 0).sum()):,}")
    return np.load(f_out, mmap_mode="r"), np.load(c_out, mmap_mode="r")


def fam_fdev(parts, M, C):
    for nm, p in parts.items():
        if have(nm, "n_fdev"):
            continue
        ci = p.item.astype(np.int64)
        f = p.cand("cand_f1_f5").astype(np.float32)
        m = np.asarray(M[np.clip(ci, 0, len(M) - 1)])
        cnt = np.asarray(C[np.clip(ci, 0, len(C) - 1)]).astype(np.float32)
        dev = f - m
        out = np.column_stack([dev, np.log1p(cnt), np.nanmean(np.abs(dev), 1)]).astype(np.float32)
        put(nm, "n_fdev", out, [f"fdev:f{k + 1}" for k in range(5)] + ["fdev:log_imp", "fdev:mean_abs"])
        log(f"n_fdev {nm}: {out.shape} nan={np.isnan(out[:, 0]).mean():.3f}")


@njit(parallel=True, cache=False)
def _taste(ip, hp, hf, hstrong, cf, L, out):
    n = len(ip) - 1
    for f in prange(n):
        h0 = hp[f]
        h1 = min(hp[f + 1], hp[f] + L)
        mu = np.zeros(5)
        sd = np.zeros(5)
        mus = np.zeros(5)
        cnt = 0
        cs = 0
        for j in range(h0, h1):
            if not np.isnan(hf[j, 0]):
                cnt += 1
                for k in range(5):
                    mu[k] += hf[j, k]
                    sd[k] += hf[j, k] * hf[j, k]
                if hstrong[j]:
                    cs += 1
                    for k in range(5):
                        mus[k] += hf[j, k]
        tot = h1 - h0
        for i in range(ip[f], ip[f + 1]):
            out[i, 11] = cnt / tot if tot > 0 else 0.0
            if cnt < 2:
                for k in range(11):
                    out[i, k] = np.nan
                continue
            sabs = 0.0
            for k in range(5):
                m = mu[k] / cnt
                v = max(sd[k] / cnt - m * m, 0.0)
                z = (cf[i, k] - m) / (np.sqrt(v) + 0.05)
                out[i, k] = z
                sabs += abs(z)
                out[i, 5 + k] = (cf[i, k] - mus[k] / cs) if cs > 0 else np.nan
            out[i, 10] = sabs / 5.0


def fam_ftaste(parts, M, L: int = 32):
    for nm, p in parts.items():
        if have(nm, "n_ftaste"):
            continue
        hi = p.hist("hist_item_id").astype(np.int64)
        hf = np.asarray(M[np.clip(hi, 0, len(M) - 1)], np.float64)
        hf[(hi < 0) | (hi >= len(M))] = np.nan
        hs = p.hist("hist_event_type") != 1
        cf = np.asarray(M[np.clip(p.item.astype(np.int64), 0, len(M) - 1)], np.float64)  # среднее f кандидата
        out = np.full((p.n_rows, 12), np.nan, np.float64)
        _taste(p.indptr.astype(np.int64), p.hindptr.astype(np.int64), hf, hs, cf, L, out)
        names = [f"ft:z_f{k + 1}" for k in range(5)] + [f"ft:strong_d_f{k + 1}" for k in range(5)] + ["ft:mean_abs_z", "ft:hist_known"]
        put(nm, "n_ftaste", out.astype(np.float32), names)
        log(f"n_ftaste {nm}: nan={np.isnan(out[:, 0]).mean():.3f}")


# ----------------------------------------------------------------------------- переходы между категориями
@njit(cache=False)
def _trans_counts(sp, cats, NC, T):
    for s in range(len(sp) - 1):
        for j in range(sp[s] + 1, sp[s + 1]):  # события: 0 = новейшее; переход cats[j] -> cats[j-1]
            a = cats[j]
            b = cats[j - 1]
            if 0 <= a < NC and 0 <= b < NC:
                T[a, b] += 1.0


@njit(cache=False)
def _prob(a, c, T, rowsum, Own, NC):
    if a < 0 or a >= NC:
        return np.nan
    rs = rowsum[a]
    for b in range(NC):
        rs -= Own[a, b]
    return (T[a, c] - Own[a, c] + 1.0) / (rs + NC)


@njit(parallel=True, cache=False)
def _trans_feats(ip, hp, hc, hstrong, cc, T, rowsum, colp, own_sp, own_c, own_idx, out):
    n = len(ip) - 1
    NC = T.shape[0]
    for f in prange(n):
        # собственные переходы пользователя (вычитаются)
        Own = np.zeros((NC, NC))
        o = own_idx[f]
        if o >= 0:
            for j in range(own_sp[o] + 1, own_sp[o + 1]):
                a = own_c[j]
                b = own_c[j - 1]
                if 0 <= a < NC and 0 <= b < NC:
                    Own[a, b] += 1.0
        h0 = hp[f]
        h1 = hp[f + 1]
        strong_c = -1
        for j in range(h0, min(h1, h0 + 50)):
            if hstrong[j]:
                strong_c = hc[j]
                break
        for i in range(ip[f], ip[f + 1]):
            c = cc[i]
            if c < 0 or c >= NC or h1 <= h0:
                continue

            p1 = _prob(hc[h0], c, T, rowsum, Own, NC)
            s3 = 0.0
            n3 = 0
            sw = 0.0
            ww = 0.0
            for j in range(h0, min(h1, h0 + 10)):
                pj = _prob(hc[j], c, T, rowsum, Own, NC)
                if np.isnan(pj):
                    continue
                if j < h0 + 3:
                    s3 += pj
                    n3 += 1
                w = 1.0 / (1.0 + (j - h0))
                sw += w * pj
                ww += w
            m3 = s3 / n3 if n3 > 0 else np.nan
            out[i, 0] = np.log(p1) if not np.isnan(p1) else np.nan
            out[i, 1] = np.log(m3) if n3 > 0 else np.nan
            out[i, 2] = np.log(sw / ww) if ww > 0 else np.nan
            ps = _prob(strong_c, c, T, rowsum, Own, NC) if strong_c >= 0 else np.nan
            out[i, 3] = np.log(ps) if not np.isnan(ps) else np.nan
            out[i, 4] = np.log(m3 / colp[c]) if n3 > 0 else np.nan


def fam_cattrans(parts):
    if all(have(nm, "n_cattrans") for nm in parts):
        return
    NC = 64
    # корпус: последний снимок каждого пользователя по всем сплитам (анонимные ленты — каждая своим снимком)
    U, T_, S, F = [], [], [], []
    for si, s_ in enumerate(("train", "val", "test")):
        u = np.load(MM / s_ / "user_id.npy").astype(np.int64)
        U.append(u); T_.append(np.load(MM / s_ / "feed_ts.npy")); S.append(np.full(len(u), si, np.int8)); F.append(np.arange(len(u)))
    U, T_, S, F = map(np.concatenate, (U, T_, S, F))
    o = np.lexsort((-T_, U))
    first = np.ones(len(o), bool)
    first[1:] = U[o][1:] != U[o][:-1]
    sel = o[first | (U[o] == 0)]
    T = np.zeros((NC, NC), np.float64)
    seqs = {}
    for si, s_ in enumerate(("train", "val", "test")):
        keep = np.sort(F[sel][S[sel] == si])
        hp = np.load(MM / s_ / "hist_indptr.npy")
        st, ln = hp[keep], hp[keep + 1] - hp[keep]
        sp = np.concatenate([[0], np.cumsum(ln)]).astype(np.int64)
        idx = np.repeat(st - sp[:-1], ln) + np.arange(int(sp[-1]), dtype=np.int64)
        cats = np.asarray(np.load(MM / s_ / "hist_cat_id.npy", mmap_mode="r")[idx]).astype(np.int64)
        _trans_counts(sp, cats, NC, T)
        seqs[si] = (keep, sp, cats)
        log(f"cattrans corpus {s_}: seqs={len(keep):,} events={len(cats):,}")
    rowsum = T.sum(1)
    colp = (T.sum(0) + 1.0) / (T.sum() + NC)
    latest = {}
    for i in sel:
        if U[i] > 0:
            latest[int(U[i])] = (int(S[i]), int(F[i]))
    sidx = {"train": 0, "val": 1, "test": 2}
    # единый массив «своих» снимков для numba
    all_sp, all_c, off = [0], [], 0
    base_of = {}
    for si in (0, 1, 2):
        keep, sp, cats = seqs[si]
        base_of[si] = (len(all_sp) - 1, keep)
        all_sp.extend((sp[1:] + off).tolist())
        all_c.append(cats)
        off += int(sp[-1])
    own_sp = np.asarray(all_sp, np.int64)
    own_c = np.concatenate(all_c).astype(np.int64)
    for nm, p in parts.items():
        if have(nm, "n_cattrans"):
            continue
        own_idx = np.full(p.n_feeds, -1, np.int64)
        for f in range(p.n_feeds):
            u = int(p.user[f])
            src = latest.get(u) if u > 0 else (sidx[p.split], int(p.feeds[f]))
            if src is None:
                continue
            b, keep = base_of[src[0]]
            j = np.searchsorted(keep, src[1])
            if j < len(keep) and keep[j] == src[1]:
                own_idx[f] = b + j
        hc = p.hist("hist_cat_id").astype(np.int64)
        hs = p.hist("hist_event_type") != 1
        cc = p.cand("cand_cat_id").astype(np.int64)
        out = np.full((p.n_rows, 6), np.nan, np.float64)
        _trans_feats(p.indptr.astype(np.int64), p.hindptr.astype(np.int64), hc, hs, cc, T, rowsum, colp,
                     own_sp, own_c, own_idx, out)
        out[:, 5] = feed_z(out[:, 1], p.indptr)
        put(nm, "n_cattrans", out.astype(np.float32),
            ["ct:logp_last", "ct:logp_last3", "ct:logp_w10", "ct:logp_strong", "ct:lift3", "ct:logp_last3_z"])
        log(f"n_cattrans {nm}: nan={np.isnan(out[:, 1]).mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="n_fdev,n_ftaste,n_cattrans")
    a = ap.parse_args()
    g = a.groups.split(",")
    parts = load_parts()
    log({k: (v.n_feeds, v.n_rows) for k, v in parts.items()})
    if "n_cattrans" in g:
        fam_cattrans(parts)
    if "n_fdev" in g or "n_ftaste" in g:
        M, C = item_f_table()
        if "n_fdev" in g:
            fam_fdev(parts, M, C)
        if "n_ftaste" in g:
            fam_ftaste(parts, M)
    log("NEW2 DONE")


if __name__ == "__main__":
    main()
