"""sigsearch.build · выборка, база avito_v2, ранее собранные сигналы и новые семейства-гипотезы.

Запуск из корня репозитория на поде:  python -m src.sigsearch.build --stage all

Части данных:
  train  — случайные ленты train последних трёх дней (17–19.09), на них учится модель стенда;
  hold   — «случайные» ленты train (prandom >= 0.9) тех же дней, в обучение не идут (второй свидетель);
  val    — весь val; test — весь test.
Статистики по объявлениям считаются с лагом: для train/hold — по ранним дням (6–13.09, отставание 4–6 дней),
для val/test — по последним 8 дням train. «Устаревший val» = val с таблицами ранних дней (9–11 дней).

Каждое семейство пишется в CACHE/<part>__<group>.npy (float32, NaN = нет значения), имена — в columns.json.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from .common import (CACHE, MM, OLD_PREP, OLD_X9, PRANDOM, ROOT, Part, feed_z, log, msk_day, save_json)

SHARED = Path(__import__("os").environ.get("SIG_SHARED", "/root/sig_shared"))  # не зависит от выборки

COLS: Dict[str, List[str]] = {}


def put(part: str, group: str, arr: np.ndarray, names: List[str]) -> None:
    arr = np.ascontiguousarray(arr, np.float32)
    assert arr.ndim == 2 and arr.shape[1] == len(names), (group, arr.shape, len(names))
    arr[~np.isfinite(arr)] = np.nan
    np.save(CACHE / f"{part}__{group}.npy", arr)
    if group in COLS:
        assert COLS[group] == names, group
    COLS[group] = names
    save_json(names, CACHE / f"names__{group}.json")  # безопасно при нескольких процессах


def have(part: str, group: str) -> bool:
    return (CACHE / f"{part}__{group}.npy").exists()


# ----------------------------------------------------------------------------- 1. выборка
def prepare(args) -> None:
    d = MM / "train"
    day = msk_day(np.load(d / "feed_ts.npy"))
    ud, cnt = np.unique(day, return_counts=True)
    main = ud[cnt > 1000]
    assert len(main) == 12, main
    rank_days, early_days, late_days = main[-3:], main[:8], main[-8:]
    rng = np.random.default_rng(args.seed)
    in_rank = np.isin(day, rank_days)
    if PRANDOM.exists():
        pr = np.load(PRANDOM)
        assert len(pr) == len(day)
        hold_pool = np.flatnonzero(in_rank & (pr >= 0.9))
    else:  # сборка с нуля: детектора «случайных» лент нет — hold = случайные ленты тех же дней
        hold_pool = np.flatnonzero(in_rank)
        log("PRANDOM missing: hold = random feeds of rank days")
    hold = np.sort(rng.permutation(hold_pool)[: args.n_hold])
    is_hold = np.zeros(len(day), bool)
    is_hold[hold] = True
    rest = rng.permutation(np.flatnonzero(in_rank & ~is_hold))
    rank = np.sort(rest[: args.n_rank])
    pool = np.sort(rest[args.n_rank: args.n_rank + args.n_pool])
    np.savez(CACHE / "sample.npz", rank=rank, hold=hold, pool=pool, rank_days=rank_days, early_days=early_days,
             late_days=late_days, main_days=main)
    log(f"sample: rank={len(rank):,} hold={len(hold):,} pool={len(pool):,} | rank_days={rank_days.tolist()} "
        f"early={early_days.tolist()} late={late_days.tolist()}")


def get_parts() -> Dict[str, Part]:
    s = np.load(CACHE / "sample.npz")
    return {"train": Part("train", "train", s["rank"]), "hold": Part("hold", "train", s["hold"]),
            "val": Part("val", "val"), "test": Part("test", "test")}


def load_emb(split: str):
    emb = np.load(MM / split / "item_emb_fp16.npy")
    valid = np.load(MM / split / "item_emb_valid.npy")
    return emb, valid


# ----------------------------------------------------------------------------- 2. база v2
def base_ab(part: Part, emb: np.ndarray, valid: np.ndarray) -> np.ndarray:
    from src.tD_gbdt_full import features as F
    lut = F.get_fp16_lut()
    nab = F.N_GROUP_A + F.N_GROUP_B
    out = np.empty((part.n_rows, nab), np.float32)
    ip = part.indptr
    a = (ip, part.hindptr, part.user, part.cand("cand_item_id"), part.cand("cand_cat_id"), part.cand("cand_f1_f5"),
         part.cand("cand_emb_idx"), part.hist("hist_item_id"), part.hist("hist_cat_id"), part.hist("hist_event_type"),
         part.hist("hist_emb_idx"), emb.view(np.uint16), valid, True, part.feedarr("user_emb_fp16").view(np.uint16), lut)
    step = 20000
    with F._single_thread_blas():
        for f0 in range(0, part.n_feeds, step):
            f1 = min(part.n_feeds, f0 + step)
            r0, r1 = int(ip[f0]), int(ip[f1])
            blk = np.empty((r1 - r0, F.N_FEATURES), np.float32)
            F._compute_group_ab_chunk_nb(f0, f1, *a, blk)
            out[r0:r1] = blk[:, :nab]
    return out


def ensure_exposure():
    from src.tD_gbdt_full.exposure import ExposureModel
    f = ROOT / "tD" / "exposure_model.npz"
    if not f.exists():
        d = MM / "train"
        em = ExposureModel.fit(feed_indptr=np.load(d / "feed_indptr.npy"), cand_pos=np.load(d / "cand_pos.npy", mmap_mode="r"),
                               cand_target=np.load(d / "cand_target.npy", mmap_mode="r"))
        em.save(f)
        log("exposure model fitted")
    return ExposureModel.load(f)


def stage_base(parts: Dict[str, Part], embs) -> None:
    from src.tD_gbdt_full import features as F
    from src.tD_gbdt_full.exposure import ExposureModel
    for nm, p in parts.items():
        if not have(nm, "v2_B"):
            emb, valid = embs[p.split]
            x = base_ab(p, emb, valid)
            put(nm, "v2_A", x[:, : F.N_GROUP_A], list(F.GROUP_A_NAMES))
            put(nm, "v2_B", x[:, F.N_GROUP_A:], list(F.GROUP_B_NAMES))
            log(f"base A+B {nm}: {x.shape}")
        if not have(nm, "v2_fresh"):
            names = json.load(open(ROOT / "tA" / "manifest.json"))["feature_names"]
            put(nm, "v2_fresh", p.rowfile(ROOT / "tA" / f"fresh_lf_{p.split}.npy"), names)
            log(f"fresh_lf {nm}")
        if not (CACHE / f"{nm}__y.npy").exists():
            np.save(CACHE / f"{nm}__indptr.npy", p.indptr)
            np.save(CACHE / f"{nm}__feeds.npy", p.feeds)
            if p.split != "test":
                np.save(CACHE / f"{nm}__y.npy", np.asarray(p.target, np.int8))
            if p.split == "train":
                em = ensure_exposure()
                np.save(CACHE / f"{nm}__margin.npy", em.compute_init_score(p.indptr, p.cand("cand_pos")))


def stage_group_c(parts: Dict[str, Part]) -> None:
    from src.tD_gbdt_full import features as F
    if all(have(nm, "v2_C") for nm in parts):
        return
    full = SHARED / "grpC_train.npy"
    if not (SHARED / "grpC.ok").exists():
        tr_c, state = F.compute_train_group_c_causal(MM / "train", out_c_path=full, verbose=True)
        del tr_c
        for s in ("val", "test"):
            np.save(SHARED / f"grpC_{s}.npy", F.query_split_group_c(MM / s, state))
        del state
        gc.collect()
        (SHARED / "grpC.ok").write_text("ok")
    tr_c = np.load(full, mmap_mode="r")
    for nm, p in parts.items():
        x = np.asarray(tr_c[p.rows_idx]) if p.split == "train" else np.load(SHARED / f"grpC_{p.split}.npy")
        put(nm, "v2_C", x, list(F.GROUP_C_NAMES))
    log("group C done")


# ----------------------------------------------------------------------------- 3. ранее собранные сигналы (x9, 70 колонок)
def old_groups(names: List[str]) -> Dict[str, List[int]]:
    g: Dict[str, List[int]] = {"old_a3": [], "old_elsa": [], "old_recon": [], "old_posclone": [], "old_cv": [],
                               "old_hist": [], "old_ctx_nd": [], "old_ctx_comp": [], "old_pre2": [], "old_xp": []}
    for i, n in enumerate(names):
        if n.startswith("a3:"):
            g["old_a3"].append(i)
        elif n.startswith("elsa_"):
            g["old_elsa"].append(i)
        elif n in ("cand_missing", "cand_is_recon"):
            g["old_recon"].append(i)
        elif n == "pos_clone":
            g["old_posclone"].append(i)
        elif n.startswith("cache:seq_cv"):
            g["old_cv"].append(i)
        elif n.startswith("cache:it_hist"):
            g["old_hist"].append(i)
        elif n.startswith("cache:ctx_nd"):
            g["old_ctx_nd"].append(i)
        elif n.startswith("cache:ctx_hn") or n.startswith("cache:ctx_hs"):
            g["old_ctx_comp"].append(i)
        elif n.startswith("cache:pre2"):
            g["old_pre2"].append(i)
        elif n == "cache:xp_imp_c50":
            g["old_xp"].append(i)
        else:
            raise ValueError(f"unknown x9 column {n}")
    assert sum(len(v) for v in g.values()) == len(names)
    return g


def _put_old(tag: str, x: np.ndarray, names: List[str], indptr: np.ndarray) -> None:
    for grp, idx in old_groups(names).items():
        sub = x[:, idx].astype(np.float32)
        nm = [names[i].replace("cache:", "").replace("a3:", "") for i in idx]
        if grp == "old_posclone":
            z = feed_z(sub[:, 0], indptr)
            sub = np.column_stack([sub[:, 0], z])
            nm = ["pos_clone", "pos_clone_feed_z"]
        put(tag, grp, sub, ["old:" + n for n in nm])


def stage_old(parts: Dict[str, Part]) -> None:
    if not (OLD_X9 / "train_x9.json").exists():
        log("old x9 absent: skip")
        return
    names = json.load(open(OLD_X9 / "train_x9.json"))["names"]
    for nm, p in parts.items():
        if have(nm, "old_xp"):
            continue
        x = p.rowfile(OLD_X9 / f"{p.split}_x9.npy")
        assert x.shape == (p.n_rows, len(names)), (x.shape, p.n_rows)
        if nm == "val":  # контроль выравнивания: xp_imp_c50 == log1p(min(число показов в train, 50))
            ci = np.load(OLD_PREP / "train" / "c_item_id.npy")
            cnt = np.bincount(ci, minlength=int(max(ci.max(), p.item.max())) + 2)
            ref = np.log1p(np.minimum(cnt[p.item], 50))
            col = np.nan_to_num(x[:, names.index("cache:xp_imp_c50")].astype(np.float64))
            c = float(np.corrcoef(col, ref)[0, 1])
            log(f"x9 alignment check (val): corr={c:.5f}")
            assert c > 0.999, "x9 не выровнен со строками v2"
            del ci, cnt
        _put_old(nm, x, names, p.indptr)
        log(f"old x9 {nm}: {x.shape}")
    w2 = OLD_X9 / "w2_x9.npy"
    if w2.exists() and not have("val_stale", "old_xp"):
        p = parts["val"]
        x = np.load(w2)
        w2n = json.load(open(OLD_X9 / "w2_x9.json")).get("names") if (OLD_X9 / "w2_x9.json").exists() else None
        if x.shape == (p.n_rows, len(names)) and w2n == names:
            _put_old("val_stale", x, names, p.indptr)
            log("old x9 stale view (w2) saved")
        else:
            log(f"w2 view skipped: shape {x.shape}")


# ----------------------------------------------------------------------------- 4. новые семейства
def fam_local18(parts: Dict[str, Part], embs) -> None:
    # грузим файл модуля напрямую, минуя инициализацию пакета
    # (обычным модулем верхнего уровня, иначе numba не может перечитать свой кэш компиляции)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "w2_overlay"))
    import local_f1f2s2 as mod
    LOCAL_F1F2S2_NAMES, compute_local_f1f2s2_arrays = mod.LOCAL_F1F2S2_NAMES, mod.compute_local_f1f2s2_arrays
    for nm, p in parts.items():
        if have(nm, "new_local18"):
            continue
        emb, valid = embs[p.split]
        x = compute_local_f1f2s2_arrays(p.indptr, p.hindptr, p.cand("cand_cat_id"), p.cand("cand_emb_idx"),
                                        p.hist("hist_event_type"), p.hist("hist_emb_idx"), emb,
                                        p.feedarr("user_emb_fp16"), valid, chunk_feeds=20000)
        put(nm, "new_local18", x, ["l18:" + n for n in LOCAL_F1F2S2_NAMES])
        log(f"local18 {nm}")


def prev_feed_global():
    """Для каждой ленты всех сплитов — индекс предыдущей ленты того же пользователя (ts строго меньше), иначе -1."""
    uid, ts, U, off = [], [], [], {}
    n0 = 0
    for s in ("train", "val", "test"):
        u = np.load(MM / s / "user_id.npy")
        off[s] = n0
        n0 += len(u)
        uid.append(u)
        ts.append(np.load(MM / s / "feed_ts.npy"))
        U.append(np.load(MM / s / "user_emb_fp16.npy"))
    uid, ts, U = np.concatenate(uid), np.concatenate(ts), np.concatenate(U)
    n = len(uid)
    o = np.lexsort((ts, uid))
    us, tss = uid[o], ts[o]
    newrun = np.ones(n, bool)
    newrun[1:] = (us[1:] != us[:-1]) | (tss[1:] != tss[:-1])
    rs = np.flatnonzero(newrun)[np.cumsum(newrun) - 1]
    ps = rs - 1
    ok = (ps >= 0) & (us > 0)
    ok[ok] &= us[ps[ok]] == us[ok]
    prev = np.full(n, -1, np.int64)
    prev[o[ok]] = o[ps[ok]]
    return prev, ts, U, off


def fam_userprev(parts: Dict[str, Part], embs) -> None:
    if all(have(nm, "new_userprev") for nm in parts):
        return
    prev, ts, U, off = prev_feed_global()
    for nm, p in parts.items():
        if have(nm, "new_userprev"):
            continue
        emb, valid = embs[p.split]
        g = off[p.split] + p.feeds
        pv = prev[g]
        has = pv >= 0
        Uf = U[g].astype(np.float32)
        Uf /= np.linalg.norm(Uf, axis=1, keepdims=True) + 1e-9
        Up = np.zeros_like(Uf)
        Up[has] = U[pv[has]].astype(np.float32)
        Up[has] /= np.linalg.norm(Up[has], axis=1, keepdims=True) + 1e-9
        D = Uf - Up
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-9
        gap = np.full(p.n_feeds, np.nan, np.float32)
        gap[has] = np.log1p((ts[g][has] - ts[pv[has]]) / 3600.0)
        ce = p.cand("cand_emb_idx")
        out = np.full((p.n_rows, 5), np.nan, np.float32)
        step = 2_000_000
        for a in range(0, p.n_rows, step):
            b = min(p.n_rows, a + step)
            e = ce[a:b]
            okr = (e >= 0) & valid[np.maximum(e, 0)]
            C = np.zeros((b - a, 128), np.float32)
            C[okr] = emb[e[okr]].astype(np.float32)
            rf = p.row_feed[a:b]
            hp = has[rf]
            cu = np.einsum("ij,ij->i", C, Uf[rf])
            cp = np.einsum("ij,ij->i", C, Up[rf])
            cd = np.einsum("ij,ij->i", C, D[rf])
            out[a:b, 0] = np.where(hp, cp, np.nan)
            out[a:b, 1] = np.where(hp, cu - cp, np.nan)
            out[a:b, 2] = np.where(hp, cd, np.nan)
            out[a:b, 3] = gap[rf]
        out[:, 4] = feed_z(out[:, 0], p.indptr)
        put(nm, "new_userprev", out, ["up:cos_prev", "up:cos_now_minus_prev", "up:cos_shift", "up:log_gap_h", "up:cos_prev_z"])
        log(f"userprev {nm}: has_prev={has.mean():.3f}")


# --- кластеры эмбеддингов (семантические коды) -----------------------------------------------------------
def kmeans_fit(x: np.ndarray, k: int, iters: int, seed: int):
    import torch
    dev = "cuda"
    g = torch.Generator().manual_seed(seed)
    X = torch.from_numpy(x).to(dev)
    n = X.shape[0]
    C = X[torch.randperm(n, generator=g)[:k].to(dev)].float().clone()
    chunk = max(4096, min(65536, int(2 ** 31 // (k * 4))))
    for it in range(iters):
        sums = torch.zeros(k, X.shape[1], device=dev)
        cnts = torch.zeros(k, device=dev)
        for a in range(0, n, chunk):
            xc = X[a:a + chunk].float()
            idx = (xc @ C.T).argmax(1)
            sums.index_add_(0, idx, xc)
            cnts.index_add_(0, idx, torch.ones(len(idx), device=dev))
        empty = cnts == 0
        C = torch.nn.functional.normalize(sums / cnts.clamp(min=1)[:, None], dim=1)
        ne = int(empty.sum())
        if ne:
            C[empty] = X[torch.randint(0, n, (ne,), generator=g).to(dev)].float()
    return C


def kmeans_assign(table: np.ndarray, valid: np.ndarray, C) -> np.ndarray:
    import torch
    k = C.shape[0]
    out = np.full(len(table), k, np.int32)
    chunk = max(4096, min(131072, int(2 ** 31 // (k * 2))))
    Ch = C.half()
    for a in range(0, len(table), chunk):
        xc = torch.from_numpy(np.ascontiguousarray(table[a:a + chunk])).to("cuda")
        out[a:a + chunk] = (xc @ Ch.T).argmax(1).cpu().numpy()
    out[~valid] = k
    return out


def stage_clusters(embs, ks=(1024, 16384), seed: int = 0) -> None:
    if all((SHARED / f"cl_{s}_{k}.npy").exists() for s in ("train", "val", "test") for k in ks):
        return
    import torch
    emb, valid = embs["train"]
    rng = np.random.default_rng(seed)
    cand = rng.choice(len(emb), size=4_000_000, replace=False)
    cand = np.sort(cand[valid[cand]])[:3_000_000]
    xs = np.ascontiguousarray(emb[cand])
    for k in ks:
        C = kmeans_fit(xs, k, iters=12, seed=seed)
        for s in ("test", "val", "train"):
            e, v = embs[s]
            cl = kmeans_assign(e, v, C)
            np.save(SHARED / f"cl_{s}_{k}.npy", cl)
        log(f"kmeans k={k} done; train cluster sizes: median={int(np.median(np.bincount(cl[cl < k], minlength=k)))}")
        del C
        torch.cuda.empty_cache()


class TrainFull:
    """Полные массивы train для лаговых статистик (в RAM)."""

    def __init__(self):
        d = MM / "train"
        self.ip = np.load(d / "feed_indptr.npy")
        self.hp = np.load(d / "hist_indptr.npy")
        self.lens = np.diff(self.ip)
        self.day = msk_day(np.load(d / "feed_ts.npy")).astype(np.int16)
        self.item = np.load(d / "cand_item_id.npy").astype(np.int32)
        self.pos = np.load(d / "cand_pos.npy")
        self.target = np.load(d / "cand_target.npy")
        self.emb_idx = np.load(d / "cand_emb_idx.npy")
        self.row_day = np.repeat(self.day, self.lens)
        maxpos = np.maximum.reduceat(self.pos, self.ip[:-1]).astype(np.float32)
        self.pos_pct = (self.pos / (np.repeat(maxpos, self.lens) + 1.0)).astype(np.float32)
        from src.tD_gbdt_full.exposure import ExposureModel
        self.e_hat = ensure_exposure().predict_e_hat(self.ip, self.pos)
        self.h_item = np.load(d / "hist_item_id.npy").astype(np.int32)
        self.h_type = np.load(d / "hist_event_type.npy")
        self.h_emb = np.load(d / "hist_emb_idx.npy")
        self.hrow_day = np.repeat(self.day, np.diff(self.hp))
        self.ni = int(max(self.item.max(), self.h_item.max())) + 2
        log(f"TrainFull loaded: rows={len(self.item):,} hist={len(self.h_item):,} NI={self.ni:,}")

    def tables(self, days: np.ndarray, key_c: np.ndarray, key_h: np.ndarray, size: int) -> Dict[str, np.ndarray]:
        m = np.isin(self.row_day, days)
        k = key_c[m]
        T = {"n_feeds": float(np.isin(self.day, days).sum())}
        T["n_imp"] = np.bincount(k, minlength=size).astype(np.float32)
        T["sum_e"] = np.bincount(k, weights=self.e_hat[m], minlength=size).astype(np.float32)
        T["clk"] = np.bincount(k, weights=self.target[m], minlength=size).astype(np.float32)
        T["sum_pp"] = np.bincount(k, weights=self.pos_pct[m], minlength=size).astype(np.float32)
        T["top10"] = np.bincount(k, weights=(self.pos[m] < 10), minlength=size).astype(np.float32)
        del k, m
        hm = np.isin(self.hrow_day, days)
        kh = key_h[hm]
        T["h_all"] = np.bincount(kh, minlength=size).astype(np.float32)
        T["h_et1"] = np.bincount(kh[self.h_type[hm] == 1], minlength=size).astype(np.float32)
        T["mu"] = float(T["clk"].sum() / max(T["sum_e"].sum(), 1e-9))
        return T


def table_feats(T: Dict[str, np.ndarray], key: np.ndarray, okkey: np.ndarray, indptr: np.ndarray, pfx: str,
                with_z: bool, alpha: float = 5.0):
    k = np.where(okkey, key, 0)
    n = T["n_imp"][k] * okkey
    warm = n > 0
    nn = np.maximum(n, 1.0)
    h = T["h_all"][k] * okkey
    cols, names = [], []

    def add(nm, v):
        cols.append(np.asarray(v, np.float32))
        names.append(pfx + nm)

    add("log_imp", np.log1p(n / T["n_feeds"] * 1e5))
    add("pos_pct", np.where(warm, T["sum_pp"][k] / nn, np.nan))
    add("top10", np.where(warm, T["top10"][k] / nn, np.nan))
    coec = np.where(warm, (T["clk"][k] + alpha * T["mu"]) / (T["sum_e"][k] + alpha), np.nan)
    add("coec", coec)
    add("log_e", np.log1p(T["sum_e"][k] * okkey))
    add("log_clk", np.log1p(T["clk"][k] * okkey))
    lh = np.log1p(h / T["n_feeds"] * 1e5)
    add("log_hist", lh)
    add("hist_strong", np.where(h > 0, 1.0 - T["h_et1"][k] / np.maximum(h, 1.0), np.nan))
    if with_z:
        add("coec_z", feed_z(coec, indptr))
        add("pos_pct_z", feed_z(cols[1], indptr))
        add("log_hist_z", feed_z(lh, indptr))
    return np.column_stack(cols), names


def fam_lagged(parts: Dict[str, Part], ks=(1024, 16384)) -> None:
    """itemlag: лаговые статистики по объявлению; cluster: те же статистики по кластеру эмбеддинга."""
    if all(have(nm, "new_cluster") for nm in list(parts) + ["val_stale"]):
        return
    s = np.load(CACHE / "sample.npz")
    tf = TrainFull()
    cl_tr = {k: np.load(SHARED / f"cl_train_{k}.npy") for k in ks}
    views = {"early": s["early_days"], "late": s["late_days"]}
    use = {"train": "early", "hold": "early", "val_stale": "early", "val": "late", "test": "late"}
    for view, days in views.items():
        todo = [t for t, v in use.items() if v == view and not have(t, "new_cluster")]
        if not todo:
            continue
        T_item = tf.tables(days, tf.item, tf.h_item, tf.ni)
        log(f"item tables [{view}] built: feeds={T_item['n_feeds']:.0f} mu={T_item['mu']:.4f}")
        T_cl = {}
        for k in ks:
            kc = cl_tr[k][np.maximum(tf.emb_idx, 0)]
            kc[tf.emb_idx < 0] = k
            kh = cl_tr[k][np.maximum(tf.h_emb, 0)]
            kh[tf.h_emb < 0] = k
            T_cl[k] = tf.tables(days, kc, kh, k + 1)
            del kc, kh
        log(f"cluster tables [{view}] built")
        for tag in todo:
            p = parts["val" if tag == "val_stale" else tag]
            it = p.item
            x, names = table_feats(T_item, np.minimum(it, tf.ni - 1), it < tf.ni, p.indptr, "il:", True)
            put(tag, "new_itemlag", x, names)
            xs, ns = [], []
            for k in ks:
                cl = np.load(SHARED / f"cl_{p.split}_{k}.npy")
                e = p.cand("cand_emb_idx")
                key = np.where(e >= 0, cl[np.maximum(e, 0)], k)
                xk, nk = table_feats(T_cl[k], key, key < k, p.indptr, f"cl{k}:", k == ks[-1])
                keep = [i for i, n_ in enumerate(nk) if not n_.endswith(("log_e", "log_clk", "top10"))]
                xs.append(xk[:, keep])
                ns += [nk[i] for i in keep]
            put(tag, "new_cluster", np.column_stack(xs), ns)
            log(f"itemlag+cluster {tag}: warm_share={np.mean(~np.isnan(x[:, 1])):.3f}")
        del T_item, T_cl
        gc.collect()
    del tf
    gc.collect()


def fam_freshpool(parts: Dict[str, Part]) -> None:
    """Некаузальный пул окна: сколько других пользователей пула видели объявление кандидатом / держат его в истории."""
    s = np.load(CACHE / "sample.npz")
    pools = {"train": None, "hold": None, "val": parts["val"], "test": parts["test"]}
    tr_pool = None
    for nm, p in parts.items():
        if have(nm, "new_freshpool"):
            continue
        pool = pools[nm]
        if pool is None:
            if tr_pool is None:
                tr_pool = Part("pool", "train", s["pool"])
            pool = tr_pool
        B = np.int64(1) << 33

        def ukey(pp: Part) -> np.ndarray:
            return np.where(pp.user > 0, pp.user, (np.int64(1) << 32) + pp.feeds).astype(np.int64)

        pu = ukey(pool)
        hrow = np.repeat(np.arange(pool.n_feeds), np.diff(pool.hindptr))
        het = pool.hist("hist_event_type")
        src = {"cand": (pool.item.astype(np.int64), pu[pool.row_feed]),
               "hist": (pool.hist("hist_item_id").astype(np.int64), pu[hrow])}
        src["hist_et1"] = (src["hist"][0][het == 1], src["hist"][1][het == 1])
        src["hist_et2p"] = (src["hist"][0][het != 1], src["hist"][1][het != 1])
        own = ukey(p)[p.row_feed]
        it = p.item.astype(np.int64)
        cols, names = [], []
        for key, (items, users) in src.items():
            pairs = np.unique(items * B + users)
            ui, uc = np.unique(pairs // B, return_counts=True)
            pos = np.clip(np.searchsorted(ui, it), 0, len(ui) - 1)
            cnt = np.where(ui[pos] == it, uc[pos], 0).astype(np.float64)
            q = it * B + own
            pp = np.clip(np.searchsorted(pairs, q), 0, len(pairs) - 1)
            cnt -= (pairs[pp] == q)
            cols.append(np.log1p(np.maximum(cnt, 0) / pool.n_feeds * 1e4).astype(np.float32))
            names.append("fp:" + key)
        cols.append(feed_z(cols[1], p.indptr))
        names.append("fp:hist_z")
        put(nm, "new_freshpool", np.column_stack(cols), names)
        log(f"freshpool {nm}: pool_feeds={pool.n_feeds} nonzero_hist={np.mean(cols[1] > 0):.3f}")


def fam_misc(parts: Dict[str, Part]) -> None:
    """new_domain: вероятность «случайной» ленты (train) / 1.0 (val, test), только для лент от 50 кандидатов.
    rec_pos: позиция показа как обучающий признак (на val/test — константы середины списка): рецепт дебайсинга."""
    pr = np.load(PRANDOM) if PRANDOM.exists() else None
    for nm, p in parts.items():
        if have(nm, "rec_pos"):
            continue
        long_feed = (p.lens >= 50)[p.row_feed]
        if p.split == "train" and pr is None:
            dom = np.full(p.n_rows, np.nan, np.float32)
        elif p.split == "train":
            dom = pr[p.feeds][p.row_feed].astype(np.float32)
        else:
            dom = np.ones(p.n_rows, np.float32)
        dom = np.where(long_feed, dom, np.nan)
        put(nm, "new_domain", dom[:, None], ["dom:p_random"])
        if nm == "train":
            pos = p.cand("cand_pos").astype(np.float32)
            mx = np.maximum.reduceat(pos, p.indptr[:-1])
            rec = np.column_stack([pos, np.repeat(mx, p.lens) - pos])
        else:
            rec = np.column_stack([np.full(p.n_rows, 20.0, np.float32), np.full(p.n_rows, 50.0, np.float32)])
        put(nm, "rec_pos", rec, ["rec:pos", "rec:pos_from_end"])
        # плацебо: 8 колонок шума — проверка ложных срабатываний стенда (ожидаемый прирост 0)
        rng = np.random.default_rng(abs(hash(nm)) % (2 ** 32))
        put(nm, "placebo_noise", rng.standard_normal((p.n_rows, 8)).astype(np.float32), [f"noise:{i}" for i in range(8)])
        log(f"misc {nm}")


def fam_luo(parts: Dict[str, Part]) -> None:
    """Пересборка старых it_hist_*_luo: число пользователей (все сплиты), у которых объявление есть в истории,
    без своего пользователя; всего и по типам событий 1..4. Некаузально (как у прежнего кода)."""
    if all(have(nm, "re_luo") for nm in parts):
        return
    B = np.int64(1) << 33
    keys = {e: [] for e in ("all", 1, 2, 3, 4)}
    for s_ in ("train", "val", "test"):
        d = MM / s_
        hp = np.load(d / "hist_indptr.npy")
        u = np.load(d / "user_id.npy").astype(np.int64)
        fid = np.arange(len(u), dtype=np.int64) + {"train": 0, "val": 10 ** 8, "test": 2 * 10 ** 8}[s_]
        uk = np.where(u > 0, u, (np.int64(1) << 32) + fid)
        hu = np.repeat(uk, np.diff(hp))
        hi = np.load(d / "hist_item_id.npy").astype(np.int64)
        he = np.load(d / "hist_event_type.npy")
        keys["all"].append(np.unique(hi * B + hu))
        for e in (1, 2, 3, 4):
            m = he == e
            keys[e].append(np.unique(hi[m] * B + hu[m]))
        log(f"luo keys {s_}")
    tabs = {}
    for e, ks in keys.items():
        k = np.unique(np.concatenate(ks))
        ui, uc = np.unique(k // B, return_counts=True)
        tabs[e] = (k, ui, uc)
    del keys
    for nm, p in parts.items():
        it = p.item.astype(np.int64)
        offs = {"train": 0, "val": 10 ** 8, "test": 2 * 10 ** 8}[p.split]
        uk = np.where(p.user > 0, p.user, (np.int64(1) << 32) + p.feeds + offs)[p.row_feed]
        cols = []
        for e, (k, ui, uc) in tabs.items():
            pos = np.clip(np.searchsorted(ui, it), 0, len(ui) - 1)
            c = np.where(ui[pos] == it, uc[pos], 0).astype(np.float64)
            q = it * B + uk
            pp = np.clip(np.searchsorted(k, q), 0, len(k) - 1)
            c -= (k[pp] == q)
            cols.append(np.log1p(np.maximum(c, 0)).astype(np.float32))
        cols.append(feed_z(cols[0], p.indptr))
        put(nm, "re_luo", np.column_stack(cols), ["luo:all", "luo:et1", "luo:et2", "luo:et3", "luo:et4", "luo:all_z"])
        log(f"luo {nm}")


def fam_gpu_hist(parts: Dict[str, Part], embs) -> None:
    """re_srctype: максимум косинуса кандидата к событиям истории по источникам (0..3, 4+) и типам (1..5),
    к последним 3/10 событиям-«сильным» (тип != 1); re_comp: конкуренция кандидатов за последние 32/128 событий."""
    import torch
    dev = "cuda"
    for nm, p in parts.items():
        if have(nm, "re_comp"):
            continue
        emb, valid = embs[p.split]
        E = torch.from_numpy(np.ascontiguousarray(emb)).to(dev)
        V = torch.from_numpy(valid).to(dev)
        ce = torch.from_numpy(p.cand("cand_emb_idx").astype(np.int64)).to(dev)
        he = torch.from_numpy(p.hist("hist_emb_idx").astype(np.int64)).to(dev)
        hs = torch.from_numpy(np.minimum(p.hist("hist_source").astype(np.int64), 4)).to(dev)
        ht = torch.from_numpy(p.hist("hist_event_type").astype(np.int64)).to(dev)
        ip = torch.from_numpy(p.indptr).to(dev)
        hp = torch.from_numpy(p.hindptr).to(dev)
        n_src, n_typ = 5, 5
        out1 = np.full((p.n_rows, n_src + n_typ + 2), np.nan, np.float32)
        out2 = np.full((p.n_rows, 6), np.nan, np.float32)
        cvalid = (ce >= 0)
        cvalid &= V[ce.clamp(min=0)]
        hvalid = (he >= 0)
        hvalid &= V[he.clamp(min=0)]
        for f in range(p.n_feeds):
            c0, c1 = int(p.indptr[f]), int(p.indptr[f + 1])
            h0, h1 = int(p.hindptr[f]), int(p.hindptr[f + 1])
            hm = hvalid[h0:h1]
            if h1 == h0 or not bool(hm.any()):
                continue
            C = E[ce[c0:c1].clamp(min=0)].float() * cvalid[c0:c1, None]
            Hi = torch.nonzero(hm).squeeze(1)  # позиции в истории (0 = новейшее)
            H = E[he[h0:h1][Hi]].float()
            S = C @ H.T  # M x h
            src = hs[h0:h1][Hi]
            typ = ht[h0:h1][Hi]
            cols = []
            for k in range(n_src):
                m = src == k
                cols.append(S[:, m].max(1).values if bool(m.any()) else torch.full((c1 - c0,), float("nan"), device=dev))
            for k in range(1, n_typ + 1):
                m = typ == k if k < n_typ else typ >= k
                cols.append(S[:, m].max(1).values if bool(m.any()) else torch.full((c1 - c0,), float("nan"), device=dev))
            strong = typ != 1
            si = torch.nonzero(strong).squeeze(1)
            for L in (3, 10):
                sel = si[:L]
                cols.append(S[:, sel].max(1).values if len(sel) else torch.full((c1 - c0,), float("nan"), device=dev))
            out1[c0:c1] = torch.stack(cols, 1).cpu().numpy()
            res = []
            for L in (32, 128):
                Sl = S[:, :L]  # первые L валидных = самые свежие
                att = torch.softmax(Sl / 0.05, dim=0)  # распределение каждого события по кандидатам
                mass = att.sum(1) / Sl.shape[1]
                win = torch.zeros(c1 - c0, device=dev)
                win.index_add_(0, Sl.argmax(0), torch.ones(Sl.shape[1], device=dev))
                win = win / Sl.shape[1]
                top2 = Sl.topk(min(2, c1 - c0), dim=0).values
                margin = torch.zeros(c1 - c0, device=dev)
                if top2.shape[0] > 1:
                    margin.index_add_(0, Sl.argmax(0), top2[0] - top2[1])
                res += [mass, win, margin]
            out2[c0:c1] = torch.stack(res, 1).cpu().numpy()
            if f % 50000 == 0 and f:
                log(f"  gpu_hist {nm}: {f}/{p.n_feeds}")
        put(nm, "re_srctype", out1, [f"src:max_s{k}" for k in range(4)] + ["src:max_s4p"] +
            [f"typ:max_t{k}" for k in range(1, 5)] + ["typ:max_t5p", "str:max_L3", "str:max_L10"])
        put(nm, "re_comp", out2, ["comp:mass32", "comp:win32", "comp:margin32", "comp:mass128", "comp:win128", "comp:margin128"])
        del E, V
        torch.cuda.empty_cache()
        log(f"gpu_hist {nm}")


def fam_posclone(parts: Dict[str, Part], seed: int = 0) -> None:
    """re_posclone: LightGBM предсказывает долю позиции показа в train (OOF по пользователям) по признакам
    кандидата и ленты (A + B + local18); для hold / val / test — модель на всём train-срезе."""
    if all(have(nm, "re_posclone") for nm in parts):
        return
    import lightgbm as lgb
    groups = ["v2_A", "v2_B", "new_local18"]
    def X_of(nm):
        return np.column_stack([np.load(CACHE / f"{nm}__{g}.npy") for g in groups]).astype(np.float32)
    tr = parts["train"]
    pos = tr.cand("cand_pos").astype(np.float32)
    mx = np.maximum.reduceat(pos, tr.indptr[:-1])
    y = -np.log1p(pos) - 0.3 * pos / (np.repeat(mx, tr.lens) + 1)
    X = X_of("train")
    fold = (tr.user * 2654435761 % 2 ** 32 % 5) if True else None
    fold = np.where(tr.user > 0, fold, tr.feeds % 5)[tr.row_feed]
    prm = dict(objective="regression", learning_rate=0.08, num_leaves=127, min_data_in_leaf=500, feature_fraction=0.8,
               bagging_fraction=0.7, bagging_freq=1, verbose=-1, num_threads=16, seed=seed)
    oof = np.zeros(len(y), np.float32)
    for k in range(5):
        m = fold != k
        b = lgb.train(prm, lgb.Dataset(X[m], y[m]), 300)
        oof[~m] = b.predict(X[~m])
        log(f"  posclone fold {k}")
    full = lgb.train(prm, lgb.Dataset(X, y), 300)
    for nm, p in parts.items():
        pr = oof if nm == "train" else full.predict(X_of(nm)).astype(np.float32)
        put(nm, "re_posclone", np.column_stack([pr, feed_z(pr, p.indptr)]), ["pc:raw", "pc:feed_z"])
    log(f"posclone done; oof corr={np.corrcoef(oof, y)[0, 1]:.3f}")


def fam_encoder(parts: Dict[str, Part], ckpt: Path = None) -> None:
    """re_encoder: HSTU, предобученный на историях лент 6–13.09 (без утечки), предсказывает вектор
    следующего объявления; признаки — косинус кандидата к предсказанию по последней позиции и по среднему
    последних трёх, их z внутри ленты, и логит с обученным масштабом."""
    import torch
    import torch.nn.functional as Fnn
    from torch.utils.data import DataLoader
    from src.tE_pretrain.dataset import HistoryPretrainDataset, collate_history_batch
    from src.tE_pretrain.encoders import build_history_encoder
    ckpt = ckpt or (ROOT / "tE_early" / "pretrained_hist_hstu_full.pt")
    if not ckpt.exists():
        log(f"encoder checkpoint missing: {ckpt} — skip")
        return
    if all(have(nm, "re_encoder") for nm in parts):
        return
    sd = torch.load(ckpt, map_location="cpu")
    enc = build_history_encoder("hstu", dropout=0.0)
    enc.load_state_dict({k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}, strict=True)
    head = torch.nn.Sequential(torch.nn.Linear(enc.d_model, enc.d_model), torch.nn.GELU(), torch.nn.Linear(enc.d_model, 128))
    head.load_state_dict({k[len("emb_head."):]: v for k, v in sd.items() if k.startswith("emb_head.")}, strict=True)
    scale = float(torch.exp(sd["logit_scale"].clamp(0, 4.6052)))
    dev = "cuda"
    enc, head = enc.to(dev).eval(), head.to(dev).eval()
    for nm, p in parts.items():
        if have(nm, "re_encoder"):
            continue
        hl = np.minimum(np.diff(p.hindptr), 256).astype(np.int16)
        ds = HistoryPretrainDataset(MM, [p.split], np.zeros(p.n_feeds, np.uint8), p.feeds.astype(np.int32), hl)
        dl = DataLoader(ds, batch_size=512, num_workers=8, collate_fn=collate_history_batch)
        Q1 = np.zeros((p.n_feeds, 128), np.float32)
        Q3 = np.zeros((p.n_feeds, 128), np.float32)
        ok = np.zeros(p.n_feeds, bool)
        i0 = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for b in dl:
                n = len(b["lengths"])
                L = b["lengths"].to(dev)
                bb = {k: v.to(dev) for k, v in b.items() if k != "lengths"}
                h = enc(bb["hist_emb"], bb["hist_emb_valid"], bb["hist_cat"], bb["hist_et"], bb["hist_src"],
                        bb["hist_age_pos"], bb["hist_valid"], causal=True)
                q = Fnn.normalize(head(h.float()).float(), dim=-1)
                ar = torch.arange(n, device=dev)
                last = (L - 1).clamp(min=0)
                q1 = q[ar, last]
                q3 = sum(q[ar, (L - 1 - j).clamp(min=0)] for j in range(3)) / 3.0
                Q1[i0:i0 + n] = q1.cpu().numpy()
                Q3[i0:i0 + n] = Fnn.normalize(q3, dim=-1).cpu().numpy()
                ok[i0:i0 + n] = (L > 0).cpu().numpy()
                i0 += n
        emb = np.load(MM / p.split / "item_emb_fp16.npy", mmap_mode="r")
        ce = p.cand("cand_emb_idx")
        out = np.full((p.n_rows, 5), np.nan, np.float32)
        step = 2_000_000
        for a in range(0, p.n_rows, step):
            bnd = min(p.n_rows, a + step)
            e = ce[a:bnd]
            C = np.zeros((bnd - a, 128), np.float32)
            m = e >= 0
            C[m] = np.asarray(emb[e[m]], np.float32)
            C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
            rf = p.row_feed[a:bnd]
            c1 = np.einsum("ij,ij->i", C, Q1[rf])
            c3 = np.einsum("ij,ij->i", C, Q3[rf])
            good = ok[rf] & m
            out[a:bnd, 0] = np.where(good, c1, np.nan)
            out[a:bnd, 1] = np.where(good, c3, np.nan)
            out[a:bnd, 4] = np.where(good, c1 * scale, np.nan)
        out[:, 2] = feed_z(out[:, 0], p.indptr)
        out[:, 3] = feed_z(out[:, 1], p.indptr)
        put(nm, "re_encoder", out, ["enc:cos_last", "enc:cos_last3", "enc:cos_last_z", "enc:cos_last3_z", "enc:logit"])
        log(f"encoder {nm}: coverage={np.mean(~np.isnan(out[:, 0])):.3f}")
    del enc, head
    torch.cuda.empty_cache()


def fam_covis(parts: Dict[str, Part], window: int = 5, last_k: int = 20) -> None:
    """re_covis: совместные просмотры. Корпус — последний снимок истории каждого пользователя по всем сплитам
    (анонимные ленты — каждая своим снимком). Пара (a, b) — объявления на расстоянии <= window. Для строки вклад
    снимка её собственного пользователя вычитается (иначе клик строки, попавший в его более поздний снимок,
    просочился бы в признак). Для кандидата c: взвешенная 1/(1+j) сумма и максимум co(h_j, c) по последним
    last_k событиям истории ленты и нормировка суммы на популярность c."""
    from numba import njit
    if all(have(nm, "re_covis") for nm in parts):
        return
    need_c = np.unique(np.concatenate([p.item for p in parts.values()]).astype(np.int64))
    need_h = []
    for p in parts.values():
        hi = p.hist("hist_item_id").astype(np.int64)
        pos_in = np.arange(len(hi)) - np.repeat(p.hindptr[:-1], np.diff(p.hindptr))
        need_h.append(hi[pos_in < last_k])
    need_h = np.unique(np.concatenate(need_h))
    NI = int(max(need_c.max(), need_h.max())) + 2
    isC = np.zeros(NI, np.bool_); isC[need_c] = True
    isH = np.zeros(NI, np.bool_); isH[need_h] = True

    @njit(cache=False)
    def _pairs(seq_ptr, items, isC, isH, NI, W, out):
        n = 0
        for s in range(len(seq_ptr) - 1):
            a0, a1 = seq_ptr[s], seq_ptr[s + 1]
            for i in range(a0, a1):
                x = items[i]
                if x < 0 or x >= NI or not isH[x]:
                    continue
                for j in range(max(a0, i - W), min(a1, i + W + 1)):
                    y = items[j]
                    if j == i or y < 0 or y >= NI or y == x or not isC[y]:
                        continue
                    if n < len(out):
                        out[n] = x * NI + y
                    n += 1
        return n

    # последний снимок пользователя по всем сплитам; анонимные ленты — каждая отдельно
    U, T, S, F = [], [], [], []
    for si, s_ in enumerate(("train", "val", "test")):
        u = np.load(MM / s_ / "user_id.npy").astype(np.int64)
        U.append(u); T.append(np.load(MM / s_ / "feed_ts.npy")); S.append(np.full(len(u), si, np.int8)); F.append(np.arange(len(u)))
    U, T, S, F = map(np.concatenate, (U, T, S, F))
    o = np.lexsort((-T, U))
    first = np.ones(len(o), bool)
    first[1:] = U[o][1:] != U[o][:-1]
    sel = o[first | (U[o] == 0)]
    own_key = {}  # (сплит, лента) снимка -> используется для вычитания
    latest = {}  # user -> (split, feed)
    for i in sel:
        if U[i] > 0:
            latest[int(U[i])] = (int(S[i]), int(F[i]))
    pop = np.zeros(NI, np.int64)
    keys = []
    seqs = {}
    for si, s_ in enumerate(("train", "val", "test")):
        d = MM / s_
        keep = np.sort(F[sel][S[sel] == si])
        hp = np.load(d / "hist_indptr.npy")
        st, ln = hp[keep], hp[keep + 1] - hp[keep]
        sp = np.concatenate([[0], np.cumsum(ln)]).astype(np.int64)
        idx = np.repeat(st - sp[:-1], ln) + np.arange(int(sp[-1]), dtype=np.int64)
        it = np.asarray(np.load(d / "hist_item_id.npy", mmap_mode="r")[idx]).astype(np.int64)
        okp = (it >= 0) & (it < NI)
        pop += np.bincount(it[okp], minlength=NI)[:NI]
        cnt = _pairs(sp, it, isC, isH, NI, window, np.empty(0, np.int64))
        buf = np.empty(cnt, np.int64)
        _pairs(sp, it, isC, isH, NI, window, buf)
        keys.append(buf)
        seqs[si] = (keep, sp, it)
        log(f"covis corpus {s_}: seqs={len(keep):,} events={len(it):,} pairs={cnt:,}")
    k = np.concatenate(keys)
    del keys
    uk, uc = np.unique(k, return_counts=True)
    del k
    log(f"covis pairs unique={len(uk):,}")

    def own_seq(split_i, feed_i):
        keep, sp, it = seqs[split_i]
        j = np.searchsorted(keep, feed_i)
        if j < len(keep) and keep[j] == feed_i:
            return it[sp[j]:sp[j + 1]]
        return None

    sidx = {"train": 0, "val": 1, "test": 2}
    for nm, p in parts.items():
        hi = p.hist("hist_item_id").astype(np.int64)
        out = np.zeros((p.n_rows, 4), np.float32)
        ci = p.item.astype(np.int64)
        for f in range(p.n_feeds):
            h0, h1 = p.hindptr[f], min(p.hindptr[f + 1], p.hindptr[f] + last_k)
            c0, c1 = p.indptr[f], p.indptr[f + 1]
            if h1 <= h0:
                continue
            hs = hi[h0:h1]
            q = (hs[:, None] * NI + ci[None, c0:c1]).ravel()
            pos = np.clip(np.searchsorted(uk, q), 0, len(uk) - 1)
            v = np.where(uk[pos] == q, uc[pos], 0).astype(np.float64)
            u = int(p.user[f])
            src = latest.get(u) if u > 0 else (sidx[p.split], int(p.feeds[f]))
            if src is not None:
                seq = own_seq(*src)
                if seq is not None and len(seq) > 1:
                    sp1 = np.array([0, len(seq)], np.int64)
                    n1 = _pairs(sp1, seq, isC, isH, NI, window, np.empty(0, np.int64))
                    if n1:
                        b1 = np.empty(n1, np.int64)
                        _pairs(sp1, seq, isC, isH, NI, window, b1)
                        ok_, oc_ = np.unique(b1, return_counts=True)
                        pp = np.clip(np.searchsorted(ok_, q), 0, len(ok_) - 1)
                        v -= np.where(ok_[pp] == q, oc_[pp], 0)
            v = np.maximum(v, 0).reshape(len(hs), c1 - c0)
            w = 1.0 / (1.0 + np.arange(len(hs)))
            out[c0:c1, 0] = np.log1p((v * w[:, None]).sum(0))
            out[c0:c1, 1] = np.log1p(v.max(0))
            out[c0:c1, 2] = (v * w[:, None]).sum(0) / np.sqrt(pop[np.clip(ci[c0:c1], 0, NI - 1)] + 1.0)
        out[:, 3] = feed_z(out[:, 0], p.indptr)
        put(nm, "re_covis", out, ["cv:wsum", "cv:max", "cv:norm", "cv:wsum_z"])
        log(f"covis {nm}: nonzero={np.mean(out[:, 0] > 0):.3f}")


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--n-rank", type=int, default=150_000)
    ap.add_argument("--n-hold", type=int, default=25_000)
    ap.add_argument("--n-pool", type=int, default=14_423)
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    SHARED.mkdir(parents=True, exist_ok=True)
    from .common import load_columns
    COLS.update(load_columns())
    if not (CACHE / "sample.npz").exists():
        prepare(args)
    parts = get_parts()
    log({k: (p.n_feeds, p.n_rows) for k, p in parts.items()})
    st = args.stage
    embs = None
    if st in ("all", "emb"):
        embs = {s: load_emb(s) for s in ("train", "val", "test")}
        log("item embeddings loaded")
        stage_base(parts, embs)
        fam_local18(parts, embs)
        fam_userprev(parts, embs)
        stage_clusters(embs)
        fam_gpu_hist(parts, embs)
        del embs
        gc.collect()
    if st in ("all", "lag"):
        fam_lagged(parts)
    if st in ("all", "old"):
        stage_old(parts)
    if st in ("all", "pool"):
        fam_freshpool(parts)
    if st in ("all", "grpc"):
        stage_group_c(parts)
    if st in ("all", "misc"):
        fam_misc(parts)
    if st in ("all", "luo"):
        fam_luo(parts)
    if st in ("all", "posclone"):
        fam_posclone(parts)
    if st in ("all", "covis"):
        fam_covis(parts)
    if st in ("all", "encoder"):
        fam_encoder(parts)
    log("BUILD DONE", {g: len(v) for g, v in COLS.items()})


if __name__ == "__main__":
    main()
