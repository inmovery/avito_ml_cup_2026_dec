"""Ветки проверки второго уровня поверх простого пула (результат src.final.blend).

Каждая ветка — это «модель» с fit(лента-подмножество val) / predict(любой сплит). Протоколы те же,
что у blend, и ветка сравнивается с ТЕМ ЖЕ честным пулом:

* halves: fit на ранних → predict поздних, fit на поздних → predict ранних; входной пул =
  blend_val_halves (веса, выбранные на противоположной половине). Δ к пулу на ранних и на поздних.
* cv5 (по пользователю, те же фолды, что у blend): fit на 4 фолдах → predict 5-го (OOF val),
  входной пул = blend_val_cv; test = среднее моделей фолдов (по умолчанию среднее z внутри ленты).

Правило принятия: Δ > 0 на ОБЕИХ половинах (halves) и OOF Δ(cv5) > 0 (и z'(cv5) ≥ [branches].min_zprime,
по умолчанию 0). Иначе ветка отвергается.

Ветки:
  stacker — LightGBM lambdarank по строкам: z семейств, z пула, режим ленты (log M, log H, is_anon,
            среднее f4/f5 ленты);
  gate    — MoE-lite: softmax-гейт по семействам из признаков режима ленты, s = Σ_k g_k(ленты) z_k,
            обучение L-BFGS на listwise softmax-CE (положительные), L2 на матрицу гейта;
  mmr     — штраф почти-дублей в топ-10: s - λ·maxcos(к выше стоящим), если maxcos > 0.96; λ по сетке;
  rerank  — LightGBM lambdarank только по топ-30 пула (z пула, z семейств, ранг, log M, max/mean cos
            к другим из топ-30, maxcos к выше стоящим), сшивка строго монотонно: min(топ-30) > max(остальные).

Запуск:  python -m src.final.branches --config src/final/final_ensemble.toml [--only stacker,mmr]
Пишет <out_dir>/branches/<name>_{val_halves,val_cv,test}.npy, report.json и
<out_dir>/selected_test.npy (+ selected.json): лучшая принятая ветка по OOF Δ, иначе пул.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from src.final.blend import load_pools
from src.final.common import (
    Layout,
    feed_zscore,
    fmt_paired,
    load_layout,
    load_toml,
    ndcg_per_feed,
    paired,
    regime_features,
    resolve,
    save_npy,
)


# ----------------------------------------------------------------------------------------- data
@dataclass
class Data:
    """Один сплит с одним входным пулом. Все поля в порядке строк/лент этого (под)сплита."""

    layout: Layout
    Z: np.ndarray                 # [K, rows] z-оценки семейств
    pool: np.ndarray              # [rows] z-оценка простого пула
    regime: np.ndarray            # [feeds, R]
    y: np.ndarray | None = None   # [rows] int8 (только val)
    extra: dict = field(default_factory=dict)  # построчные признаки (ранги, cos-признаки)

    def subset(self, feed_mask: np.ndarray) -> "Data":
        sub, rows = self.layout.subset(feed_mask)
        return Data(sub, self.Z[:, rows], self.pool[rows], self.regime[feed_mask],
                    None if self.y is None else self.y[rows], {k: v[rows] for k, v in self.extra.items()})


def with_pool(d: Data, pool: np.ndarray, emb=None, k_top: int = 30, k_mmr: int = 10) -> Data:
    """Подставить пул (z внутри ленты) и пересчитать зависящие от него признаки."""
    pz = feed_zscore(d.layout, pool)
    extra = {"rank": pool_rank(d.layout, pz)}
    if emb is not None:
        extra.update(topk_cos_features(d.layout, pz, extra["rank"], *emb, k_top=k_top, k_mmr=k_mmr))
    return replace(d, pool=pz, extra=extra)


def pool_rank(layout: Layout, score: np.ndarray) -> np.ndarray:
    """Ранг строки в ленте по убыванию score (0 = лучшая), ничьи — по номеру строки."""
    order = np.lexsort((-score.astype(np.float64), layout.feed_of_row))
    rank = np.empty(layout.n_rows, np.int32)
    rank[order] = layout.row_in_feed
    return rank


def topk_cos_features(layout: Layout, pool: np.ndarray, rank: np.ndarray, emb_idx: np.ndarray, emb,
                      k_top: int = 30, k_mmr: int = 10, chunk: int = 4096) -> dict:
    """Косинусные признаки для строк топ-k_top пула (остальным 0).

    cos_max_above  — max cos к выше стоящим в топ-k_top;      cos_max_above10 — то же, но только для топ-k_mmr;
    cos_max_other  — max cos к другим из топ-k_top;           cos_mean_other — средний cos к другим из топ-k_top.
    emb_idx = -1 (нет эмбеддинга) → строка не штрафуется и не участвует как сосед.
    """
    n = layout.n_rows
    fr = layout.feed_of_row
    sel = np.flatnonzero(rank < k_top)
    P = np.full((layout.n_feeds, k_top), -1, np.int64)
    P[fr[sel], rank[sel]] = sel
    out = {k: np.zeros(n, np.float32) for k in ("cos_max_above", "cos_max_above10", "cos_max_other", "cos_mean_other")}
    tri = np.tril(np.ones((k_top, k_top), bool), -1)  # [j, i]: i < j (i выше j)
    eye = np.eye(k_top, dtype=bool)
    for a in range(0, layout.n_feeds, chunk):
        Pc = P[a:a + chunk]
        rows = np.where(Pc >= 0, Pc, 0)
        ei = np.where(Pc >= 0, emb_idx[rows], -1)
        valid = ei >= 0
        X = np.zeros((*Pc.shape, emb.shape[1]), np.float32)
        if valid.any():
            X[valid] = np.asarray(emb[ei[valid]], np.float32)
        X /= np.maximum(np.linalg.norm(X, axis=2, keepdims=True), 1e-12)
        G = np.einsum("fjd,fid->fji", X, X)
        pair = valid[:, :, None] & valid[:, None, :] & ~eye
        Gm = np.where(pair, G, -np.inf)
        above = np.where(tri, Gm, -np.inf).max(2)
        other = Gm.max(2)
        cnt = pair.sum(2)
        mean = np.where(cnt > 0, np.where(pair, G, 0).sum(2) / np.maximum(cnt, 1), 0)
        has = Pc >= 0
        r = Pc[has]
        out["cos_max_above"][r] = np.where(np.isfinite(above), above, 0)[has]
        a10 = np.where(np.isfinite(above), above, 0)
        a10[:, k_mmr:] = 0
        out["cos_max_above10"][r] = a10[has]
        out["cos_max_other"][r] = np.where(np.isfinite(other), other, 0)[has]
        out["cos_mean_other"][r] = mean[has]
    return out


def stitch_top(layout: Layout, pool: np.ndarray, top_mask: np.ndarray, new_top: np.ndarray) -> np.ndarray:
    """Сшивка: строки вне топа сохраняют pool; строки топа получают offset_f + (позиция по (new, pool)),
    offset_f = max(pool вне топа) + 1 → min(топ) > max(остальные), без ничьих внутри топа."""
    pool = np.asarray(pool, np.float32)
    out = pool.copy()
    fr = layout.feed_of_row
    rest = np.where(top_mask, -np.inf, pool.astype(np.float64))
    rest_max = np.full(layout.n_feeds, -np.inf)
    nz = layout.sizes > 0
    rest_max[nz] = np.maximum.reduceat(rest, layout.offsets[nz])
    offset = np.where(np.isfinite(rest_max), rest_max + 1.0, 0.0)
    idx = np.flatnonzero(top_mask)
    ft = fr[idx]
    o = np.lexsort((pool[idx].astype(np.float64), np.asarray(new_top, np.float64), ft))
    cnt = np.bincount(ft, minlength=layout.n_feeds)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    pos = np.arange(len(idx)) - start[ft[o]]
    out[idx[o]] = (offset[ft[o]] + pos).astype(np.float32)
    return out


# ----------------------------------------------------------------------------------------- branches
class Branch:
    name = "base"

    def fit(self, d: Data):
        raise NotImplementedError

    def predict(self, model, d: Data) -> np.ndarray:
        raise NotImplementedError

    def predict_multi(self, models, d: Data) -> np.ndarray:
        """Тест: среднее z-оценок моделей фолдов внутри ленты."""
        return np.mean([feed_zscore(d.layout, self.predict(m, d)) for m in models], 0).astype(np.float32)


def _lgb_params(user: dict, threads: int, seed: int) -> dict:
    p = dict(objective="lambdarank", metric="None", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200,
             feature_fraction=0.9, lambda_l2=1.0, lambdarank_truncation_level=60, label_gain=[0.0, 1.0],
             num_threads=threads, verbose=-1, seed=seed, deterministic=True, force_row_wise=True)
    p.update(user)
    return p


class Stacker(Branch):
    name = "stacker"

    def __init__(self, params=None, rounds=400, threads=0, seed=0):
        self.params, self.rounds, self.threads, self.seed = params or {}, rounds, threads, seed

    @staticmethod
    def features(d: Data) -> np.ndarray:
        reg = np.repeat(d.regime, d.layout.sizes, axis=0)
        return np.column_stack([d.Z.T, d.pool, reg]).astype(np.float32)

    def fit(self, d: Data):
        import lightgbm as lgb

        ds = lgb.Dataset(self.features(d), d.y.astype(np.float32), group=d.layout.sizes[d.layout.sizes > 0])
        return lgb.train(_lgb_params(self.params, self.threads, self.seed), ds, num_boost_round=self.rounds)

    def predict(self, model, d: Data) -> np.ndarray:
        return model.predict(self.features(d), num_threads=self.threads).astype(np.float32)


class Gate(Branch):
    """s_row = Σ_k g_k(f) z_k,row;  g(f) = softmax(W·r̂_f + b);  loss = mean_f [ -mean_{pos} log softmax_f(e^θ s) ]."""

    name = "gate"

    def __init__(self, init_weights=None, l2=1e-2, maxiter=200):
        self.init_weights, self.l2, self.maxiter = init_weights, l2, maxiter

    @staticmethod
    def unpack(theta, R, K):
        W = theta[:R * K].reshape(R, K)
        b = theta[R * K:R * K + K]
        return W, b, theta[-1]

    @staticmethod
    def loss_grad(theta, Rf, Z, y, layout: Layout, l2: float):
        R, K = Rf.shape[1], Z.shape[0]
        W, b, lt = Gate.unpack(theta, R, K)
        a = Rf @ W + b
        a = a - a.max(1, keepdims=True)
        g = np.exp(a)
        g /= g.sum(1, keepdims=True)
        sizes = layout.sizes
        G = np.repeat(g, sizes, axis=0)                       # [rows, K]
        s = (G * Z.T).sum(1)
        c = np.exp(lt)
        t = c * s
        fmax = np.repeat(np.maximum.reduceat(t, layout.offsets), sizes)
        e = np.exp(t - fmax)
        den = layout.feed_sum(e)
        lse = np.log(den) + np.maximum.reduceat(t, layout.offsets)
        npos = layout.feed_sum(y)
        nf = len(sizes)
        loss = float((lse - layout.feed_sum(y * t) / npos).sum() / nf) + l2 * float((W * W).sum())
        p = e / np.repeat(den, sizes)
        dt = (p - y / np.repeat(npos, sizes)) / nf            # dL/dt по строкам
        ds = c * dt
        dlt = float((dt * t).sum())
        dg = np.stack([layout.feed_sum(ds * Z[k]) for k in range(K)], 1)  # [feeds, K]
        da = g * (dg - (g * dg).sum(1, keepdims=True))
        dW = Rf.T @ da + 2 * l2 * W
        db = da.sum(0)
        return loss, np.concatenate([dW.ravel(), db, [dlt]])

    def fit(self, d: Data):
        from scipy.optimize import minimize

        has_pos = d.layout.feed_sum(d.y > 0) > 0
        d = d.subset(has_pos)
        mu, sd = d.regime.mean(0), d.regime.std(0) + 1e-6
        Rf = ((d.regime - mu) / sd).astype(np.float64)
        K, R = d.Z.shape[0], Rf.shape[1]
        w0 = np.full(K, 1.0 / K) if self.init_weights is None else np.asarray(self.init_weights, np.float64)
        theta0 = np.concatenate([np.zeros(R * K), np.log(np.maximum(w0, 1e-3)), [np.log(3.0)]])
        Z = d.Z.astype(np.float64)
        y = (d.y > 0).astype(np.float64)
        res = minimize(self.loss_grad, theta0, args=(Rf, Z, y, d.layout, self.l2), jac=True, method="L-BFGS-B",
                       options={"maxiter": self.maxiter})
        return {"mu": mu, "sd": sd, "theta": res.x, "R": R, "K": K, "loss": float(res.fun)}

    def gates(self, model, regime):
        W, b, _ = self.unpack(model["theta"], model["R"], model["K"])
        a = ((regime - model["mu"]) / model["sd"]) @ W + b
        a -= a.max(1, keepdims=True)
        g = np.exp(a)
        return g / g.sum(1, keepdims=True)

    def predict(self, model, d: Data) -> np.ndarray:
        G = np.repeat(self.gates(model, d.regime), d.layout.sizes, axis=0)
        return (G * d.Z.T.astype(np.float64)).sum(1).astype(np.float32)


class MMR(Branch):
    name = "mmr"

    def __init__(self, lambdas=(0.0, 0.1, 0.25, 0.5, 1.0, 2.0), thr=0.96):
        self.lambdas, self.thr = tuple(lambdas), thr

    def penalty(self, d: Data) -> np.ndarray:
        c = d.extra["cos_max_above10"]
        return np.where(c > self.thr, c, 0).astype(np.float32)

    def fit(self, d: Data):
        pen = self.penalty(d)
        scores = [ndcg_per_feed(d.layout, d.pool - np.float32(lam) * pen, d.y).mean() for lam in self.lambdas]
        return float(self.lambdas[int(np.argmax(scores))])   # при равенстве — меньшая λ (первая)

    def predict(self, lam, d: Data) -> np.ndarray:
        return d.pool - np.float32(lam) * self.penalty(d)


class Rerank(Branch):
    name = "rerank"

    def __init__(self, k=30, params=None, rounds=300, threads=0, seed=0):
        self.k, self.params, self.rounds, self.threads, self.seed = k, params or {}, rounds, threads, seed

    def top(self, d: Data):
        m = d.extra["rank"] < self.k
        log_m = np.log1p(np.repeat(d.layout.sizes, d.layout.sizes)).astype(np.float32)
        X = np.column_stack([d.pool, d.Z.T, d.extra["rank"], log_m, d.extra["cos_max_other"],
                             d.extra["cos_mean_other"], d.extra["cos_max_above"]])[m].astype(np.float32)
        groups = np.bincount(d.layout.feed_of_row[m], minlength=d.layout.n_feeds)
        return m, X, groups[groups > 0]

    def fit(self, d: Data):
        import lightgbm as lgb

        m, X, groups = self.top(d)
        ds = lgb.Dataset(X, d.y[m].astype(np.float32), group=groups)
        return lgb.train(_lgb_params(self.params, self.threads, self.seed), ds, num_boost_round=self.rounds)

    def predict(self, model, d: Data) -> np.ndarray:
        m, X, _ = self.top(d)
        return stitch_top(d.layout, d.pool, m, model.predict(X, num_threads=self.threads))

    def predict_multi(self, models, d: Data) -> np.ndarray:
        m, X, _ = self.top(d)
        new = np.mean([mod.predict(X, num_threads=self.threads) for mod in models], 0)
        return stitch_top(d.layout, d.pool, m, new)


# ----------------------------------------------------------------------------------------- protocol
def run_branch(br: Branch, dv_h: Data, dv_cv: Data, dt: Data, early: np.ndarray, folds: np.ndarray, log=print,
               min_zprime: float = 0.0):
    """Возвращает (val_halves, val_cv, test, report)."""
    t0 = time.time()
    n = dv_h.layout.n_rows
    val_h = np.zeros(n, np.float32)
    for tr in (early, ~early):
        model = br.fit(dv_h.subset(tr))
        _, rows = dv_h.layout.subset(~tr)
        val_h[rows] = br.predict(model, dv_h.subset(~tr))
    val_cv = np.zeros(n, np.float32)
    models = []
    for k in np.unique(folds):
        te = folds == k
        model = br.fit(dv_cv.subset(~te))
        models.append(model)
        _, rows = dv_cv.layout.subset(te)
        val_cv[rows] = br.predict(model, dv_cv.subset(te))
    test = br.predict_multi(models, dt)
    L, y = dv_h.layout, dv_h.y
    nb_h, np_h = ndcg_per_feed(L, val_h, y), ndcg_per_feed(L, dv_h.pool, y)
    nb_cv, np_cv = ndcg_per_feed(L, val_cv, y), ndcg_per_feed(L, dv_cv.pool, y)
    rep = {
        "halves_late": paired(nb_h, np_h, ~early),     # модель обучена на ранних
        "halves_early": paired(nb_h, np_h, early),     # модель обучена на поздних
        "cv": paired(nb_cv, np_cv),
        "cv_early": paired(nb_cv, np_cv, early),
        "cv_late": paired(nb_cv, np_cv, ~early),
        "seconds": time.time() - t0,
    }
    if isinstance(br, MMR):
        rep["lambdas_cv"] = models
    rep["adopt"] = bool(rep["halves_late"]["delta"] > 0 and rep["halves_early"]["delta"] > 0
                        and rep["cv"]["delta"] > 0 and rep["cv"]["z_prime"] >= min_zprime)
    log(f"[branches] {br.name}: ({rep['seconds']:.0f}s) adopt={rep['adopt']}")
    for key in ("halves_early", "halves_late", "cv", "cv_early", "cv_late"):
        log(f"    {key:<13} {fmt_paired(rep[key])}")
    return val_h, val_cv, test, rep


def build_branches(cfg: dict, weights: list[float] | None) -> list[Branch]:
    bc = cfg.get("branches", {})
    th = int(bc.get("threads", 0))
    seed = int(bc.get("seed", 0))
    out = []
    enabled = bc.get("enabled", ["stacker", "gate", "mmr", "rerank"])
    if "stacker" in enabled:
        s = bc.get("stacker", {})
        out.append(Stacker(s.get("params"), int(s.get("rounds", 400)), th, seed))
    if "gate" in enabled:
        g = bc.get("gate", {})
        out.append(Gate(weights, float(g.get("l2", 1e-2)), int(g.get("maxiter", 200))))
    if "mmr" in enabled:
        m = bc.get("mmr", {})
        out.append(MMR(m.get("lambdas", (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)), float(m.get("threshold", 0.96))))
    if "rerank" in enabled:
        r = bc.get("rerank", {})
        out.append(Rerank(int(r.get("k", 30)), r.get("params"), int(r.get("rounds", 300)), th, seed))
    return out


def load_emb(split_dir: Path):
    ip, ep = split_dir / "cand_emb_idx.npy", split_dir / "item_emb_fp16.npy"
    if not (ip.exists() and ep.exists()):
        return None
    return np.asarray(np.load(ip)), np.load(ep, mmap_mode="r")


def run(cfg: dict, root: Path, only: list[str] | None = None, log=print) -> dict:
    R = lambda p: resolve(p, root)  # noqa: E731
    out_dir = R(cfg.get("out_dir", "data/final"))
    memmap = R(cfg.get("data", {}).get("memmap", "data/memmap"))
    bd = out_dir / "blend"
    rep_blend = json.load(open(bd / "report.json", encoding="utf-8"))
    families = rep_blend["families"]
    weights = [rep_blend["weights"][f] for f in families]
    lv, lt = load_layout(memmap / "val"), load_layout(memmap / "test")
    y = np.asarray(np.load(memmap / "val" / "cand_target_locked_full.npy")).astype(np.int8)
    early = np.asarray(np.load(memmap / "val_meta.npz")["early_mask"], bool)
    folds = np.load(bd / "folds_val.npy")
    branches = build_branches(cfg, weights)
    if only:
        branches = [b for b in branches if b.name in only]
    need_emb = any(isinstance(b, (MMR, Rerank)) for b in branches)
    k_top = max([b.k for b in branches if isinstance(b, Rerank)] + [30])
    emb_v = load_emb(memmap / "val") if need_emb else None
    emb_t = load_emb(memmap / "test") if need_emb else None
    if need_emb and (emb_v is None or emb_t is None):
        log("[branches] no cand_emb_idx/item_emb_fp16 -> mmr/rerank skipped")
        branches = [b for b in branches if not isinstance(b, (MMR, Rerank))]
        emb_v = emb_t = None

    pool_dir = out_dir / "pools"
    Zv, Zt = load_pools(pool_dir, families, "val", lv), load_pools(pool_dir, families, "test", lt)
    rv, _ = regime_features(memmap / "val", lv)
    rt, _ = regime_features(memmap / "test", lt)
    t0 = time.time()
    base_v = Data(lv, Zv, np.zeros(lv.n_rows, np.float32), rv, y)
    dv_h = with_pool(base_v, np.load(bd / "blend_val_halves.npy"), emb_v, k_top)
    dv_cv = with_pool(base_v, np.load(bd / "blend_val_cv.npy"), emb_v, k_top)
    dt = with_pool(Data(lt, Zt, np.zeros(lt.n_rows, np.float32), rt), np.load(bd / "blend_test.npy"), emb_t, k_top)
    log(f"[branches] data ready in {time.time() - t0:.0f}s; families={families}")

    od = out_dir / "branches"
    report = {}
    for br in branches:
        vh, vcv, te, rep = run_branch(br, dv_h, dv_cv, dt, early, folds, log,
                                      float(cfg.get("branches", {}).get("min_zprime", 0.0)))
        save_npy(od / f"{br.name}_val_halves.npy", vh)
        save_npy(od / f"{br.name}_val_cv.npy", vcv)
        save_npy(od / f"{br.name}_test.npy", te)
        report[br.name] = rep
    od.mkdir(parents=True, exist_ok=True)
    old = {}
    if (od / "report.json").exists():
        old = json.load(open(od / "report.json", encoding="utf-8"))
    old.update(report)
    with open(od / "report.json", "w", encoding="utf-8") as fh:
        json.dump(old, fh, indent=2, ensure_ascii=False, default=float)

    adopted = {k: v for k, v in old.items() if v.get("adopt")}
    if adopted:
        best = max(adopted, key=lambda k: adopted[k]["cv"]["delta"])
        src = od / f"{best}_test.npy"
    else:
        best, src = "pool", bd / "blend_test.npy"
    save_npy(out_dir / "selected_test.npy", np.load(src).astype(np.float32))
    with open(out_dir / "selected.json", "w", encoding="utf-8") as fh:
        json.dump({"selected": best, "source": str(src), "adopted": sorted(adopted)}, fh, indent=2)
    log(f"[branches] selected: {best} -> {out_dir / 'selected_test.npy'}")
    return old


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", default="", help="через запятую: stacker,gate,mmr,rerank")
    args = ap.parse_args(argv)
    cfg = load_toml(args.config)
    root = Path(cfg.get("root", Path.cwd()))
    run(cfg, root, [s for s in args.only.split(",") if s] or None)


if __name__ == "__main__":
    main()
