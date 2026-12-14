"""sigsearch.search · перебор гипотез по сигналам: скрининг семейств и жадное наращивание базы avito_v2.

Запуск:  python -m src.sigsearch.search [--seeds 2] [--rounds 300]

Протокол (правила записаны до чтения результатов):
  * модель стенда — XGBoost rank:ndcg на GPU, D-Init (base_margin = log e_hat(pos, M)) только на train;
  * число деревьев выбирается по отложенным «случайным» лентам train (hold), не по val;
  * сравнение с базой — парное по лентам val; смотрим весь val, раннюю и позднюю половины, hold,
    «устаревший» val (счётчики с лагом 9–11 дней, как на test) и срез холодных лент;
  * семейство ПРИНЯТО, если: Δval >= +0.0010 при z >= 2, Δ > 0 на обеих половинах val,
    Δstale >= -1 SE, а для семейств без популярности ещё и Δhold >= -1 SE
    (у популярностных семейств hold не голосует: его счётчики свежее, чем на test);
  * принятые семейства добавляются в базу жадно, остальные перепроверяются поверх новой базы.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .common import CACHE, MM, OLD_CANON, OLD_MEMBERS, OUT, ROOT, feed_z, log, ndcg_feeds, paired, save_json

BASE = ["v2_A", "v2_B", "v2_C", "v2_fresh"]
OLD_ALL = ["old_cv", "old_hist", "old_xp", "old_ctx_nd", "old_ctx_comp", "old_pre2", "old_posclone", "old_a3",
           "old_elsa", "old_recon"]
# имя -> (добавить группы, убрать группы)
ARMS: Dict[str, Tuple[List[str], List[str]]] = {
    # сигналы avito_cup_new
    "old_pop8": (["old_cv", "old_hist"], []),
    "old_xp": (["old_xp"], []),
    "old_ctx_nd": (["old_ctx_nd"], []),
    "old_ctx_comp": (["old_ctx_comp"], []),
    "old_pre2": (["old_pre2"], []),
    "old_posclone": (["old_posclone"], []),
    "old_a3": (["old_a3"], []),
    "old_elsa": (["old_elsa"], []),
    "old_recon": (["old_recon"], []),
    "old_all": (OLD_ALL, []),
    # новые гипотезы
    "new_itemlag": (["new_itemlag"], []),
    "new_cluster": (["new_cluster"], []),
    "new_userprev": (["new_userprev"], []),
    "new_local18": (["new_local18"], []),
    "new_freshpool": (["new_freshpool"], []),
    "new_domain": (["new_domain"], []),
    "re_luo": (["re_luo"], []),
    "placebo_noise": (["placebo_noise"], []),
    "re_srctype": (["re_srctype"], []),
    "re_comp": (["re_comp"], []),
    "re_posclone": (["re_posclone"], []),
    "re_covis": (["re_covis"], []),
    "re_encoder": (["re_encoder"], []),
    "re_all": (["re_luo", "re_srctype", "re_comp", "re_posclone", "re_covis", "re_encoder", "new_local18"], []),
    "everything": (["re_luo", "re_srctype", "re_comp", "re_posclone", "re_covis", "re_encoder", "new_local18",
                    "new_itemlag", "new_cluster", "new_userprev", "new_freshpool", "new_domain"], []),
    "variant_nopop": (["new_local18", "re_srctype", "re_comp", "re_encoder"], ["v2_C", "v2_fresh"]),
    # верхние оценки: всё старое + геометрия v2; вообще все сигналы
    "old_all_plus_local18": (OLD_ALL + ["new_local18"], []),
    "all_signals": (OLD_ALL + ["new_local18", "new_itemlag", "new_cluster", "new_userprev", "new_freshpool", "new_domain"], []),
    # абляции собственной базы v2
    "abl_no_fresh": ([], ["v2_fresh"]),
    "abl_no_C": ([], ["v2_C"]),
    "abl_no_B": ([], ["v2_B"]),
    # рецепты дебайсинга позиции (вместо D-Init): без поправки и «позиция как обучающий признак»
    "recipe_no_debias": ([], []),
    "recipe_pos_feature": (["rec_pos"], []),
}
# комбинации (волна 2): ядро из четырёх прошедших наборов, его варианты, пары и добавки к ядру
CORE4 = ["new_local18", "re_encoder", "re_comp", "re_srctype"]
COMBOS: Dict[str, Tuple[List[str], List[str]]] = {
    "core4": (CORE4, []),
    "core4_nofresh": (CORE4, ["v2_fresh"]),
    "core4_noC": (CORE4, ["v2_C"]),
    "core4_covis": (CORE4 + ["re_covis"], []),
    "core4_posclone": (CORE4 + ["re_posclone"], []),
    "core4_luo": (CORE4 + ["re_luo"], []),
    "core4_itemlag": (CORE4 + ["new_itemlag"], []),
    "re_all_nofresh": (["re_luo", "re_srctype", "re_comp", "re_posclone", "re_covis", "re_encoder", "new_local18"], ["v2_fresh"]),
    "pair_enc_comp": (["re_encoder", "re_comp"], []),
    "pair_enc_l18": (["re_encoder", "new_local18"], []),
    "pair_comp_l18": (["re_comp", "new_local18"], []),
    "pair_comp_src": (["re_comp", "re_srctype"], []),
    # относительные (внутри ленты) версии признаков базы — build_rel.py
    "rel_B": (["rel_B"], []),
    "rel_A": (["rel_A"], []),
    "rel_AB": (["rel_A", "rel_B"], []),
    "core4_relAB": (CORE4 + ["rel_A", "rel_B"], []),
    # волна 4: новые сигналы (build_new2.py) и пересобранные из кода avito_cup_new (prandom, a3)
    "n_fdev": (["n_fdev"], []),
    "n_ftaste": (["n_ftaste"], []),
    "n_cattrans": (["n_cattrans"], []),
    "n_new3": (["n_fdev", "n_ftaste", "n_cattrans"], []),
    "core4_luo_fdev": (CORE4 + ["re_luo", "n_fdev"], []),
    "core4_luo_ftaste": (CORE4 + ["re_luo", "n_ftaste"], []),
    "core4_luo_cattrans": (CORE4 + ["re_luo", "n_cattrans"], []),
    "core4_luo_new3": (CORE4 + ["re_luo", "n_fdev", "n_ftaste", "n_cattrans"], []),
    "old_a3": (["old_a3"], []),
    "old_prandom": (["old_prandom"], []),
    "core4_luo_a3": (CORE4 + ["re_luo", "old_a3"], []),
    "core4_luo_prandom": (CORE4 + ["re_luo", "old_prandom"], []),
    # «максимальные» наборы: всё с неотрицательным одиночным эффектом / вообще всё, кроме позиционных прокси
    "max_pos": (["re_luo", "re_srctype", "re_comp", "re_posclone", "re_covis", "re_encoder", "new_local18"] + ["new_itemlag", "old_a3", "old_prandom", "rel_A"], []),
    "old_in34": (["old_in34"], []),
    "re_all_old": (["re_luo", "re_srctype", "re_comp", "re_posclone", "re_covis", "re_encoder", "new_local18", "old_in34"], []),
    "max_pos_old": (["re_luo", "re_srctype", "re_comp", "re_posclone", "re_covis", "re_encoder", "new_local18", "new_itemlag", "old_a3", "old_prandom", "rel_A", "old_in34"], []),
    "max_all": (["re_luo", "re_srctype", "re_comp", "re_posclone", "re_covis", "re_encoder", "new_local18"] + ["new_itemlag", "old_a3", "old_prandom", "rel_A", "rel_B", "new_freshpool", "new_cluster", "new_userprev", "n_cattrans", "new_domain"], []),
    "re_all_prandom": (["re_luo", "re_srctype", "re_comp", "re_posclone", "re_covis", "re_encoder", "new_local18", "old_prandom"], []),
}
ARMS.update(COMBOS)
NO_MARGIN = {"recipe_no_debias", "recipe_pos_feature"}
POP_ARMS = {"re_covis", "variant_nopop", "re_luo", "old_pop8", "old_xp", "old_a3", "new_itemlag", "new_cluster", "new_freshpool", "old_elsa"}
NOT_CANDIDATE = {"placebo_noise", "re_all", "everything", "variant_nopop", "old_all", "old_all_plus_local18", "all_signals", "abl_no_fresh", "abl_no_C", "abl_no_B", "recipe_no_debias", "recipe_pos_feature"} | set(COMBOS)
MIN_DELTA, MIN_Z = 0.0010, 2.0
SIGMA_MODEL = float(os.environ.get("SIG_SIGMA_MODEL", "0.00096"))


class Data:
    def __init__(self, with_test: bool = False, only: List[str] = None):
        cols = __import__("src.sigsearch.common", fromlist=["load_columns"]).load_columns()
        self.groups = [g for g in cols if (CACHE / f"train__{g}.npy").exists() and (only is None or g in only)]
        self.names: List[str] = []
        self.gslice: Dict[str, slice] = {}
        for g in self.groups:
            a = len(self.names)
            self.names += [f"{g}.{n}".replace("[", "(").replace("]", ")").replace("<", "lt") for n in cols[g]]
            self.gslice[g] = slice(a, len(self.names))
        assert len(set(self.names)) == len(self.names)
        self.X, self.ip, self.y = {}, {}, {}
        parts = ["train", "hold", "val"] + (["test"] if with_test else [])
        for p in parts:
            self.ip[p] = np.load(CACHE / f"{p}__indptr.npy")
            n = int(self.ip[p][-1])
            x = np.empty((n, len(self.names)), np.float32)
            for g in self.groups:
                x[:, self.gslice[g]] = np.load(CACHE / f"{p}__{g}.npy")
            self.X[p] = x
            if p != "test":
                self.y[p] = np.load(CACHE / f"{p}__y.npy")
        xs = self.X["val"].copy()
        self.stale_groups = []
        for g in self.groups:
            f = CACHE / f"val_stale__{g}.npy"
            if f.exists():
                xs[:, self.gslice[g]] = np.load(f)
                self.stale_groups.append(g)
        self.X["val_stale"] = xs
        self.ip["val_stale"], self.y["val_stale"] = self.ip["val"], self.y["val"]
        self.margin = np.load(CACHE / "train__margin.npy")
        meta = np.load(MM / "val_meta.npz")
        early = meta["early_mask"].astype(bool)
        lens = np.diff(self.ip["val"])
        self.views = {"val": np.ones(len(early), bool), "early": early, "late": ~early, "cold": meta["is_w4"].astype(bool),
                      "short": lens < 50, "long": lens >= 50}
        log(f"data: {len(self.names)} cols in {len(self.groups)} groups; " +
            ", ".join(f"{p}={self.X[p].shape[0]:,}" for p in self.X) + f"; stale groups={self.stale_groups}")

    def mask(self, groups: List[str]) -> np.ndarray:
        m = np.zeros(len(self.names), bool)
        for g in groups:
            m[self.gslice[g]] = True
        return m


class Runner:
    def __init__(self, data: Data, rounds: int, eta: float, seeds: List[int], depth: int = 7):
        import xgboost as xgb
        self.xgb, self.d, self.rounds, self.eta, self.seeds, self.depth = xgb, data, rounds, eta, seeds, depth
        self.ckpts = sorted({max(10, int(rounds * f)) for f in (0.4, 0.55, 0.7, 0.85, 1.0)})
        qid = np.repeat(np.arange(len(data.ip["train"]) - 1), np.diff(data.ip["train"])).astype(np.uint32)
        self.dtr = xgb.QuantileDMatrix(data.X["train"], label=data.y["train"].astype(np.float32), qid=qid,
                                       base_margin=data.margin, max_bin=256, nthread=16, feature_names=data.names)
        self._qid = qid
        self.dm = {p: xgb.DMatrix(data.X[p], nthread=16, feature_names=data.names) for p in ("val", "val_stale", "hold")}
        self.res_dir = CACHE / "res"
        self.res_dir.mkdir(exist_ok=True)
        log(f"DMatrix ready; checkpoints={self.ckpts}")

    def fit(self, mask: np.ndarray, seed: int, rounds: int = None, margin: bool = True):
        d = self.d
        dtr = self.dtr
        # рецепты без D-Init: та же матрица (вторая копия не помещается в память GPU), поправка временно обнуляется
        dtr.set_base_margin(d.margin if margin else np.zeros(len(d.margin), np.float32))
        dtr.set_info(feature_weights=mask.astype(np.float32))
        n_ok = int(mask.sum())
        params = dict(objective="rank:ndcg", tree_method="hist", device="cuda", max_depth=self.depth,
                      learning_rate=self.eta, subsample=0.8, colsample_bytree=0.8 * n_ok / len(mask), max_bin=256,
                      seed=int(seed), verbosity=1, nthread=16)
        bst = self.xgb.train(params, dtr, num_boost_round=rounds or self.rounds)
        # нулевой вес признака в XGBoost — не строгий запрет: с вероятностью ~1e-6 на (признак, дерево)
        # он всё же попадает в выборку колонок. Допускаем следы, падаем только если маскирование не работает.
        gain = bst.get_score(importance_type="total_gain")
        ok_names = {n for n, ok in zip(d.names, mask) if ok}
        leak = sum(v for k, v in gain.items() if k not in ok_names) / (sum(gain.values()) or 1.0)
        if leak > 0.01:
            raise RuntimeError(f"feature masking failed: {leak:.3%} of gain from masked features")
        if leak > 0:
            log(f"  note: masked features got {leak:.5%} of gain (seed {seed})")
        return bst

    def run(self, name: str, groups: List[str], margin: bool = True) -> Dict[str, object]:
        d = self.d
        key = [sorted(groups), self.seeds, self.rounds, self.eta, self.depth, margin]
        if os.environ.get("SIG_KEY_NCOLS", "1") == "1":  # матрица другой ширины = другая модель при тех же сидах
            key.append(len(d.names))
        sig = hashlib.md5(json.dumps(key).encode()).hexdigest()[:12]
        f = self.res_dir / f"{sig}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            return {k: (z[k].item() if z[k].dtype == object else z[k]) for k in z.files}
        mask = d.mask(groups)
        parts = ("val", "val_stale", "hold")
        nd = {p: {k: np.zeros(len(d.ip[p]) - 1) for k in self.ckpts} for p in parts}
        pr = {k: np.zeros(len(d.y["val"]), np.float64) for k in self.ckpts}
        gain: Dict[str, float] = {}
        for seed in self.seeds:
            bst = self.fit(mask, seed, margin=margin)
            for p in parts:
                for k in self.ckpts:
                    s = bst.predict(self.dm[p], iteration_range=(0, k))
                    nd[p][k] += ndcg_feeds(s, d.y[p], d.ip[p]) / len(self.seeds)
                    if p == "val":
                        pr[k] += feed_z(s, d.ip[p]) / len(self.seeds)
            for kk, v in bst.get_score(importance_type="total_gain").items():
                gain[kk] = gain.get(kk, 0.0) + float(v)
            del bst
            gc.collect()
        kb = max(self.ckpts, key=lambda k: nd["hold"][k].mean())
        tot = sum(gain.values()) or 1.0
        top = sorted(gain.items(), key=lambda kv: -kv[1])[:25]
        out = {"name": name, "groups": groups, "n_feats": int(mask.sum()), "k": int(kb),
               "nd_val": nd["val"][kb], "nd_stale": nd["val_stale"][kb], "nd_hold": nd["hold"][kb],
               "pred_val": pr[kb].astype(np.float32),
               "ckpt_means": {str(k): {p: float(nd[p][k].mean()) for p in parts} for k in self.ckpts},
               "top_gain": [[k, round(v / tot, 4)] for k, v in top],
               "gain_by_group": {g: round(sum(v for k, v in gain.items() if k.startswith(g + ".")) / tot, 4) for g in groups}}
        def _o(v):
            a = np.empty((), dtype=object)
            a[()] = v
            return a
        np.savez(f, **{k: (_o(v) if isinstance(v, (dict, list, str)) else v) for k, v in out.items()})
        log(f"arm {name}: feats={out['n_feats']} k={kb} val={out['nd_val'].mean():.5f} stale={out['nd_stale'].mean():.5f} "
            f"hold={out['nd_hold'].mean():.5f}")
        return out


def compare(d: Data, arm: Dict[str, object], ref: Dict[str, object], name: str) -> Dict[str, object]:
    r = {"arm": name, "n_feats": int(arm["n_feats"]), "k": int(arm["k"])}
    for v, m in d.views.items():
        r[v] = paired(arm["nd_val"][m], ref["nd_val"][m])
    r["stale"] = paired(arm["nd_stale"], ref["nd_stale"])
    r["hold"] = paired(arm["nd_hold"], ref["nd_hold"])
    pop = name in POP_ARMS
    # шум обучения (калибровка 5 баз с разными сидами): σ разности двух моделей на val ≈ 0.00096
    r["val"]["z_model"] = r["val"]["delta"] / math.sqrt(r["val"]["se"] ** 2 + SIGMA_MODEL ** 2)
    ok = (r["val"]["delta"] >= MIN_DELTA and r["val"]["z_model"] >= MIN_Z and r["early"]["delta"] > 0 and r["late"]["delta"] > 0
          and r["stale"]["delta"] >= -r["stale"]["se"] and (pop or r["hold"]["delta"] >= -r["hold"]["se"]))
    r["verdict"] = "PASS" if ok else "no"
    return r


def fmt(r: Dict[str, object]) -> str:
    def c(x):
        return f"{x['delta']:+.5f} ({x['z']:+.1f})"
    return (f"| {r['arm']} | {r['n_feats']} | {c(r['val'])} z'={r['val'].get('z_model', 0):+.1f} | {r['early']['delta']:+.5f} | {r['late']['delta']:+.5f} | "
            f"{c(r['stale'])} | {c(r['hold'])} | {r['cold']['delta']:+.5f} | {r['verdict']} |")


HDR = ("| Семейство | Признаков | Δ val (z) | Δ ранний | Δ поздний | Δ устаревший val (z) | Δ hold (z) | Δ холодные | Вердикт |\n"
       "|---|---:|---:|---:|---:|---:|---:|---:|---|")


def join_anchor(d: Data) -> np.ndarray:
    import pyarrow.parquet as pq
    rm = pq.read_table(OLD_CANON / "val_rowmap.parquet").to_pydict()
    okeys = (np.asarray(rm["feed_id"], np.int64) << 31) | np.asarray(rm["item_id"], np.int64)
    a = np.load(OLD_MEMBERS / "anchor_s8_m2_fdxB_l04_val.npy")[np.asarray(rm["canonical_row_idx"], np.int64)]
    ip = d.ip["val"]
    fid = np.load(MM / "val" / "feed_id.npy")
    vk = (np.repeat(fid, np.diff(ip)).astype(np.int64) << 31) | np.load(MM / "val" / "cand_item_id.npy").astype(np.int64)
    o = np.argsort(okeys)
    p = np.searchsorted(okeys[o], vk)
    assert np.array_equal(okeys[o][p], vk)
    return feed_z(a[o][p], ip)


def blend_read(d: Data, base_z: np.ndarray, add_z: np.ndarray) -> Dict[str, object]:
    """Вес добавки подбирается на одной половине val и читается на другой."""
    y, ip, early = d.y["val"], d.ip["val"], d.views["early"]
    grid = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
    nd = {w: ndcg_feeds(base_z + w * add_z, y, ip) for w in grid}
    we = max(grid, key=lambda w: nd[w][early].mean())
    wl = max(grid, key=lambda w: nd[w][~early].mean())
    return {"w_early": we, "late": paired(nd[we][~early], nd[0.0][~early]), "w_late": wl,
            "early": paired(nd[wl][early], nd[0.0][early])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--eta", type=float, default=0.15)
    ap.add_argument("--arms", default="")
    ap.add_argument("--max-greedy", type=int, default=6)
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--screen-only", action="store_true", help="только скрининг --arms (для параллельных воркеров)")
    ap.add_argument("--seed0", type=int, default=951, help="первый сид (другие наборы сидов — оценка шума обучения)")
    ap.add_argument("--base-only", action="store_true", help="только база (нулевое распределение по сидам)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    only = None
    if args.screen_only and args.arms and os.environ.get("SIG_LOAD_ALL", "0") != "1":
        # в матрицу — только группы базы и запрошенных наборов: экономия памяти GPU (A10 24 ГБ)
        only = set(BASE)
        for a in args.arms.split(","):
            if a in ARMS:
                only |= set(ARMS[a][0])
    d = Data(only=only)
    seeds = [args.seed0 + i for i in range(args.seeds)]
    R = Runner(d, args.rounds, args.eta, seeds)
    report: Dict[str, object] = {"params": vars(args), "columns": {g: len(range(*d.gslice[g].indices(10 ** 9))) for g in d.groups}}

    # самопроверка маскирования признаков
    if not args.screen_only:
        half = d.mask(BASE[:2])
        R.fit(half, 1, rounds=5)
        log("feature masking self-test OK")

    base = R.run("base_v2", BASE)
    report["base"] = {"val": float(base["nd_val"].mean()), "early": float(base["nd_val"][d.views["early"]].mean()),
                      "late": float(base["nd_val"][d.views["late"]].mean()), "hold": float(base["nd_hold"].mean()),
                      "k": int(base["k"]), "ckpt_means": base["ckpt_means"], "gain_by_group": base["gain_by_group"],
                      "top_gain": base["top_gain"]}
    log("BASE", json.dumps(report["base"])[:400])

    if args.base_only:
        log("BASE-ONLY DONE")
        return
    arms = [a for a in (args.arms.split(",") if args.arms else [a for a in ARMS if a not in COMBOS]) if a]
    screen, fitted = [], {}
    for a in arms:
        add, drop = ARMS[a]
        if any(g not in d.groups for g in add):
            log(f"skip {a}: groups missing")
            continue
        res = R.run(a, [g for g in BASE if g not in drop] + add, margin=a not in NO_MARGIN)
        fitted[a] = res
        row = compare(d, res, base, a)
        row["gain_by_group"] = res["gain_by_group"]
        row["top_gain"] = res["top_gain"][:10]
        screen.append(row)
        log("SCREEN " + fmt(row))
        report["screen"] = screen
        save_json(report, OUT / f"sigsearch_{args.tag}.json")

    if args.screen_only:
        log("SCREEN-ONLY DONE")
        return

    # жадное наращивание базы
    cand = sorted([r for r in screen if r["verdict"] == "PASS" and r["arm"] not in NOT_CANDIDATE],
                  key=lambda r: -r["val"]["delta"])
    accepted: List[str] = []
    cur, cur_groups, path = base, list(BASE), []
    remaining = [r["arm"] for r in cand]
    step = 0
    while remaining and step < args.max_greedy:
        step += 1
        rows = []
        for a in remaining:
            res = fitted[a] if not accepted else R.run("+".join(accepted + [a]), cur_groups + ARMS[a][0])
            row = compare(d, res, cur, a)
            rows.append((row, res))
            log(f"GREEDY step {step} " + fmt(row))
        rows = [x for x in rows if x[0]["verdict"] == "PASS"]
        if not rows:
            break
        best, bres = max(rows, key=lambda x: x[0]["val"]["delta"])
        accepted.append(best["arm"])
        cur, cur_groups = bres, cur_groups + ARMS[best["arm"]][0]
        path.append({"step": step, "added": best["arm"], "row": best, "val": float(bres["nd_val"].mean()),
                     "hold": float(bres["nd_hold"].mean())})
        remaining = [x[0]["arm"] for x in rows if x[0]["arm"] != best["arm"]]
        report["greedy"] = path
        save_json(report, OUT / f"sigsearch_{args.tag}.json")
    report["accepted"] = accepted
    report["final_groups"] = cur_groups
    final_row = compare(d, cur, base, "final")
    report["final_vs_base"] = final_row

    # сравнение с готовыми моделями и бленды
    ip, y = d.ip["val"], d.y["val"]
    refs = {}
    try:
        P = {"tC": np.load(ROOT / "tC" / "val_pred_s951.npy"), "tB": np.load(ROOT / "tB" / "val_pred_s951.npy"),
             "tD": np.load(ROOT / "tD" / "val_pred_blend_s951.npy"), "tD_xgb": np.load(ROOT / "tD" / "val_pred_xgb_s951.npy")}
        Z = {k: feed_z(v, ip) for k, v in P.items()}
        Z["W1"] = feed_z(0.4 * Z["tC"] + 0.5 * Z["tD"] + 0.1 * Z["tB"], ip)
        Z["anchor"] = join_anchor(d)
        for k in ("tD_xgb", "W1", "anchor"):
            refs[k] = float(ndcg_feeds(Z[k], y, ip).mean())
        fz = feed_z(cur["pred_val"], ip)
        bz = feed_z(base["pred_val"], ip)
        report["refs"] = refs
        report["blends"] = {"W1_plus_final": blend_read(d, Z["W1"], fz), "W1_plus_base": blend_read(d, Z["W1"], bz),
                            "anchor_plus_final": blend_read(d, Z["anchor"], fz), "anchor_plus_base": blend_read(d, Z["anchor"], bz),
                            "anchor_plus_W1": blend_read(d, Z["anchor"], Z["W1"])}
        np.save(OUT / f"final_val_pred_{args.tag}.npy", cur["pred_val"])
    except Exception as ex:  # noqa
        report["refs_error"] = repr(ex)
        log("refs failed", ex)
    save_json(report, OUT / f"sigsearch_{args.tag}.json")

    md = [f"# sigsearch · {args.tag}", "",
          f"База v2 на стенде (выборка train, XGBoost {args.rounds} деревьев, eta {args.eta}, сидов {args.seeds}): "
          f"val {report['base']['val']:.5f}, hold {report['base']['hold']:.5f}", "", "## Скрининг (каждое семейство поверх базы)", "", HDR]
    md += [fmt(r) for r in sorted(screen, key=lambda r: -r["val"]["delta"])]
    md += ["", "## Жадное наращивание базы", ""]
    md += [f"- шаг {p['step']}: + `{p['added']}` → val {p['val']:.5f} (Δ к предыдущему {p['row']['val']['delta']:+.5f}, z {p['row']['val']['z']:+.1f})"
           for p in path] or ["- ни одно семейство не прошло правило"]
    md += ["", HDR, fmt(final_row), "", f"Принято: {accepted}", "", f"Опорные уровни на том же val: {json.dumps(refs)}", "",
           "```json", json.dumps(report.get("blends", {}), indent=1), "```"]
    (OUT / f"sigsearch_{args.tag}.md").write_text("\n".join(md), encoding="utf-8")
    log("SEARCH DONE", accepted, json.dumps(refs))


if __name__ == "__main__":
    main()
