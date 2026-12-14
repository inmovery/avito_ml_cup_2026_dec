"""sigsearch.td2_final · финальные деревья T-D v2: обучение на большой выборке, предсказания val и test.

Кэш — большая выборка (SIG_CACHE=/data/sig_big: train = все ленты 17–19.09 кроме «случайного» hold,
hold = 21 218 «случайных» лент). Число деревьев выбирается по hold. Модели:
  xgb  — XGBoost rank:ndcg с D-Init (base_margin), N сидов, усреднение z-оценок внутри ленты;
  lgb  — LightGBM lambdarank (init_score = D-Init);
  cat  — CatBoost YetiRank на GPU (baseline = D-Init).
Выход: OUT/<tag>_<model>_{val,test}.npy — float32 по строкам в порядке memmap (= flat), и отчёт json.

Запуск:  SIG_CACHE=/data/sig_big python -m src.sigsearch.td2_final --groups g1,g2,... --tag maxpos --models xgb,lgb,cat
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .common import CACHE, feed_z, log, ndcg_feeds
from .search import BASE, Data


def zfeed(s, ip):
    return feed_z(np.asarray(s, np.float64), ip).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True, help="группы сверх базы v2 через запятую")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--models", default="xgb,lgb,cat")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=1200)
    ap.add_argument("--eta", type=float, default=0.05)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--out", default="/data/td2")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = list(BASE) + [g for g in a.groups.split(",") if g]
    d = Data(with_test=True, only=set(groups))
    miss = [g for g in groups if g not in d.groups]
    assert not miss, f"нет групп: {miss}"
    ipv, iph, ipt = d.ip["val"], d.ip["hold"], d.ip["test"]
    yv, yh = d.y["val"], d.y["hold"]
    qid = np.repeat(np.arange(len(d.ip["train"]) - 1), np.diff(d.ip["train"])).astype(np.uint32)
    rep = {"groups": groups, "n_cols": len(d.names), "rows_train": int(d.X["train"].shape[0])}
    early = d.views["early"]

    def score(name, pv, ph):
        nv, nh = ndcg_feeds(pv, yv, ipv), ndcg_feeds(ph, yh, iph)
        r = {"val": float(nv.mean()), "early": float(nv[early].mean()), "late": float(nv[~early].mean()), "hold": float(nh.mean())}
        log(name, json.dumps(r))
        return r

    if "xgb" in a.models:
        import xgboost as xgb
        dtr = xgb.QuantileDMatrix(d.X["train"], label=d.y["train"].astype(np.float32), qid=qid, base_margin=d.margin,
                                  max_bin=256, nthread=28)
        dm = {p: xgb.DMatrix(d.X[p], nthread=28) for p in ("val", "hold", "test")}
        ck = sorted({int(a.rounds * f) for f in (0.3, 0.45, 0.6, 0.75, 0.9, 1.0)})
        acc = {p: {k: np.zeros(d.X[p].shape[0], np.float32) for k in ck} for p in ("val", "hold", "test")}
        for i in range(a.seeds):
            p = dict(objective="rank:ndcg", tree_method="hist", device="cuda", max_depth=a.depth, learning_rate=a.eta,
                     subsample=0.8, colsample_bytree=0.8, min_child_weight=20, max_bin=256, seed=951 + i, nthread=28)
            bst = xgb.train(p, dtr, num_boost_round=a.rounds)
            for part, ip in (("val", ipv), ("hold", iph), ("test", ipt)):
                for k in ck:
                    acc[part][k] += zfeed(bst.predict(dm[part], iteration_range=(0, k)), ip) / a.seeds
            log(f"xgb seed {i} done")
            del bst
        hold_by_k = {k: float(ndcg_feeds(acc["hold"][k], yh, iph).mean()) for k in ck}
        kb = max(ck, key=hold_by_k.get)
        rep["xgb"] = {"k": kb, "hold_by_k": hold_by_k, **score("xgb", acc["val"][kb], acc["hold"][kb])}
        rep["xgb"]["val_by_k"] = {k: float(ndcg_feeds(acc["val"][k], yv, ipv).mean()) for k in ck}
        np.save(out / f"{a.tag}_xgb_val.npy", acc["val"][kb])
        np.save(out / f"{a.tag}_xgb_test.npy", acc["test"][kb])
        del dtr, dm, acc

    if "lgb" in a.models:
        import lightgbm as lgb
        grp = np.diff(d.ip["train"])
        tr = lgb.Dataset(d.X["train"], label=d.y["train"], group=grp, init_score=d.margin, free_raw_data=False)
        hv = lgb.Dataset(d.X["hold"], label=yh, group=np.diff(iph), reference=tr)
        params = dict(objective="lambdarank", learning_rate=a.eta, num_leaves=255, min_data_in_leaf=200, feature_fraction=0.8,
                      bagging_fraction=0.8, bagging_freq=1, lambdarank_truncation_level=300, metric="ndcg",
                      ndcg_eval_at=[1000], num_threads=28, verbose=-1, seed=951)
        m = lgb.train(params, tr, num_boost_round=a.rounds, valid_sets=[hv], callbacks=[lgb.early_stopping(100, verbose=False)])
        pv, ph, pt = (zfeed(m.predict(d.X[p], num_iteration=m.best_iteration), ip) for p, ip in (("val", ipv), ("hold", iph), ("test", ipt)))
        rep["lgb"] = {"k": int(m.best_iteration), **score("lgb", pv, ph)}
        np.save(out / f"{a.tag}_lgb_val.npy", pv)
        np.save(out / f"{a.tag}_lgb_test.npy", pt)
        del tr, hv, m

    if "cat" in a.models:
        from catboost import CatBoostRanker, Pool
        gid = np.repeat(np.arange(len(d.ip["train"]) - 1), np.diff(d.ip["train"]))
        hid = np.repeat(np.arange(len(iph) - 1), np.diff(iph))
        tr = Pool(d.X["train"], label=d.y["train"], group_id=gid, baseline=d.margin)
        hv = Pool(d.X["hold"], label=yh, group_id=hid)
        m = CatBoostRanker(loss_function="YetiRank", iterations=a.rounds * 2, learning_rate=a.eta * 2, depth=a.depth,
                           task_type="GPU", random_seed=951, verbose=200, use_best_model=True, od_type="Iter", od_wait=200)
        m.fit(tr, eval_set=hv)
        pv, ph, pt = (zfeed(m.predict(d.X[p]), ip) for p, ip in (("val", ipv), ("hold", iph), ("test", ipt)))
        rep["cat"] = {"k": int(m.get_best_iteration() or 0), **score("cat", pv, ph)}
        np.save(out / f"{a.tag}_cat_val.npy", pv)
        np.save(out / f"{a.tag}_cat_test.npy", pt)

    json.dump(rep, open(out / f"{a.tag}_report.json", "w"), indent=1)
    log("TD2 DONE", a.tag)


if __name__ == "__main__":
    main()
