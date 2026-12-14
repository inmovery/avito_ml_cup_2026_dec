#!/usr/bin/env python3
"""L2 · Не просочилась ли позиция показа в val/test через нумерацию таблицы эмбеддингов (emb_idx)?

1) Как пронумерована таблица item_emb сплита: по item_id? по первому появлению в файле?
2) Внутри ленты: доля соседних (после сортировки) emb_idx с шагом 1 — признак того, что таблица
   строилась обходом кандидатов ленты.
3) Если такие серии есть: NDCG сортировки по emb_idx внутри «новых» кандидатов ленты (впервые
   встреченных в этой ленте) и профиль доли позитивов по относительной позиции в серии.
Та же логика для train, где позиция показа известна (cand_pos) — прямой контроль.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from unlocked_checks import ndcg_per_feed, log  # noqa: E402

import os as _os
from pathlib import Path as _P
_ROOT = _os.environ.get("AVITO_ROOT", str(_P(__file__).resolve().parents[2] / "data"))
_OLD = _os.environ.get("OLD_ROOT", "/workspace")
MM = f"{_ROOT}/memmap"
OUT = f"{_ROOT}/w3u"


def analyse(split, max_feeds=None):
    d = f"{MM}/{split}"
    ip = np.load(f"{d}/feed_indptr.npy")
    hip = np.load(f"{d}/hist_indptr.npy")
    n = len(ip) - 1 if max_feeds is None else min(max_feeds, len(ip) - 1)
    ce = np.asarray(np.load(f"{d}/cand_emb_idx.npy", mmap_mode="r")[: ip[n]]).astype(np.int64)
    ci = np.asarray(np.load(f"{d}/cand_item_id.npy", mmap_mode="r")[: ip[n]])
    he = np.asarray(np.load(f"{d}/hist_emb_idx.npy", mmap_mode="r")[: hip[n]]).astype(np.int64)
    R = {"split": split, "n_feeds": int(n)}
    # 1) нумерация vs item_id (по уникальным парам)
    m = ce >= 0
    u_idx, first = np.unique(ce[m], return_index=True)
    ids = ci[m][first]
    R["corr_idx_itemid_spearman"] = float(np.corrcoef(np.argsort(np.argsort(u_idx)), np.argsort(np.argsort(ids)))[0, 1])
    # первое появление индекса в порядке файла (кандидаты) vs сам индекс
    pos_first = first  # позиция строки первого появления
    R["corr_idx_firstrow_spearman"] = float(np.corrcoef(np.argsort(np.argsort(u_idx)), np.argsort(np.argsort(pos_first)))[0, 1])
    # 2) серии с шагом 1 внутри ленты
    steps1 = 0
    pairs = 0
    for f in range(n):
        s, e = ip[f], ip[f + 1]
        x = np.sort(ce[s:e][ce[s:e] >= 0])
        if len(x) > 1:
            dx = np.diff(x)
            steps1 += int((dx == 1).sum())
            pairs += len(dx)
    R["within_feed_step1_share"] = steps1 / max(pairs, 1)
    # 3) «новые» кандидаты: индекс впервые встречается в этой ленте (по порядку файла, кандидаты+история)
    seen_first_feed = np.full(int(max(ce.max(), he.max() if len(he) else 0)) + 2, -1, np.int64)
    row_feed = np.repeat(np.arange(n), np.diff(ip[: n + 1]))
    hrow_feed = np.repeat(np.arange(n), np.diff(hip[: n + 1]))
    # минимальный номер ленты, где индекс встречается (кандидат или история)
    allidx = np.concatenate([ce[ce >= 0], he[he >= 0]])
    allfeed = np.concatenate([row_feed[ce >= 0], hrow_feed[he >= 0]])
    o = np.lexsort((allfeed, allidx))
    ai, af = allidx[o], allfeed[o]
    st = np.flatnonzero(np.r_[True, ai[1:] != ai[:-1]])
    seen_first_feed[ai[st]] = af[st]
    is_new = (ce >= 0) & (seen_first_feed[np.maximum(ce, 0)] == row_feed)
    R["new_cand_share"] = float(is_new.mean())
    # порядок нумерации новых индексов vs номер ленты (обход по лентам?)
    R["corr_newidx_feedno_spearman"] = float(np.corrcoef(np.argsort(np.argsort(ce[is_new])), np.argsort(np.argsort(row_feed[is_new])))[0, 1]) if is_new.sum() > 10 else None
    return R, ip[: n + 1], ce, is_new, row_feed


def rel_rank_score(ce, is_new, ip):
    """Внутри ленты: ранг кандидата среди новых по возрастанию emb_idx (0 = первый), для остальных -1."""
    out = np.full(len(ce), -1.0)
    for f in range(len(ip) - 1):
        s, e = ip[f], ip[f + 1]
        nm = np.flatnonzero(is_new[s:e])
        if len(nm) > 1:
            r = np.argsort(np.argsort(ce[s:e][nm]))
            out[s + nm] = r / (len(nm) - 1)
    return out


def main():
    R = {}
    # train (контроль: позиция известна)
    Rt, ipt, cet, newt, rft = analyse("train", max_feeds=300_000)
    pos = np.asarray(np.load(f"{MM}/train/cand_pos.npy", mmap_mode="r")[: ipt[-1]]).astype(np.float64)
    rr = rel_rank_score(cet, newt, ipt)
    m = rr >= 0
    Rt["corr_relrank_pos_new"] = float(np.corrcoef(rr[m], pos[m])[0, 1]) if m.sum() > 10 else None
    R["train"] = Rt
    log("train", json.dumps(Rt))
    for split in ("val", "test"):
        Rs, ip, ce, new, rf = analyse(split)
        if split == "val":
            y = np.asarray(np.load(f"{MM}/val/cand_target_locked_full.npy")).astype(np.float64)
            rr = rel_rank_score(ce, new, ip)
            # профиль позитивов по относительной позиции среди новых
            m = rr >= 0
            bins = np.clip((rr[m] * 10).astype(int), 0, 9)
            Rs["pos_rate_by_relrank_decile"] = [float(y[m][bins == b].mean()) for b in range(10)]
            Rs["ndcg_relrank_asc"] = float(ndcg_per_feed(np.where(m, -rr, -2.0), y, ip).mean())
            Rs["ndcg_relrank_desc"] = float(ndcg_per_feed(np.where(m, rr, -2.0), y, ip).mean())
            Rs["ndcg_random"] = float(ndcg_per_feed(np.random.default_rng(1).random(len(y)), y, ip).mean())
        R[split] = Rs
        log(split, json.dumps(Rs))
    json.dump(R, open(f"{OUT}/l2_order_report.json", "w"), indent=1)
    log("DONE")


if __name__ == "__main__":
    main()
