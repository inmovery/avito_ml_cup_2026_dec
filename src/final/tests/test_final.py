"""Тесты финального ансамбля на синтетике:  python -m pytest src/final/tests -q"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from src.final import common
from src.final.common import Layout, feed_zscore, ndcg_per_feed, paired, user_folds, user_groups
from src.final.members import (
    OldRecipe,
    build_oldrecipe_pkg,
    check_permutation,
    light_weight,
    package_layout,
    pkg_to_v2,
    pool_z,
)
from src.final.write_submission import break_ties, count_ties, join_to_sample, within_feed_rank


def rand_layout(rng, n_feeds=50, lo=1, hi=80):
    return Layout.from_sizes(rng.integers(lo, hi, n_feeds))


def rand_pkg2v2(rng, L):
    perm_f = rng.permutation(L.n_feeds)
    return np.concatenate([L.indptr[f] + rng.permutation(L.sizes[f]) for f in perm_f]).astype(np.int64)


# ----------------------------------------------------------------------------------------- pkg -> v2
def test_pkg_to_v2_roundtrip_and_layout():
    rng = np.random.default_rng(1)
    L = rand_layout(rng)
    m = rand_pkg2v2(rng, L)
    check_permutation(m, L.n_rows)
    x_v2 = rng.normal(size=L.n_rows).astype(np.float32)
    x_pkg = x_v2[m]                       # то, что пишет пакет
    assert np.array_equal(pkg_to_v2(x_pkg, m), x_v2)
    Lp = package_layout(m, L)
    assert Lp.n_rows == L.n_rows and sorted(Lp.sizes) == sorted(L.sizes)
    # каждая лента пакета = ровно одна лента v2
    fr_v2_of_pkg = L.feed_of_row[m]
    for f in range(Lp.n_feeds):
        assert len(np.unique(fr_v2_of_pkg[Lp.indptr[f]:Lp.indptr[f + 1]])) == 1


def test_pkg2v2_rejects_bad_mapping():
    rng = np.random.default_rng(2)
    L = rand_layout(rng)
    m = rand_pkg2v2(rng, L)
    bad = m.copy()
    bad[0] = bad[1]
    with pytest.raises(ValueError):
        check_permutation(bad, L.n_rows)
    # не по лентам подряд
    swap = m.copy()
    i, j = 0, L.n_rows - 1
    swap[i], swap[j] = swap[j], swap[i]
    if L.feed_of_row[m[i]] != L.feed_of_row[m[j]]:
        with pytest.raises(ValueError):
            package_layout(swap, L)


# ----------------------------------------------------------------------------------------- z-pooling
def test_zscore_numba_matches_numpy():
    rng = np.random.default_rng(3)
    L = rand_layout(rng)
    x = (rng.normal(size=L.n_rows) * 5 + 2).astype(np.float32)
    a = feed_zscore(L, x, exact=True)
    b = feed_zscore(L, x, exact=False)
    assert np.allclose(a, b, atol=2e-5)
    for f in range(L.n_feeds):
        seg = b[L.indptr[f]:L.indptr[f + 1]]
        if len(seg) > 1:
            assert abs(seg.mean()) < 1e-4 and abs(seg.std() - 1) < 1e-3
    # константная лента -> нули
    Lc = Layout.from_sizes([4])
    assert np.all(feed_zscore(Lc, np.ones(4, np.float32)) == 0)


def test_oldrecipe_pool_and_admixture_rule(tmp_path):
    rng = np.random.default_rng(4)
    L = Layout.from_sizes(np.r_[rng.integers(2, 49, 20), rng.integers(50, 90, 20)])
    m = rand_pkg2v2(rng, L)
    Lp = package_layout(m, L)
    full, light = ["a", "b", "c"], ["p", "q"]
    rel = rng.normal(size=L.n_rows).astype(np.float32)
    data_v2 = {}
    for name in full + light:
        for b in ("finetuned", "train_only"):
            x = (rel + rng.normal(size=L.n_rows)).astype(np.float32)
            data_v2[(name, b)] = x
            fn = f"nn_{name}_T_val_oof.npy" if b == "finetuned" else f"nn_{name}_trainonly_val.npy"
            np.save(tmp_path / fn, x[m])
    rec = OldRecipe(dir=tmp_path, finetune_tag="T", full_view=full, popularity_light=light)
    res = build_oldrecipe_pkg(rec, Lp, "val")
    got = pkg_to_v2(res["final"], m)

    # эталон в порядке v2, float64
    def z(x):
        return feed_zscore(L, x, exact=False).astype(np.float64)

    w = np.where(np.repeat(L.sizes, L.sizes) >= 50, 0.2, 0.4)
    br = {}
    for b in ("finetuned", "train_only"):
        pf = np.mean([z(data_v2[(n, b)]) for n in full], 0)
        pl = np.mean([z(data_v2[(n, b)]) for n in light], 0)
        br[b] = (1 - w) * z(pf) + w * z(pl)
    ref = 0.5 * z(br["finetuned"]) + 0.5 * z(br["train_only"])
    assert np.allclose(got, ref, atol=1e-4)
    # правило 0.4 / 0.2 по строкам
    wl = light_weight(L, 0.2, 0.4, 50)
    assert wl.dtype == np.float32
    assert np.all(wl[np.repeat(L.sizes < 50, L.sizes)] == np.float32(0.4))
    assert np.all(wl[np.repeat(L.sizes >= 50, L.sizes)] == np.float32(0.2))
    assert light_weight(L, 0.2, None, None) == 0.2
    # pool_z — это mean по z
    arrs = [data_v2[(n, "finetuned")] for n in full]
    assert np.allclose(pool_z(L, arrs), np.mean([feed_zscore(L, a) for a in arrs], 0))


# ----------------------------------------------------------------------------------------- NDCG
def test_ndcg_pessimistic_ties_by_hand():
    L = Layout.from_sizes([3, 3, 2, 4])
    s = np.array([1, 1, 0, 3, 2, 1, 5, 5, 0.5, 0.5, 0.5, 0.1], np.float32)
    y = np.array([1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0], np.int8)
    for be in (["numpy", "numba"] if common.HAVE_NUMBA else ["numpy"]):
        nd = ndcg_per_feed(L, s, y, backend=be)
        assert nd[0] == pytest.approx(1 / math.log2(3))          # позитив в ничьей ставится вторым
        assert nd[1] == 1.0                                      # нет позитивов
        assert nd[2] == pytest.approx(1 / math.log2(3))
        # лента 4: три ничьих 0.5 (1 нег, 2 поз) -> поз на местах 2 и 3
        ideal = 1 + 1 / math.log2(3)
        assert nd[3] == pytest.approx((1 / math.log2(3) + 1 / math.log2(4)) / ideal)
    # cap IDCG@k
    L1 = Layout.from_sizes([40])
    y1 = np.zeros(40, np.int8)
    y1[:35] = 1
    s1 = np.arange(40, 0, -1).astype(np.float32)
    assert ndcg_per_feed(L1, s1, y1)[0] == pytest.approx(1.0)
    assert ndcg_per_feed(L1, s1, y1, idcg_cap=30)[0] > 1.0


def test_ndcg_backends_agree_and_match_eval_ndcg_without_ties():
    rng = np.random.default_rng(5)
    L = rand_layout(rng, 200)
    y = (rng.random(L.n_rows) < 0.1).astype(np.int8)
    s_ties = np.round(rng.normal(size=L.n_rows), 1).astype(np.float32)
    if common.HAVE_NUMBA:
        assert np.allclose(ndcg_per_feed(L, s_ties, y, backend="numba"), ndcg_per_feed(L, s_ties, y, backend="numpy"))
    s = rng.normal(size=L.n_rows).astype(np.float32)
    from src.eval_ndcg import compute_feed_ndcg

    item = np.arange(L.n_rows)
    ref = compute_feed_ndcg(s, y, item, L.indptr)
    assert np.allclose(ndcg_per_feed(L, s, y), ref)
    # пессимистичные ничьи никогда не лучше разрыва по item_id
    assert np.all(ndcg_per_feed(L, s_ties, y) <= compute_feed_ndcg(s_ties, y, item, L.indptr) + 1e-12)


def test_paired_zprime():
    a = np.array([0.5, 0.6, 0.7, 0.8])
    b = a - 0.01
    p = paired(a, b)
    assert p["delta"] == pytest.approx(0.01)
    assert p["z_prime"] == pytest.approx(0.01 / 0.00096, rel=1e-3)


# ----------------------------------------------------------------------------------------- folds
def test_user_folds_group_integrity_and_balance():
    rng = np.random.default_rng(6)
    users = rng.integers(1, 300, 5000)
    users[rng.random(5000) < 0.2] = 0
    folds = user_folds(users, 5, seed=0)
    for u in np.unique(users[users > 0]):
        assert len(np.unique(folds[users == u])) == 1
    cnt = np.bincount(folds, minlength=5)
    assert cnt.min() > 0.9 * cnt.max()
    assert len(np.unique(folds[users == 0])) == 5                  # анонимы — каждый своя группа
    g = user_groups(users)
    assert len(np.unique(g[users == 0])) == (users == 0).sum()
    assert not np.isin(g[users == 0], users).any()
    assert np.array_equal(folds, user_folds(users, 5, seed=0))      # детерминизм


# ----------------------------------------------------------------------------------------- ties / join
def test_break_ties_keeps_order_and_removes_ties():
    rng = np.random.default_rng(7)
    L = rand_layout(rng, 300, 1, 120)
    s = np.round(rng.normal(size=L.n_rows), 1).astype(np.float32)
    s[:50] = 1e30
    t = break_ties(L, s)
    assert t.dtype == np.float32 and np.isfinite(t).all()
    assert count_ties(L.feed_of_row, t)[0] == 0
    assert count_ties(L.feed_of_row, s)[0] > 0
    fr = L.feed_of_row
    o = np.lexsort((t, fr))
    same = fr[o][1:] == fr[o][:-1]
    assert not np.any(same & (s[o][1:] < s[o][:-1]))               # порядок различных значений сохранён
    assert np.array_equal(t, break_ties(L, s))                       # детерминизм
    from src.final import write_submission as ws

    o2 = np.lexsort((rng.random(len(s)), s, fr))
    a = ws._bump_py(s[o2].copy(), fr[o2])
    if common.HAVE_NUMBA:
        assert np.array_equal(a, ws._bump(s[o2].copy(), fr[o2]))
    r = within_feed_rank(L, s)
    assert count_ties(fr, r)[0] == 0


def test_join_to_sample_keeps_sample_order():
    rng = np.random.default_rng(8)
    feed = np.repeat(np.arange(10, 20), 7)
    item = np.tile(np.arange(100, 107), 10)
    o = rng.permutation(len(feed))
    idx = join_to_sample(feed, item, feed[o], item[o])
    assert np.array_equal(idx, o)
    with pytest.raises(ValueError):
        join_to_sample(feed, item, feed[o][:-1], item[o][:-1])
    bad_item = item.copy()
    bad_item[1] = bad_item[0]
    with pytest.raises(ValueError):
        join_to_sample(feed, bad_item, feed, item)
    other = item[o].copy()
    other[0] = 999
    with pytest.raises(ValueError):
        join_to_sample(feed, item, feed[o], other)


# ----------------------------------------------------------------------------------------- stitching
def test_stitch_top_monotone():
    from src.final.branches import pool_rank, stitch_top

    rng = np.random.default_rng(9)
    L = rand_layout(rng, 100, 1, 90)
    pool = feed_zscore(L, rng.normal(size=L.n_rows).astype(np.float32))
    rank = pool_rank(L, pool)
    top = rank < 30
    new = rng.normal(size=top.sum()).astype(np.float32)
    out = stitch_top(L, pool, top, new)
    assert np.array_equal(out[~top], pool[~top])
    fr = L.feed_of_row
    for f in range(L.n_feeds):
        sl = slice(L.indptr[f], L.indptr[f + 1])
        t, o = out[sl][top[sl]], out[sl][~top[sl]]
        if len(o):
            assert t.min() > o.max()
        assert len(np.unique(t)) == len(t)
    # порядок топа = порядок new
    ft = fr[top]
    nt = out[top]
    for f in np.unique(ft):
        mm = ft == f
        assert np.array_equal(np.argsort(nt[mm]), np.argsort(new[mm], kind="stable")) or len(np.unique(new[mm])) < mm.sum()


def test_gate_gradient():
    from src.final.branches import Gate

    rng = np.random.default_rng(10)
    L = Layout.from_sizes(rng.integers(3, 20, 15))
    K, R = 3, 4
    Z = rng.normal(size=(K, L.n_rows))
    y = (rng.random(L.n_rows) < 0.3).astype(np.float64)
    y[L.indptr[:-1]] = 1
    Rf = rng.normal(size=(L.n_feeds, R))
    th = rng.normal(size=R * K + K + 1) * 0.3
    f0, g = Gate.loss_grad(th, Rf, Z, y, L, 0.01)
    num = np.zeros_like(th)
    for i in range(len(th)):
        e = np.zeros_like(th)
        e[i] = 1e-6
        num[i] = (Gate.loss_grad(th + e, Rf, Z, y, L, 0.01)[0] - Gate.loss_grad(th - e, Rf, Z, y, L, 0.01)[0]) / 2e-6
    assert np.allclose(g, num, atol=1e-6)


def test_simplex_grid():
    from src.final.blend import simplex_grid

    W = simplex_grid(3, (0, 0.1, 0.2, 0.5), 0.6)
    assert np.allclose(W[0], [1, 0, 0, 0])
    assert np.allclose(W.sum(1), 1)
    assert (W[:, 1:].sum(1) <= 0.6 + 1e-9).all() and (W >= 0).all()


# ----------------------------------------------------------------------------------------- end-to-end
def test_end_to_end_synthetic(tmp_path):
    from src.final import blend, branches, members, synthetic, write_submission
    from src.final.common import load_toml

    cfg_path = synthetic.make(tmp_path / "syn", n_val=400, n_test=500)
    members.main(["--config", str(cfg_path)])
    out = tmp_path / "syn" / "final"
    pools = {p.name for p in (out / "pools").glob("*_val.npy")}
    assert pools == {"oldrecipe_ft_val.npy", "oldrecipe_to_val.npy", "oldrecipe_val.npy", "old_gen2_val.npy",
                     "tC_val.npy", "tD_val.npy"}
    cfg = load_toml(cfg_path)
    rep = blend.run(cfg, tmp_path / "syn")
    assert rep["families"][0] == "oldrecipe"
    assert set(rep["families"]) == {"oldrecipe", "old_gen2", "tC", "tD"}
    rb = branches.run(cfg, tmp_path / "syn")
    assert set(rb) == {"stacker", "gate", "mmr", "rerank"}
    sel = json.load(open(out / "selected.json"))
    assert sel["selected"] in ("pool", "stacker", "gate", "mmr", "rerank")
    sub = tmp_path / "syn" / "sub.parquet"
    n_test = int(np.load(tmp_path / "syn" / "memmap" / "test" / "feed_indptr.npy")[-1])
    res = write_submission.write(out / "selected_test.npy", tmp_path / "syn" / "memmap",
                                 tmp_path / "syn" / "sample_submission.parquet", sub,
                                 expected_rows=n_test, ref=str(tmp_path / "syn" / "sample_submission.parquet"))
    assert res["failures"] == [] and res["rows"] == n_test and res["tie_pairs"] == 0
    # ключи и порядок как у sample
    import pyarrow.parquet as pq

    a = pq.read_table(sub).to_pydict()
    b = pq.read_table(tmp_path / "syn" / "sample_submission.parquet").to_pydict()
    assert a["feed_id"] == b["feed_id"] and a["item_id"] == b["item_id"]
    # rank-режим тоже проходит гейт
    res2 = write_submission.write(out / "blend" / "blend_test.npy", tmp_path / "syn" / "memmap",
                                  tmp_path / "syn" / "sample_submission.parquet", tmp_path / "syn" / "sub_rank.parquet",
                                  mode="rank", expected_rows=n_test)
    assert res2["failures"] == []
