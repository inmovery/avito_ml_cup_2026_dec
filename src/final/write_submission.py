"""Запись сабмита из построчных test-скоров (порядок v2) и проверка-«гейт».

write: скоры → разрыв float32-ничьих внутри ленты (сохраняющий порядок эпсилон: сортировка по
       (score, фиксированный случайный ключ), затем каждое следующее значение в ленте поднимается
       минимум до nextafter предыдущего) → join к sample_submission по (feed_id, item_id) с
       сохранением порядка строк sample → проверки (конечность, 2 904 806 строк, нет дублей, 0 ничьих)
       → parquet (feed_id int32, item_id int32, score float32, zstd).
       --mode rank пишет вместо скора ранг внутри ленты (0 = худший), как старый пакет.
gate:  печатает число строк, NaN/inf, дубли ключей, ничьи внутри лент, и, если дан --ref,
       корреляцию с эталонным сабмитом (Pearson по всем строкам, средний Spearman внутри ленты,
       доля лент с тем же топ-1).

  python -m src.final.write_submission write --scores data/final/selected_test.npy \
      --memmap data/memmap --sample sample_submission.parquet --out submissions/final.parquet [--ref old.parquet]
  python -m src.final.write_submission gate --sub submissions/final.parquet [--ref old.parquet]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

from src.final.common import HAVE_NUMBA, Layout, load_layout

N_TEST_ROWS = 2_904_806
TIE_SEED = 0

if HAVE_NUMBA:
    import numba as nb

    @nb.njit(cache=True)
    def _bump(vals, feeds):  # pragma: no cover
        for i in range(1, len(vals)):
            if feeds[i] == feeds[i - 1] and vals[i] <= vals[i - 1]:
                vals[i] = np.nextafter(vals[i - 1], np.float32(np.inf))
        return vals


def _bump_py(vals, feeds):
    bad = np.flatnonzero((feeds[1:] == feeds[:-1]) & (vals[1:] <= vals[:-1])) + 1
    if len(bad) == 0:
        return vals
    inf = np.float32(np.inf)
    i = int(bad[0])
    n = len(vals)
    while i < n:  # последовательный проход только с первой ничьей (дальше дёшево: сравнения numpy-скаляров)
        if feeds[i] == feeds[i - 1] and vals[i] <= vals[i - 1]:
            vals[i] = np.nextafter(vals[i - 1], inf)
        i += 1
    return vals


def break_ties(layout: Layout, score: np.ndarray, seed: int = TIE_SEED) -> np.ndarray:
    """float32-скор без ничьих внутри ленты, тот же порядок для различающихся значений.
    Ничьи разрываются фиксированным случайным ключом (seed) — детерминированно."""
    s = np.asarray(score, np.float32)
    if not np.isfinite(s).all():
        raise ValueError("scores contain NaN/inf")
    fr = layout.feed_of_row
    key = np.random.default_rng(seed).random(len(s))
    order = np.lexsort((key, s, fr))
    vals = s[order].copy()
    feeds = fr[order]
    vals = _bump(vals, feeds) if HAVE_NUMBA else _bump_py(vals, feeds)
    out = np.empty_like(s)
    out[order] = vals
    if not np.isfinite(out).all():
        raise ValueError("tie-break overflowed float32")
    return out


def within_feed_rank(layout: Layout, score: np.ndarray, seed: int = TIE_SEED) -> np.ndarray:
    """Ранг внутри ленты, 0 = худший, ничьи — по фиксированному случайному ключу (как старый пакет)."""
    s = np.asarray(score, np.float64)
    key = np.random.default_rng(seed).random(len(s))
    order = np.lexsort((key, s, layout.feed_of_row))
    r = np.empty(len(s), np.float32)
    r[order] = layout.row_in_feed
    return r


def count_ties(feed: np.ndarray, score: np.ndarray) -> tuple[int, int]:
    """(пар соседних равных значений внутри лент, лент с ничьими) — порядок строк любой."""
    o = np.lexsort((score, feed))
    f, s = feed[o], score[o]
    eq = (f[1:] == f[:-1]) & (s[1:] == s[:-1])
    return int(eq.sum()), int(len(np.unique(f[1:][eq])))


def _keys(feed_id: np.ndarray, item_id: np.ndarray) -> np.ndarray:
    feed_id = np.asarray(feed_id, np.int64)
    item_id = np.asarray(item_id, np.int64)
    for name, a in (("feed_id", feed_id), ("item_id", item_id)):
        if len(a) and (a.min() < 0 or a.max() >= 2 ** 31):
            raise ValueError(f"{name} outside int32 range")
    return (feed_id << 32) | item_id


def join_to_sample(feed_id_rows, item_id_rows, sample_feed, sample_item) -> np.ndarray:
    """Индекс строки v2 для каждой строки sample (порядок sample сохраняется). Падает, если ключи различаются."""
    ours = _keys(feed_id_rows, item_id_rows)
    theirs = _keys(sample_feed, sample_item)
    if len(ours) != len(theirs):
        raise ValueError(f"{len(ours)} scored rows, sample has {len(theirs)}")
    o = np.argsort(ours, kind="stable")
    so = ours[o]
    if np.any(so[1:] == so[:-1]):
        raise ValueError("duplicate (feed_id, item_id) in scored rows")
    pos = np.searchsorted(so, theirs)
    pos = np.minimum(pos, len(so) - 1)
    if not np.array_equal(so[pos], theirs):
        raise ValueError(f"{int((so[pos] != theirs).sum())} sample keys are not among the scored rows")
    idx = o[pos]
    if np.bincount(idx, minlength=len(ours)).max() != 1:
        raise ValueError("duplicate keys in the sample submission")
    return idx


def read_parquet_cols(path, cols):
    try:
        import pyarrow.parquet as pq

        t = pq.read_table(path, columns=cols)
        return {c: t.column(c).to_numpy() for c in cols}
    except ImportError:  # pragma: no cover
        import polars as pl

        df = pl.read_parquet(path, columns=cols)
        return {c: df[c].to_numpy() for c in cols}


def write_parquet(path: Path, feed_id, item_id, score) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        t = pa.table({"feed_id": pa.array(feed_id.astype(np.int32)), "item_id": pa.array(item_id.astype(np.int32)),
                      "score": pa.array(score.astype(np.float32))})
        pq.write_table(t, tmp, compression="zstd")
    except ImportError:  # pragma: no cover
        import polars as pl

        pl.DataFrame({"feed_id": feed_id.astype(np.int32), "item_id": item_id.astype(np.int32),
                      "score": score.astype(np.float32)}).write_parquet(tmp, compression="zstd")
    os.replace(tmp, path)


def gate(sub_path, ref_path=None, expected_rows: int | None = N_TEST_ROWS, log=print) -> dict:
    """Проверка готового файла. Возвращает словарь; failures > 0 — файл нельзя отправлять."""
    d = read_parquet_cols(sub_path, ["feed_id", "item_id", "score"])
    f, i, s = d["feed_id"], d["item_id"], d["score"]
    res = {"rows": int(len(f)), "dtypes": [str(f.dtype), str(i.dtype), str(s.dtype)],
           "nonfinite": int((~np.isfinite(s)).sum())}
    k = _keys(f, i)
    res["duplicate_keys"] = int(len(k) - len(np.unique(k)))
    res["tie_pairs"], res["feeds_with_ties"] = count_ties(f, s)
    res["feeds"] = int(len(np.unique(f)))
    fails = []
    if expected_rows is not None and res["rows"] != expected_rows:
        fails.append(f"rows {res['rows']} != {expected_rows}")
    if res["nonfinite"]:
        fails.append("NaN/inf scores")
    if res["duplicate_keys"]:
        fails.append("duplicate keys")
    if res["tie_pairs"]:
        fails.append("within-feed ties")
    if res["dtypes"] != ["int32", "int32", "float32"]:
        fails.append(f"dtypes {res['dtypes']}")
    if ref_path:
        r = read_parquet_cols(ref_path, ["feed_id", "item_id", "score"])
        idx = join_to_sample(r["feed_id"], r["item_id"], f, i)  # строка ref для каждой нашей строки
        rs = r["score"][idx].astype(np.float64)
        ss = s.astype(np.float64)
        res["pearson_ref"] = float(np.corrcoef(ss, rs)[0, 1])
        res.update(_rank_agreement(f, ss, rs))
    res["failures"] = fails
    log(f"[gate] {sub_path}")
    for key, v in res.items():
        log(f"  {key}: {v}")
    log(f"[gate] {'PASS' if not fails else 'FAIL: ' + '; '.join(fails)}")
    return res


def _rank_agreement(feed, a, b) -> dict:
    """Средний Spearman внутри ленты и доля лент с совпадающим топ-1."""
    o = np.argsort(feed, kind="stable")
    feed, a, b = feed[o], a[o], b[o]
    starts = np.flatnonzero(np.concatenate([[True], feed[1:] != feed[:-1]]))
    sizes = np.diff(np.concatenate([starts, [len(feed)]]))
    L = Layout.from_sizes(sizes)
    fr = L.feed_of_row

    def ranks(x):
        oo = np.lexsort((x, fr))
        r = np.empty(len(x), np.float64)
        r[oo] = L.row_in_feed
        return r

    ra, rb = ranks(a), ranks(b)
    m = np.repeat((sizes - 1) / 2.0, sizes)
    ca, cb = ra - m, rb - m
    num = L.feed_sum(ca * cb)
    den = np.sqrt(L.feed_sum(ca * ca) * L.feed_sum(cb * cb))
    ok = den > 0
    top_a = ra == np.repeat(sizes - 1, sizes)
    top_b = rb == np.repeat(sizes - 1, sizes)
    same_top = L.feed_sum(top_a & top_b) > 0
    return {"spearman_within_feed_mean": float((num[ok] / den[ok]).mean()) if ok.any() else float("nan"),
            "top1_agreement": float(same_top.mean())}


def write(scores_path, memmap, sample_path, out_path, mode="eps", ref=None, expected_rows=N_TEST_ROWS, log=print):
    memmap = Path(memmap)
    lt = load_layout(memmap / "test")
    score = np.asarray(np.load(scores_path), np.float32)
    if len(score) != lt.n_rows:
        raise ValueError(f"{scores_path}: {len(score)} rows, test has {lt.n_rows}")
    if expected_rows is not None and lt.n_rows != expected_rows:
        raise ValueError(f"test layout has {lt.n_rows} rows, expected {expected_rows}")
    if not np.isfinite(score).all():
        raise ValueError("test scores contain NaN/inf")
    feed_ids = np.asarray(np.load(memmap / "test" / "feed_id.npy"), np.int64)[lt.feed_of_row]
    item_ids = np.asarray(np.load(memmap / "test" / "cand_item_id.npy"), np.int64)
    final = within_feed_rank(lt, score) if mode == "rank" else break_ties(lt, score)
    # порядок внутри ленты должен совпасть с исходным для различающихся значений
    o = np.lexsort((final, lt.feed_of_row))
    same = lt.feed_of_row[o][1:] == lt.feed_of_row[o][:-1]
    if np.any(same & (score[o][1:] < score[o][:-1])):
        raise AssertionError("tie-break changed the order of distinct scores")
    tp, _ = count_ties(lt.feed_of_row, final)
    if tp:
        raise AssertionError(f"{tp} ties left after tie-break")
    smp = read_parquet_cols(sample_path, ["feed_id", "item_id"])
    idx = join_to_sample(feed_ids, item_ids, smp["feed_id"], smp["item_id"])
    out_f, out_i, out_s = smp["feed_id"].astype(np.int64), smp["item_id"].astype(np.int64), final[idx]
    assert np.array_equal(out_f, feed_ids[idx]) and np.array_equal(out_i, item_ids[idx])
    write_parquet(Path(out_path), out_f, out_i, out_s)
    log(f"[write] {out_path}: {len(out_s)} rows, mode={mode}")
    return gate(out_path, ref, expected_rows, log)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    w = sp.add_parser("write")
    w.add_argument("--scores", required=True, help="float32 .npy, порядок строк v2 test")
    w.add_argument("--memmap", default="data/memmap")
    w.add_argument("--sample", default="sample_submission.parquet")
    w.add_argument("--out", required=True)
    w.add_argument("--mode", choices=["eps", "rank"], default="eps")
    w.add_argument("--ref", default=None)
    w.add_argument("--expected-rows", type=int, default=N_TEST_ROWS)
    g = sp.add_parser("gate")
    g.add_argument("--sub", required=True)
    g.add_argument("--ref", default=None)
    g.add_argument("--expected-rows", type=int, default=N_TEST_ROWS)
    a = ap.parse_args(argv)
    if a.cmd == "write":
        res = write(a.scores, a.memmap, a.sample, a.out, a.mode, a.ref, a.expected_rows)
    else:
        res = gate(a.sub, a.ref, a.expected_rows)
    return 1 if res["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
