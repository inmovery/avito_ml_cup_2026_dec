"""Синтетический мини-набор в формате avito_v2 для тестов и «сухого» прогона всей цепочки.

  python -m src.final.synthetic --out <каталог>   # создаёт memmap/, preds/, sample_submission.parquet, config.toml

Затем:  python -m src.final.members --config <каталог>/config.toml  (и далее blend, branches, write_submission).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.final.common import Layout


def _split(rng, n_feeds, n_users, emb_items, dim):
    sizes = rng.integers(3, 140, n_feeds)  # длины разные, как в данных
    L = Layout.from_sizes(sizes)
    n = L.n_rows
    users = rng.integers(1, n_users, n_feeds)
    users[rng.random(n_feeds) < 0.15] = 0
    feed_id = rng.choice(10 ** 7, n_feeds, replace=False) + 1
    item = np.concatenate([rng.choice(10 ** 6, m, replace=False) + 1 for m in sizes])
    rel = rng.normal(size=n).astype(np.float32)
    eidx = rng.integers(0, emb_items, n).astype(np.int32)
    eidx[rng.random(n) < 0.05] = -1
    hist = rng.integers(0, 300, n_feeds)
    f15 = rng.normal(size=(n, 5)).astype(np.float32)
    return L, dict(feed_id=feed_id, user_id=users, cand_item_id=item, cand_emb_idx=eidx,
                   hist_indptr=np.concatenate([[0], np.cumsum(hist)]).astype(np.int64),
                   cand_f1_f5=f15), rel


def make(out: str | Path, n_val=500, n_test=700, seed=0) -> Path:
    """Создаёт синтетику и config.toml; возвращает путь к config.toml."""
    out = Path(out)
    rng = np.random.default_rng(seed)
    dim, emb_items = 16, 4000
    emb = rng.normal(size=(emb_items, dim)).astype(np.float16)
    emb[1::2] = emb[0::2] + np.float16(0.05) * rng.normal(size=emb[1::2].shape).astype(np.float16)  # почти-дубли
    pre = {}
    for split, nf in (("val", n_val), ("test", n_test)):
        L, arrs, rel = _split(rng, nf, max(nf // 3, 5), emb_items, dim)
        d = out / "memmap" / split
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "feed_indptr.npy", L.indptr)
        for k, v in arrs.items():
            np.save(d / f"{k}.npy", v)
        np.save(d / "item_emb_fp16.npy", emb)
        if split == "val":
            p = 1 / (1 + np.exp(-(2.0 * rel - 3.0)))
            y = (rng.random(L.n_rows) < p).astype(np.int8)
            np.save(d / "cand_target_locked_full.npy", y)
            early = np.zeros(L.n_feeds, bool)
            early[: L.n_feeds // 2] = True
            np.savez(out / "memmap" / "val_meta.npz", early_mask=early, is_w4=rng.random(L.n_feeds) < 0.3)
        pre[split] = (L, rel)
    pd_ = out / "preds"
    pd_.mkdir(exist_ok=True)
    for split, (L, rel) in pre.items():
        for fam, k, scale in (("tB", 1, 1.8), ("tC", 2, 1.4), ("tD", 3, 1.2)):
            for s in range(k):
                x = rel + rng.normal(scale=scale, size=L.n_rows).astype(np.float32)
                if fam == "tD":
                    x = np.round(x, 1)  # квантованные скоры GBDT -> ничьи
                np.save(pd_ / f"{fam}_{s}_{split}.npy", x.astype(np.float32))
    # sample submission: тестовые ключи в перемешанном порядке
    L, _ = pre["test"]
    td = out / "memmap" / "test"
    fid = np.load(td / "feed_id.npy")[L.feed_of_row]
    iid = np.load(td / "cand_item_id.npy")
    o = rng.permutation(L.n_rows)
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"feed_id": fid[o].astype(np.int64), "item_id": iid[o].astype(np.int64),
                             "score": np.zeros(L.n_rows, np.float32)}), out / "sample_submission.parquet")
    q = lambda xs: "[" + ", ".join(f'"{x}"' for x in xs) + "]"  # noqa: E731
    fam_files = lambda fam, k, split: q([f"preds/{fam}_{s}_{split}.npy" for s in range(k)])  # noqa: E731
    cfg = f"""root = "{out.as_posix()}"
out_dir = "final"

[data]
memmap = "memmap"
sample_submission = "sample_submission.parquet"

[families.tB]
val = {fam_files("tB", 1, "val")}
test = {fam_files("tB", 1, "test")}

[families.tC]
val = {fam_files("tC", 2, "val")}
test = {fam_files("tC", 2, "test")}

[families.tD]
val = {fam_files("tD", 3, "val")}
test = {fam_files("tD", 3, "test")}

[blend]
base = "tD"
grid = [0.0, 0.1, 0.2, 0.3, 0.5]
max_other = 0.7

[branches]
threads = 2

[branches.stacker]
rounds = 40

[branches.rerank]
rounds = 40
"""
    (out / "config.toml").write_text(cfg, encoding="utf-8")
    return out / "config.toml"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    print(make(a.out, seed=a.seed))


if __name__ == "__main__":
    main()
