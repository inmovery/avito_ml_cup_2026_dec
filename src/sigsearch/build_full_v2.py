"""sigsearch.build_full_v2 · сигналы v2 (local18, srctype, comp) на ВСЕХ строках train / val / test в плоском порядке.

Нужны как дополнительные входы гибридного студента старого рецепта («студент v2+»): пакет avito_ranker читает
входы из feature_cache/<split>/<name>.npy, по одной колонке float32 на файл, в порядке строк flat (он совпадает
с порядком memmap v2). Признаки без меток и без счётчиков, поэтому утечки на train-строках нет.

Запуск:  SIG_CACHE=/data/full_tmp python -m src.sigsearch.build_full_v2 --out /data/full_v2 [--chunk 250000]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from . import build as B
from .common import CACHE, MM, Part, log

GROUPS = ("new_local18", "re_srctype", "re_comp")


def safe(name: str) -> str:
    return "v2_" + name.replace(":", "_").replace("/", "_")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/full_v2")
    ap.add_argument("--chunk", type=int, default=250_000)
    ap.add_argument("--splits", default="val,test,train")
    ap.add_argument("--chunks", default="", help="a:b — только эти номера кусков; пишет out/<split>/chunks/c<i>.npy (для merge)")
    ap.add_argument("--merge", action="store_true", help="собрать out/<split>/chunks/* в колонки")
    a = ap.parse_args()
    if a.merge:
        return merge(Path(a.out), a.splits.split(","), a.chunk)
    out = Path(a.out)
    CACHE.mkdir(parents=True, exist_ok=True)
    for split in a.splits.split(","):
        ip = np.load(MM / split / "feed_indptr.npy")
        n_feeds, n_rows = len(ip) - 1, int(ip[-1])
        done = out / split / "DONE"
        if done.exists():
            log(f"{split}: already done")
            continue
        (out / split).mkdir(parents=True, exist_ok=True)
        embs = {split: B.load_emb(split)}
        mm = {}
        lo, hi = (int(v) for v in a.chunks.split(":")) if a.chunks else (0, 10 ** 9)
        for c0 in range(0, n_feeds, a.chunk):
            if not (lo <= c0 // a.chunk < hi):
                continue
            c1 = min(n_feeds, c0 + a.chunk)
            nm = f"{split}_c{c0 // a.chunk}"
            p = Part(nm, split, np.arange(c0, c1))
            parts = {nm: p}
            B.fam_local18(parts, embs)
            B.fam_gpu_hist(parts, embs)
            r0 = int(ip[c0])
            if a.chunks:
                import json
                cols, nms = [], []
                for g in GROUPS:
                    x = np.load(CACHE / f"{nm}__{g}.npy")
                    cols.append(x)
                    nms += json.load(open(CACHE / f"names__{g}.json"))
                    (CACHE / f"{nm}__{g}.npy").unlink()
                (out / split / "chunks").mkdir(parents=True, exist_ok=True)
                np.save(out / split / "chunks" / f"c{c0 // a.chunk}.npy", np.hstack(cols).astype(np.float32))
                json.dump(nms, open(out / split / "chunks" / "names.json", "w"))
                log(f"{split}: chunk {c0 // a.chunk} saved")
                continue
            for g in GROUPS:
                x = np.load(CACHE / f"{nm}__{g}.npy")
                names = B.COLS[g] if g in B.COLS else None
                if names is None:
                    import json
                    names = json.load(open(CACHE / f"names__{g}.json"))
                for j, n in enumerate(names):
                    f = safe(n)
                    if f not in mm:
                        mm[f] = np.lib.format.open_memmap(out / split / f"{f}.npy", mode="w+", dtype=np.float32, shape=(n_rows,))
                    mm[f][r0:r0 + p.n_rows] = x[:, j]
                (CACHE / f"{nm}__{g}.npy").unlink()
            log(f"{split}: feeds {c0:,}-{c1:,} of {n_feeds:,} done")
        if a.chunks:
            continue
        for v in mm.values():
            v.flush()
        done.write_text(f"{n_rows} rows, {len(mm)} columns\n")
        log(f"{split}: wrote {len(mm)} columns x {n_rows:,} rows")
        del embs
    log("FULL V2 DONE")


def merge(out: Path, splits, chunk: int) -> None:
    import json
    for split in splits:
        ip = np.load(MM / split / "feed_indptr.npy")
        n_feeds, n_rows = len(ip) - 1, int(ip[-1])
        names = json.load(open(out / split / "chunks" / "names.json"))
        mm = {n: np.lib.format.open_memmap(out / split / f"{safe(n)}.npy", mode="w+", dtype=np.float32, shape=(n_rows,)) for n in names}
        for i, c0 in enumerate(range(0, n_feeds, chunk)):
            x = np.load(out / split / "chunks" / f"c{i}.npy")
            r0, r1 = int(ip[c0]), int(ip[min(n_feeds, c0 + chunk)])
            assert x.shape == (r1 - r0, len(names)), (i, x.shape, r1 - r0)
            for j, n in enumerate(names):
                mm[n][r0:r1] = x[:, j]
        for v in mm.values():
            v.flush()
        (out / split / "DONE").write_text(f"{n_rows} rows, {len(names)} columns\n")
        log(f"merge {split}: {len(names)} columns x {n_rows:,} rows")


if __name__ == "__main__":
    main()
