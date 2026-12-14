"""sigsearch · общие утилиты стенда перебора гипотез по сигналам (avito_v2).

Стенд отвечает на вопрос «добавляет ли семейство признаков качество базе v2» честным способом:
модель (XGBoost rank:ndcg, GPU) обучается на выборке train с этим семейством и без него, сравнение —
парное по лентам на val (ранняя / поздняя половины), на отложенных «случайных» лентах train и на
«устаревшем» val (признаки-счётчики пересчитаны с лагом, как на test).
"""
from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from numba import njit, prange

# Пути: данные проекта — AVITO_ROOT (по умолчанию <репозиторий>/data); артефакты старого проекта — OLD_ROOT
# (на томе RunPod это /workspace; на других машинах их нет, и стенд их пропускает).
REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("AVITO_ROOT", str(REPO / "data")))
OLD_ROOT = Path(os.environ.get("OLD_ROOT", "/workspace"))
MM = ROOT / "memmap"
OLD_X9 = Path(os.environ.get("OLD_X9", str(OLD_ROOT / "feat9/full/x9")))
OLD_PREP = Path(os.environ.get("OLD_PREP", str(OLD_ROOT / "prep")))
PRANDOM = Path(os.environ.get("PRANDOM", str(OLD_ROOT / "feat/train_prandom.npy")))
OLD_CANON = OLD_ROOT / "canonical"
OLD_MEMBERS = OLD_ROOT / "r395/stage10/members10"
CACHE = Path(os.environ.get("SIG_CACHE", "/root/sig"))
OUT = ROOT / "sig"
T0 = time.time()


def log(*a) -> None:
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


def msk_day(ts: np.ndarray) -> np.ndarray:
    return (np.asarray(ts, np.int64) + 3 * 3600) // 86400


def block_index(indptr: np.ndarray, feeds: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Плоский индекс строк выбранных лент + компактный indptr + начала и длины блоков."""
    starts = np.asarray(indptr[feeds], np.int64)
    lens = np.asarray(indptr[feeds + 1], np.int64) - starts
    cptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    idx = np.repeat(starts - cptr[:-1], lens) + np.arange(int(cptr[-1]), dtype=np.int64)
    return idx, cptr, starts, lens


def gather_blocks(path: Path, starts: np.ndarray, lens: np.ndarray, threads: int = 16) -> np.ndarray:
    """Читает блоки строк [starts[i], starts[i]+lens[i]) из .npy через pread в несколько потоков."""
    mm = np.load(path, mmap_mode="r")
    shape, dtype, offset = mm.shape, mm.dtype, int(mm.offset)
    del mm
    rowbytes = int(dtype.itemsize * (np.prod(shape[1:], dtype=np.int64) if len(shape) > 1 else 1))
    starts = np.asarray(starts, np.int64)
    lens = np.asarray(lens, np.int64)
    n = int(lens.sum())
    out = np.empty((n,) + tuple(shape[1:]), dtype=dtype)
    if n == 0:
        return out
    buf = memoryview(out).cast("B")
    cpos = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    fd = os.open(str(path), os.O_RDONLY)

    def work(a: int, b: int) -> None:
        for i in range(a, b):
            ln = int(lens[i]) * rowbytes
            if ln == 0:
                continue
            o = int(cpos[i]) * rowbytes
            fo = offset + int(starts[i]) * rowbytes
            got = 0
            while got < ln:
                r = os.preadv(fd, [buf[o + got:o + ln]], fo + got)
                if r <= 0:
                    raise IOError(f"short read in {path} at {fo + got}")
                got += r

    nb = len(lens)
    step = max(1, nb // (threads * 16))
    try:
        with ThreadPoolExecutor(threads) as ex:
            futs = [ex.submit(work, a, min(nb, a + step)) for a in range(0, nb, step)]
            for f in futs:
                f.result()
    finally:
        os.close(fd)
    return out


@njit(parallel=True, cache=True)
def ndcg_feeds(score: np.ndarray, y: np.ndarray, indptr: np.ndarray) -> np.ndarray:
    """Официальный NDCG по лентам: полный DCG / полный IDCG, при равных score негативы раньше позитивов."""
    n = len(indptr) - 1
    out = np.empty(n, np.float64)
    for f in prange(n):
        s = indptr[f]
        e = indptr[f + 1]
        m = e - s
        npos = 0
        for i in range(s, e):
            if y[i] > 0:
                npos += 1
        if npos == 0:
            out[f] = 1.0
            continue
        yy = y[s:e]
        i1 = np.argsort(yy, kind="mergesort")
        sc = np.empty(m, np.float64)
        for k in range(m):
            sc[k] = -float(score[s + i1[k]])
        i2 = np.argsort(sc, kind="mergesort")
        dcg = 0.0
        for r in range(m):
            if yy[i1[i2[r]]] > 0:
                dcg += 1.0 / math.log2(r + 2.0)
        idcg = 0.0
        for r in range(npos):
            idcg += 1.0 / math.log2(r + 2.0)
        out[f] = dcg / idcg
    return out


@njit(parallel=True, cache=True)
def feed_z_nan(x: np.ndarray, indptr: np.ndarray) -> np.ndarray:
    """Z-оценка внутри ленты по непропущенным значениям; NaN остаётся NaN."""
    n = len(indptr) - 1
    out = np.empty(len(x), np.float32)
    for f in prange(n):
        s = indptr[f]
        e = indptr[f + 1]
        c = 0
        s1 = 0.0
        for i in range(s, e):
            v = x[i]
            if not np.isnan(v):
                c += 1
                s1 += v
        if c < 2:
            for i in range(s, e):
                out[i] = np.float32(0.0) if not np.isnan(x[i]) else np.float32(np.nan)
            continue
        mu = s1 / c
        s2 = 0.0
        for i in range(s, e):
            v = x[i]
            if not np.isnan(v):
                s2 += (v - mu) * (v - mu)
        sd = math.sqrt(s2 / c)
        for i in range(s, e):
            v = x[i]
            if np.isnan(v):
                out[i] = np.float32(np.nan)
            elif sd > 1e-9:
                out[i] = np.float32((v - mu) / sd)
            else:
                out[i] = np.float32(0.0)
    return out


def feed_z(x: np.ndarray, indptr: np.ndarray) -> np.ndarray:
    return feed_z_nan(np.ascontiguousarray(x, np.float64), np.ascontiguousarray(indptr, np.int64))


def paired(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    n = len(d)
    if n < 2:
        return {"n": int(n), "mean": float("nan"), "base": float("nan"), "delta": float("nan"), "se": float("nan"), "z": 0.0}
    se = float(d.std(ddof=1) / math.sqrt(n))
    return {"n": int(n), "mean": float(np.mean(a)), "base": float(np.mean(b)), "delta": float(d.mean()), "se": se,
            "z": float(d.mean() / se) if se > 0 else 0.0}


class Part:
    """Компактная часть данных: набор лент одного сплита, все массивы собраны в RAM подряд по лентам."""

    def __init__(self, name: str, split: str, feeds: Optional[np.ndarray] = None):
        self.name = name
        self.split = split
        d = MM / split
        ip = np.load(d / "feed_indptr.npy")
        hp = np.load(d / "hist_indptr.npy")
        self.feeds = np.arange(len(ip) - 1, dtype=np.int64) if feeds is None else np.asarray(feeds, np.int64)
        self.rows_idx, self.indptr, self._cs, self._cl = block_index(ip, self.feeds)
        _, self.hindptr, self._hs, self._hl = block_index(hp, self.feeds)
        self.n_feeds = len(self.feeds)
        self.n_rows = int(self.indptr[-1])
        self.lens = np.diff(self.indptr)
        self.row_feed = np.repeat(np.arange(self.n_feeds, dtype=np.int64), self.lens)
        self.user = np.load(d / "user_id.npy")[self.feeds].astype(np.int64)
        self.ts = np.load(d / "feed_ts.npy")[self.feeds].astype(np.int64)
        self.day = msk_day(self.ts)
        self._c: Dict[str, np.ndarray] = {}

    def cand(self, name: str) -> np.ndarray:
        if name not in self._c:
            self._c[name] = gather_blocks(MM / self.split / f"{name}.npy", self._cs, self._cl)
        return self._c[name]

    def hist(self, name: str) -> np.ndarray:
        k = "h:" + name
        if k not in self._c:
            self._c[k] = gather_blocks(MM / self.split / f"{name}.npy", self._hs, self._hl)
        return self._c[k]

    def feedarr(self, name: str) -> np.ndarray:
        k = "f:" + name
        if k not in self._c:
            a = np.load(MM / self.split / f"{name}.npy", mmap_mode="r")
            self._c[k] = np.ascontiguousarray(a[self.feeds])
        return self._c[k]

    def rowfile(self, path: Path) -> np.ndarray:
        """Построчный файл в порядке строк сплита (fresh_lf, x9 старого проекта и т.п.)."""
        return gather_blocks(path, self._cs, self._cl)

    @property
    def item(self) -> np.ndarray:
        return self.cand("cand_item_id")

    @property
    def target(self) -> np.ndarray:
        nm = "cand_target" if self.split == "train" else "cand_target_locked_full"
        return self.cand(nm)

    def drop_cache(self) -> None:
        self._c.clear()


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


def load_columns() -> Dict[str, list]:
    """Список колонок по группам: columns.json плюс файлы names__<группа>.json (их пишут параллельные процессы)."""
    cols: Dict[str, list] = {}
    f = CACHE / "columns.json"
    if f.exists():
        try:
            cols.update(json.load(open(f, encoding="utf-8")))
        except Exception:  # noqa
            pass
    for g in sorted(CACHE.glob("names__*.json")):
        cols[g.stem[len("names__"):]] = json.load(open(g, encoding="utf-8"))
    return cols
