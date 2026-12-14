"""Общие кирпичи финального ансамбля: раскладка лент, z-оценка внутри ленты, официальный NDCG,
парная статистика, кросс-фит по пользователям, чтение TOML.

Все функции работают с «плоскими» массивами строк в порядке v2 (ленты лежат подряд,
лента f занимает строки indptr[f]:indptr[f+1]).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:  # numba даёт побитово тот же z-кернел, что в старом пакете avito_ranker
    import numba as nb

    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    nb = None
    HAVE_NUMBA = False

NOISE_FLOOR = 0.00096  # модельный шум, измеренный на нашем стенде (z' = Δ / sqrt(SE² + floor²))


# ----------------------------------------------------------------------------------------- layout
@dataclass(frozen=True)
class Layout:
    """Раскладка сплита: indptr[int64, n_feeds+1]."""

    indptr: np.ndarray

    @classmethod
    def from_sizes(cls, sizes) -> "Layout":
        sizes = np.asarray(sizes, np.int64)
        return cls(np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64))

    @property
    def sizes(self) -> np.ndarray:
        return np.diff(self.indptr)

    @property
    def offsets(self) -> np.ndarray:
        return self.indptr[:-1]

    @property
    def n_feeds(self) -> int:
        return len(self.indptr) - 1

    @property
    def n_rows(self) -> int:
        return int(self.indptr[-1])

    @property
    def feed_of_row(self) -> np.ndarray:
        return np.repeat(np.arange(self.n_feeds, dtype=np.int64), self.sizes)

    @property
    def row_in_feed(self) -> np.ndarray:
        return np.arange(self.n_rows, dtype=np.int64) - np.repeat(self.offsets, self.sizes)

    def feed_sum(self, x: np.ndarray) -> np.ndarray:
        """Сумма x по каждой ленте (float64); пустые ленты дают 0."""
        x = np.asarray(x, np.float64)
        cs = np.concatenate([[0.0], np.cumsum(x)])
        return cs[self.indptr[1:]] - cs[self.indptr[:-1]]

    def feed_mean(self, x: np.ndarray) -> np.ndarray:
        return self.feed_sum(x) / np.maximum(self.sizes, 1)

    def subset(self, feed_mask: np.ndarray) -> tuple["Layout", np.ndarray]:
        """Подраскладка из выбранных лент и маска строк, которые в неё попали."""
        feed_mask = np.asarray(feed_mask, bool)
        row_mask = np.repeat(feed_mask, self.sizes)
        return Layout.from_sizes(self.sizes[feed_mask]), row_mask


def load_layout(split_dir: str | Path) -> Layout:
    return Layout(np.asarray(np.load(Path(split_dir) / "feed_indptr.npy"), np.int64))


# ----------------------------------------------------------------------------------------- z-score
if HAVE_NUMBA:

    @nb.njit(parallel=True, cache=True)
    def _feed_rank_z(offsets, sizes, x):  # pragma: no cover - копия кернела avito_ranker.ensemble.zscore
        out = np.empty((len(x), 2), np.float32)
        for f in nb.prange(len(sizes)):
            o, m = offsets[f], sizes[f]
            v = x[o:o + m]
            r = np.argsort(np.argsort(v))
            mu = v.mean()
            sd = v.std() + 1e-9
            for k in range(m):
                out[o + k, 0] = r[k] / (m - 1) if m > 1 else 0.5
                out[o + k, 1] = (v[k] - mu) / sd
        return out


def feed_zscore(layout: Layout, x: np.ndarray, exact: bool = True) -> np.ndarray:
    """z = (x - mean) / (std + 1e-9) внутри ленты, float32.

    exact=True и есть numba → тот же float32-кернел, что у старого пакета (побитовое совпадение
    пулов). Иначе векторный numpy в float64 (отличия ~1e-7, порядок почти-ничьих может сдвинуться).
    """
    x = np.ascontiguousarray(np.asarray(x, np.float32))
    if len(x) != layout.n_rows:
        raise ValueError(f"{len(x)} scores for a layout of {layout.n_rows} rows")
    if exact and HAVE_NUMBA:
        return _feed_rank_z(layout.offsets, layout.sizes, x)[:, 1]
    x64 = x.astype(np.float64)
    sizes = np.maximum(layout.sizes, 1)
    mu = layout.feed_sum(x64) / sizes
    var = layout.feed_sum(x64 * x64) / sizes - mu * mu
    sd = np.sqrt(np.maximum(var, 0.0)) + 1e-9
    return ((x64 - np.repeat(mu, layout.sizes)) / np.repeat(sd, layout.sizes)).astype(np.float32)


# ----------------------------------------------------------------------------------------- NDCG
def _discounts(n: int) -> np.ndarray:
    return 1.0 / np.log2(np.arange(2, n + 2, dtype=np.float64))


if HAVE_NUMBA:

    @nb.njit(parallel=True, cache=True)
    def _ndcg_nb(indptr, scores, y, disc, cumdisc, idcg_cap):  # pragma: no cover
        nf = len(indptr) - 1
        out = np.empty(nf, np.float64)
        for f in nb.prange(nf):
            s, e = indptr[f], indptr[f + 1]
            m = e - s
            npos = 0
            for k in range(s, e):
                if y[k] > 0:
                    npos += 1
            if npos == 0:
                out[f] = 1.0
                continue
            # пессимистичные ничьи: ключ сортировки (-score, y): среди равных отрицательные выше
            key = np.empty(m, np.float64)
            for k in range(m):
                key[k] = -np.float64(scores[s + k])
            order = np.argsort(key, kind="mergesort")
            dcg = 0.0
            k = 0
            while k < m:
                j = k
                while j + 1 < m and key[order[j + 1]] == key[order[k]]:
                    j += 1
                # группа ничьих [k, j]: сначала отрицательные, затем положительные
                npos_g = 0
                for t in range(k, j + 1):
                    if y[s + order[t]] > 0:
                        npos_g += 1
                for t in range(j + 1 - npos_g, j + 1):
                    dcg += disc[t]
                k = j + 1
            ni = npos if idcg_cap <= 0 else min(npos, idcg_cap)
            out[f] = dcg / cumdisc[ni - 1]
        return out


def ndcg_per_feed(layout: Layout, scores: np.ndarray, y: np.ndarray, idcg_cap: int = 0,
                  backend: str = "auto") -> np.ndarray:
    """Официальный NDCG по каждой ленте (полный список, бинарные метки).

    - позиции считаются после сортировки по убыванию score, начиная с 1;
    - при равных score отрицательные идут ПЕРЕД положительными (пессимистичные ничьи);
    - лента без положительных = 1.0;
    - IDCG по всему списку (idcg_cap=0) или @cap (idcg_cap=30 — если «IDCG@30» в task.md буквален).
    """
    scores = np.asarray(scores, np.float32)
    y = np.asarray(y).astype(np.int8, copy=False)
    if not np.isfinite(scores).all():
        raise ValueError("scores contain NaN/inf")
    n = int(layout.sizes.max()) if layout.n_feeds else 0
    disc = _discounts(max(n, 1))
    cumdisc = np.cumsum(disc)
    if backend == "auto":
        backend = "numba" if HAVE_NUMBA else "numpy"
    if backend == "numba":
        return _ndcg_nb(layout.indptr, scores, y, disc, cumdisc, int(idcg_cap))
    fr = layout.feed_of_row
    order = np.lexsort((y, -scores.astype(np.float64), fr))
    pos = layout.row_in_feed  # позиции в отсортированном порядке совпадают с row_in_feed (ленты подряд)
    ys = y[order].astype(np.float64)
    dcg = np.bincount(fr, weights=ys * disc[pos], minlength=layout.n_feeds)
    npos = np.bincount(fr, weights=(y > 0).astype(np.float64), minlength=layout.n_feeds).astype(np.int64)
    ni = npos if idcg_cap <= 0 else np.minimum(npos, idcg_cap)
    idcg = np.where(ni > 0, cumdisc[np.maximum(ni - 1, 0)], 1.0)
    return np.where(npos > 0, dcg / idcg, 1.0)


# ----------------------------------------------------------------------------------------- stats
def paired(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None, floor: float = NOISE_FLOOR) -> dict:
    """Парное сравнение по лентам: Δ = mean(a - b), SE, z = Δ/SE, z' = Δ/sqrt(SE² + floor²)."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if mask is not None:
        a, b = a[mask], b[mask]
    d = a - b
    n = len(d)
    mean = float(d.mean()) if n else float("nan")
    se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {
        "n": n,
        "a": float(a.mean()) if n else float("nan"),
        "b": float(b.mean()) if n else float("nan"),
        "delta": mean,
        "se": se,
        "z": mean / se if se and se > 0 else 0.0,
        "z_prime": mean / float(np.sqrt(se ** 2 + floor ** 2)) if n > 1 else 0.0,
    }


def fmt_paired(p: dict) -> str:
    return (f"n={p['n']:>6} new={p['a']:.5f} base={p['b']:.5f} Δ={p['delta']:+.5f} ± {p['se']:.5f} "
            f"z={p['z']:+.2f} z'={p['z_prime']:+.2f}")


# ----------------------------------------------------------------------------------------- folds
def user_groups(user_id: np.ndarray) -> np.ndarray:
    """Группа для кросс-фита: user_id; user 0 (аноним) — каждая лента своя группа."""
    user_id = np.asarray(user_id, np.int64)
    g = user_id.copy()
    anon = user_id == 0
    # отрицательные id не пересекаются с реальными пользователями (id > 0)
    g[anon] = -1 - np.flatnonzero(anon)
    return g


def user_folds(user_id: np.ndarray, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Фолд каждой ленты: группы по пользователю (аноним = своя группа), баланс по числу лент
    (жадно: крупные группы первыми, в фолд с наименьшим числом лент; порядок равных — случайный)."""
    groups = user_groups(user_id)
    uniq, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    order = perm[np.argsort(-counts[perm], kind="stable")]
    load = np.zeros(n_folds, np.int64)
    fold_of_group = np.empty(len(uniq), np.int8)
    if len(uniq) and counts.max() == 1:  # быстрый путь: все группы по одной ленте
        fold_of_group[order] = (np.arange(len(uniq)) % n_folds).astype(np.int8)
    else:
        for gi in order:
            f = int(np.argmin(load))
            fold_of_group[gi] = f
            load[f] += counts[gi]
    return fold_of_group[inv]


# ----------------------------------------------------------------------------------------- misc
def load_toml(path: str | Path) -> dict:
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover
        import tomli as tomllib
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def resolve(path: str | Path, root: str | Path | None) -> Path:
    p = Path(os.path.expandvars(str(path))).expanduser()
    if not p.is_absolute() and root is not None:
        p = Path(root) / p
    return p


def save_npy(path: Path, x: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with open(tmp, "wb") as fh:
        np.save(fh, x)
    os.replace(tmp, path)


def regime_features(split_dir: str | Path, layout: Layout) -> tuple[np.ndarray, list[str]]:
    """Признаки режима ленты [n_feeds, 5]: log1p M, log1p H, is_anon, среднее f4, среднее f5 по ленте."""
    split_dir = Path(split_dir)
    M = layout.sizes.astype(np.float64)
    cols = [np.log1p(M)]
    hp = split_dir / "hist_indptr.npy"
    H = np.diff(np.load(hp, mmap_mode="r")).astype(np.float64) if hp.exists() else np.zeros_like(M)
    cols.append(np.log1p(H))
    up = split_dir / "user_id.npy"
    cols.append((np.load(up, mmap_mode="r") == 0).astype(np.float64) if up.exists() else np.zeros_like(M))
    fp = split_dir / "cand_f1_f5.npy"
    if fp.exists():
        f15 = np.load(fp, mmap_mode="r")
        for j in (3, 4):
            v = np.asarray(f15[:, j], np.float64)
            v = np.where(np.isfinite(v), v, 0.0)
            cols.append(layout.feed_mean(v))
    else:
        cols += [np.zeros_like(M), np.zeros_like(M)]
    return np.stack(cols, 1).astype(np.float32), ["log_M", "log_H", "is_anon", "f4_mean", "f5_mean"]
