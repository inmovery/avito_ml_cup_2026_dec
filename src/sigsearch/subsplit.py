"""Срез train по дням для предобучения кодировщика истории без утечки.

Строки стенда берутся из лент 17–19.09; кодировщик учится только на историях лент 6–13.09.
Снимок истории ранней ленты не может содержать событий из более поздних лент, поэтому кодировщик
не видел кликов строк стенда. Пишет memmap/<out> только с файлами, которые читает tE_pretrain.

Запуск: python -m src.sigsearch.subsplit --out train_early
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from .common import MM, log, msk_day


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="train_early")
    ap.add_argument("--n-days", type=int, default=8)
    args = ap.parse_args()
    src = MM / "train"
    dst = MM / args.out
    dst.mkdir(parents=True, exist_ok=True)
    day = msk_day(np.load(src / "feed_ts.npy"))
    ud, cnt = np.unique(day, return_counts=True)
    main_days = ud[cnt > 1000][: args.n_days]
    feeds = np.flatnonzero(np.isin(day, main_days))
    hp = np.load(src / "hist_indptr.npy")
    starts, ends = hp[feeds], hp[feeds + 1]
    lens = ends - starts
    new_hp = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    idx = np.repeat(starts - new_hp[:-1], lens) + np.arange(int(new_hp[-1]), dtype=np.int64)
    np.save(dst / "hist_indptr.npy", new_hp)
    for f in ("hist_item_id", "hist_cat_id", "hist_emb_idx", "hist_event_type", "hist_source"):
        a = np.load(src / f"{f}.npy", mmap_mode="r")
        np.save(dst / f"{f}.npy", np.asarray(a[idx]))
        log(f"subsplit {f}")
    for f in ("user_id", "feed_id", "feed_ts"):
        np.save(dst / f"{f}.npy", np.load(src / f"{f}.npy")[feeds])
    for f in ("item_emb_fp16.npy", "item_emb_valid.npy"):
        if not (dst / f).exists():
            os.symlink(src / f, dst / f)
    log(f"subsplit {args.out}: days={main_days.tolist()} feeds={len(feeds):,} hist={int(new_hp[-1]):,}")


if __name__ == "__main__":
    main()
