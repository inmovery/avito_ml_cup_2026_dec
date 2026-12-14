"""Блок 1 (Каузальный аудит) и Блок 3 (Скользящие внутридневные окна 24ч / 72ч).

Строгая каузальность t_source < t_feed:
- Все ленты train + val + test объединяются в единый хронологический поток,
  сгруппированный по уникальным бакетам feed_ts (квантованным по 128 сек).
- Для каждого бакета b с меткой t = bucket_ts[b]:
  1) вытесняем (evict) бакеты с t - t_q > 24ч из 24ч-счётчиков и > 72ч из 72ч-счётчиков;
  2) опрашиваем (query) ВСЕ ленты бакета b (только на чтение счётчиков -> параллельно);
  3) вставляем (insert) ВСЕ ленты бакета b в счётчики и first_seen.
- Целевая переменная cand_target не открывается нигде.
"""

from __future__ import annotations

import math
import time
from typing import Dict, Optional, Tuple

import numpy as np
from numba import njit, prange

from . import (
    BLOCK3_SLICE,
    SEC_24H,
    SEC_72H,
    SplitMemmap,
    as_raw_ndarray,
    build_unique_item_vocab,
)


# Индексы аудитных популяций (9 групп × 13 счётчиков)
AUDIT_GROUP_NAMES: Tuple[str, ...] = (
    "val_early_all_rows",
    "val_early_w4_feeds",
    "val_early_w4_clean_feeds",
    "val_early_cold_vs_train_cands",
    "val_early_cold_vs_train_all",
    "val_early_w4_cold_vs_train_cands",
    "test_all_rows",
    "test_cold_vs_train_cands",
    "test_cold_vs_train_all",
)
N_AUDIT_GROUPS = len(AUDIT_GROUP_NAMES)
# Счётчики на группу:
# 0: total_rows
# 1: 24h_pool, 2: 24h_hist, 3: 24h_any
# 4: 72h_pool, 5: 72h_hist, 6: 72h_any
# 7: all_pool, 8: all_hist, 9: all_any
# 10: fresh_all_pool, 11: fresh_all_hist, 12: fresh_all_any
N_AUDIT_METRICS = 13


@njit(inline="always")
def _bsearch_i64(arr: np.ndarray, key: np.int64) -> np.int32:
    lo = 0
    hi = arr.shape[0]
    while lo < hi:
        mid = (lo + hi) >> 1
        v = arr[mid]
        if v < key:
            lo = mid + 1
        elif v > key:
            hi = mid
        else:
            return np.int32(mid)
    return np.int32(-1)


@njit
def _mark_items_present_nb(
    items: np.ndarray,
    uniq_items: np.ndarray,
    flags: np.ndarray,
) -> None:
    n = items.shape[0]
    for i in range(n):
        cid = _bsearch_i64(uniq_items, items[i])
        if cid >= 0:
            flags[cid] = np.uint8(1)


@njit(parallel=True)
def _mark_items_present_parallel_nb(
    items: np.ndarray,
    uniq_items: np.ndarray,
    flags: np.ndarray,
) -> None:
    n = items.shape[0]
    for i in prange(n):
        cid = _bsearch_i64(uniq_items, items[i])
        if cid >= 0:
            flags[cid] = np.uint8(1)


@njit
def _bucket_offsets_nb(
    sorted_split: np.ndarray,
    sorted_local_f: np.ndarray,
    p0: np.int64,
    p1: np.int64,
    tr_c_ptr: np.ndarray,
    val_c_ptr: np.ndarray,
    te_c_ptr: np.ndarray,
    tr_h_ptr: np.ndarray,
    val_h_ptr: np.ndarray,
    te_h_ptr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    nb = p1 - p0
    c_off = np.empty(nb + 1, dtype=np.int64)
    h_off = np.empty(nb + 1, dtype=np.int64)
    c_acc = np.int64(0)
    h_acc = np.int64(0)
    c_off[0] = 0
    h_off[0] = 0
    for k in range(nb):
        idx = p0 + k
        sp = sorted_split[idx]
        lf = sorted_local_f[idx]
        if sp == 0:
            c_acc += tr_c_ptr[lf + 1] - tr_c_ptr[lf]
            h_acc += tr_h_ptr[lf + 1] - tr_h_ptr[lf]
        elif sp == 1:
            c_acc += val_c_ptr[lf + 1] - val_c_ptr[lf]
            h_acc += val_h_ptr[lf + 1] - val_h_ptr[lf]
        else:
            c_acc += te_c_ptr[lf + 1] - te_c_ptr[lf]
            h_acc += te_h_ptr[lf + 1] - te_h_ptr[lf]
        c_off[k + 1] = c_acc
        h_off[k + 1] = h_acc
    return c_off, h_off


@njit(parallel=True)
def _query_and_map_bucket_nb(
    sorted_split: np.ndarray,
    sorted_local_f: np.ndarray,
    p0: np.int64,
    p1: np.int64,
    t_now: np.int64,
    bucket_ts: np.ndarray,
    c_off: np.ndarray,
    h_off: np.ndarray,
    uniq_items: np.ndarray,
    pool_cnt_24h: np.ndarray,
    pool_cnt_72h: np.ndarray,
    hist_cnt_24h: np.ndarray,
    hist_cnt_72h: np.ndarray,
    hist_strong_24h: np.ndarray,
    hist_strong_72h: np.ndarray,
    first_seen_b: np.ndarray,
    tr_c_ptr: np.ndarray,
    tr_c_item: np.ndarray,
    tr_f15: np.ndarray,
    tr_h_ptr: np.ndarray,
    tr_h_item: np.ndarray,
    tr_h_et: np.ndarray,
    out_tr: np.ndarray,
    val_c_ptr: np.ndarray,
    val_c_item: np.ndarray,
    val_f15: np.ndarray,
    val_h_ptr: np.ndarray,
    val_h_item: np.ndarray,
    val_h_et: np.ndarray,
    out_val: np.ndarray,
    te_c_ptr: np.ndarray,
    te_c_item: np.ndarray,
    te_f15: np.ndarray,
    te_h_ptr: np.ndarray,
    te_h_item: np.ndarray,
    te_h_et: np.ndarray,
    out_te: np.ndarray,
    col_start: np.int64,
    b_cand_cids: np.ndarray,
    b_cand_fresh: np.ndarray,
    b_hist_cids: np.ndarray,
    b_hist_strong: np.ndarray,
    b_hist_fresh: np.ndarray,
) -> None:
    nb = p1 - p0
    for k in prange(nb):
        idx = p0 + k
        sp = sorted_split[idx]
        lf = sorted_local_f[idx]
        is_fresh = np.uint8(1) if sp > 0 else np.uint8(0)

        if sp == 0:
            cs = tr_c_ptr[lf]
            ce = tr_c_ptr[lf + 1]
            hs = tr_h_ptr[lf]
            he = tr_h_ptr[lf + 1]
            c_item = tr_c_item
            f15 = tr_f15
            h_item = tr_h_item
            h_et = tr_h_et
            out = out_tr
        elif sp == 1:
            cs = val_c_ptr[lf]
            ce = val_c_ptr[lf + 1]
            hs = val_h_ptr[lf]
            he = val_h_ptr[lf + 1]
            c_item = val_c_item
            f15 = val_f15
            h_item = val_h_item
            h_et = val_h_et
            out = out_val
        else:
            cs = te_c_ptr[lf]
            ce = te_c_ptr[lf + 1]
            hs = te_h_ptr[lf]
            he = te_h_ptr[lf + 1]
            c_item = te_c_item
            f15 = te_f15
            h_item = te_h_item
            h_et = te_h_et
            out = out_te

        co = c_off[k]
        m = ce - cs
        for j in range(m):
            row = cs + j
            cid = _bsearch_i64(uniq_items, c_item[row])
            b_cand_cids[co + j] = cid
            b_cand_fresh[co + j] = is_fresh

            if cid >= 0:
                hc24 = hist_cnt_24h[cid]
                hc72 = hist_cnt_72h[cid]
                hs24 = hist_strong_24h[cid]
                hs72 = hist_strong_72h[cid]
                pc24 = pool_cnt_24h[cid]
                pc72 = pool_cnt_72h[cid]
                fs_b = first_seen_b[cid]
            else:
                hc24 = np.int32(0)
                hc72 = np.int32(0)
                hs24 = np.int32(0)
                hs72 = np.int32(0)
                pc24 = np.int32(0)
                pc72 = np.int32(0)
                fs_b = np.int32(-1)

            l_hc24 = np.float32(math.log1p(float(hc24)))
            l_hc72 = np.float32(math.log1p(float(hc72)))
            ss24 = np.float32(float(hs24) / float(hc24)) if hc24 > 0 else np.float32(0.0)
            ss72 = np.float32(float(hs72) / float(hc72)) if hc72 > 0 else np.float32(0.0)
            l_pc24 = np.float32(math.log1p(float(pc24)))
            l_pc72 = np.float32(math.log1p(float(pc72)))

            if fs_b >= 0:
                dt_sec = float(t_now - bucket_ts[fs_b])
                if dt_sec < 0.0:
                    dt_sec = 0.0
                age_h = np.float32(math.log1p(dt_sec / 3600.0))
            else:
                age_h = np.float32(0.0)

            has24 = np.float32(1.0) if (pc24 + hc24) > 0 else np.float32(0.0)
            has72 = np.float32(1.0) if (pc72 + hc72) > 0 else np.float32(0.0)

            f4 = f15[row, 3]
            f5 = f15[row, 4]

            out[row, col_start + 0] = l_hc24
            out[row, col_start + 1] = l_hc72
            out[row, col_start + 2] = ss24
            out[row, col_start + 3] = ss72
            out[row, col_start + 4] = l_pc24
            out[row, col_start + 5] = l_pc72
            out[row, col_start + 6] = age_h
            out[row, col_start + 7] = has24
            out[row, col_start + 8] = has72
            out[row, col_start + 9] = np.float32(f4 * l_pc24)
            out[row, col_start + 10] = np.float32(f5 * l_pc24)
            out[row, col_start + 11] = np.float32(f4 * age_h)
            out[row, col_start + 12] = np.float32(f5 * l_hc24)

        ho = h_off[k]
        hl = he - hs
        for j in range(hl):
            hrow = hs + j
            hcid = _bsearch_i64(uniq_items, h_item[hrow])
            b_hist_cids[ho + j] = hcid
            b_hist_strong[ho + j] = np.uint8(1) if h_et[hrow] >= 2 else np.uint8(0)
            b_hist_fresh[ho + j] = is_fresh


@njit
def _audit_bucket_nb(
    sorted_split: np.ndarray,
    sorted_local_f: np.ndarray,
    p0: np.int64,
    p1: np.int64,
    c_off: np.ndarray,
    b_cand_cids: np.ndarray,
    val_early_mask: np.ndarray,
    val_is_w4: np.ndarray,
    val_is_w4_clean: np.ndarray,
    seen_train_cand: np.ndarray,
    seen_train_hist: np.ndarray,
    pool_cnt_24h: np.ndarray,
    pool_cnt_72h: np.ndarray,
    hist_cnt_24h: np.ndarray,
    hist_cnt_72h: np.ndarray,
    first_seen_pool_b: np.ndarray,
    first_seen_hist_b: np.ndarray,
    first_seen_fresh_pool_b: np.ndarray,
    first_seen_fresh_hist_b: np.ndarray,
    audit_counts: np.ndarray,
) -> None:
    nb = p1 - p0
    for k in range(nb):
        idx = p0 + k
        sp = sorted_split[idx]
        if sp == 0:
            continue
        lf = sorted_local_f[idx]
        co = c_off[k]
        co_end = c_off[k + 1]

        if sp == 1:
            if not val_early_mask[lf]:
                continue
            is_w4 = val_is_w4[lf]
            is_w4c = val_is_w4_clean[lf]
            for j in range(co, co_end):
                cid = b_cand_cids[j]
                if cid < 0:
                    continue
                p24 = 1 if pool_cnt_24h[cid] > 0 else 0
                h24 = 1 if hist_cnt_24h[cid] > 0 else 0
                a24 = 1 if (p24 + h24) > 0 else 0
                p72 = 1 if pool_cnt_72h[cid] > 0 else 0
                h72 = 1 if hist_cnt_72h[cid] > 0 else 0
                a72 = 1 if (p72 + h72) > 0 else 0
                pall = 1 if first_seen_pool_b[cid] >= 0 else 0
                hall = 1 if first_seen_hist_b[cid] >= 0 else 0
                aall = 1 if (pall + hall) > 0 else 0
                fpall = 1 if first_seen_fresh_pool_b[cid] >= 0 else 0
                fhall = 1 if first_seen_fresh_hist_b[cid] >= 0 else 0
                faall = 1 if (fpall + fhall) > 0 else 0

                in_tr_c = seen_train_cand[cid] != 0
                in_tr_all = in_tr_c or (seen_train_hist[cid] != 0)

                # 0: val_early_all_rows
                g = 0
                audit_counts[g, 0] += 1
                audit_counts[g, 1] += p24
                audit_counts[g, 2] += h24
                audit_counts[g, 3] += a24
                audit_counts[g, 4] += p72
                audit_counts[g, 5] += h72
                audit_counts[g, 6] += a72
                audit_counts[g, 7] += pall
                audit_counts[g, 8] += hall
                audit_counts[g, 9] += aall
                audit_counts[g, 10] += fpall
                audit_counts[g, 11] += fhall
                audit_counts[g, 12] += faall

                if is_w4:
                    g = 1
                    audit_counts[g, 0] += 1
                    audit_counts[g, 1] += p24
                    audit_counts[g, 2] += h24
                    audit_counts[g, 3] += a24
                    audit_counts[g, 4] += p72
                    audit_counts[g, 5] += h72
                    audit_counts[g, 6] += a72
                    audit_counts[g, 7] += pall
                    audit_counts[g, 8] += hall
                    audit_counts[g, 9] += aall
                    audit_counts[g, 10] += fpall
                    audit_counts[g, 11] += fhall
                    audit_counts[g, 12] += faall

                if is_w4c:
                    g = 2
                    audit_counts[g, 0] += 1
                    audit_counts[g, 1] += p24
                    audit_counts[g, 2] += h24
                    audit_counts[g, 3] += a24
                    audit_counts[g, 4] += p72
                    audit_counts[g, 5] += h72
                    audit_counts[g, 6] += a72
                    audit_counts[g, 7] += pall
                    audit_counts[g, 8] += hall
                    audit_counts[g, 9] += aall
                    audit_counts[g, 10] += fpall
                    audit_counts[g, 11] += fhall
                    audit_counts[g, 12] += faall

                if not in_tr_c:
                    g = 3
                    audit_counts[g, 0] += 1
                    audit_counts[g, 1] += p24
                    audit_counts[g, 2] += h24
                    audit_counts[g, 3] += a24
                    audit_counts[g, 4] += p72
                    audit_counts[g, 5] += h72
                    audit_counts[g, 6] += a72
                    audit_counts[g, 7] += pall
                    audit_counts[g, 8] += hall
                    audit_counts[g, 9] += aall
                    audit_counts[g, 10] += fpall
                    audit_counts[g, 11] += fhall
                    audit_counts[g, 12] += faall

                    if is_w4:
                        g = 5
                        audit_counts[g, 0] += 1
                        audit_counts[g, 1] += p24
                        audit_counts[g, 2] += h24
                        audit_counts[g, 3] += a24
                        audit_counts[g, 4] += p72
                        audit_counts[g, 5] += h72
                        audit_counts[g, 6] += a72
                        audit_counts[g, 7] += pall
                        audit_counts[g, 8] += hall
                        audit_counts[g, 9] += aall
                        audit_counts[g, 10] += fpall
                        audit_counts[g, 11] += fhall
                        audit_counts[g, 12] += faall

                if not in_tr_all:
                    g = 4
                    audit_counts[g, 0] += 1
                    audit_counts[g, 1] += p24
                    audit_counts[g, 2] += h24
                    audit_counts[g, 3] += a24
                    audit_counts[g, 4] += p72
                    audit_counts[g, 5] += h72
                    audit_counts[g, 6] += a72
                    audit_counts[g, 7] += pall
                    audit_counts[g, 8] += hall
                    audit_counts[g, 9] += aall
                    audit_counts[g, 10] += fpall
                    audit_counts[g, 11] += fhall
                    audit_counts[g, 12] += faall

        else:
            # sp == 2: test
            for j in range(co, co_end):
                cid = b_cand_cids[j]
                if cid < 0:
                    continue
                p24 = 1 if pool_cnt_24h[cid] > 0 else 0
                h24 = 1 if hist_cnt_24h[cid] > 0 else 0
                a24 = 1 if (p24 + h24) > 0 else 0
                p72 = 1 if pool_cnt_72h[cid] > 0 else 0
                h72 = 1 if hist_cnt_72h[cid] > 0 else 0
                a72 = 1 if (p72 + h72) > 0 else 0
                pall = 1 if first_seen_pool_b[cid] >= 0 else 0
                hall = 1 if first_seen_hist_b[cid] >= 0 else 0
                aall = 1 if (pall + hall) > 0 else 0
                fpall = 1 if first_seen_fresh_pool_b[cid] >= 0 else 0
                fhall = 1 if first_seen_fresh_hist_b[cid] >= 0 else 0
                faall = 1 if (fpall + fhall) > 0 else 0

                in_tr_c = seen_train_cand[cid] != 0
                in_tr_all = in_tr_c or (seen_train_hist[cid] != 0)

                # 6: test_all_rows
                g = 6
                audit_counts[g, 0] += 1
                audit_counts[g, 1] += p24
                audit_counts[g, 2] += h24
                audit_counts[g, 3] += a24
                audit_counts[g, 4] += p72
                audit_counts[g, 5] += h72
                audit_counts[g, 6] += a72
                audit_counts[g, 7] += pall
                audit_counts[g, 8] += hall
                audit_counts[g, 9] += aall
                audit_counts[g, 10] += fpall
                audit_counts[g, 11] += fhall
                audit_counts[g, 12] += faall

                if not in_tr_c:
                    g = 7
                    audit_counts[g, 0] += 1
                    audit_counts[g, 1] += p24
                    audit_counts[g, 2] += h24
                    audit_counts[g, 3] += a24
                    audit_counts[g, 4] += p72
                    audit_counts[g, 5] += h72
                    audit_counts[g, 6] += a72
                    audit_counts[g, 7] += pall
                    audit_counts[g, 8] += hall
                    audit_counts[g, 9] += aall
                    audit_counts[g, 10] += fpall
                    audit_counts[g, 11] += fhall
                    audit_counts[g, 12] += faall

                if not in_tr_all:
                    g = 8
                    audit_counts[g, 0] += 1
                    audit_counts[g, 1] += p24
                    audit_counts[g, 2] += h24
                    audit_counts[g, 3] += a24
                    audit_counts[g, 4] += p72
                    audit_counts[g, 5] += h72
                    audit_counts[g, 6] += a72
                    audit_counts[g, 7] += pall
                    audit_counts[g, 8] += hall
                    audit_counts[g, 9] += aall
                    audit_counts[g, 10] += fpall
                    audit_counts[g, 11] += fhall
                    audit_counts[g, 12] += faall


@njit
def _insert_bucket_nb(
    b_idx: np.int32,
    b_cand_cids: np.ndarray,
    b_cand_fresh: np.ndarray,
    b_hist_cids: np.ndarray,
    b_hist_strong: np.ndarray,
    b_hist_fresh: np.ndarray,
    pool_cnt_24h: np.ndarray,
    pool_cnt_72h: np.ndarray,
    hist_cnt_24h: np.ndarray,
    hist_cnt_72h: np.ndarray,
    hist_strong_24h: np.ndarray,
    hist_strong_72h: np.ndarray,
    first_seen_b: np.ndarray,
    first_seen_pool_b: np.ndarray,
    first_seen_hist_b: np.ndarray,
    first_seen_fresh_pool_b: np.ndarray,
    first_seen_fresh_hist_b: np.ndarray,
) -> None:
    nc = b_cand_cids.shape[0]
    for i in range(nc):
        cid = b_cand_cids[i]
        if cid >= 0:
            pool_cnt_24h[cid] += np.int32(1)
            pool_cnt_72h[cid] += np.int32(1)
            if first_seen_b[cid] < 0:
                first_seen_b[cid] = b_idx
            if first_seen_pool_b[cid] < 0:
                first_seen_pool_b[cid] = b_idx
            if b_cand_fresh[i] != 0 and first_seen_fresh_pool_b[cid] < 0:
                first_seen_fresh_pool_b[cid] = b_idx

    nh = b_hist_cids.shape[0]
    for i in range(nh):
        cid = b_hist_cids[i]
        if cid >= 0:
            hist_cnt_24h[cid] += np.int32(1)
            hist_cnt_72h[cid] += np.int32(1)
            if b_hist_strong[i] != 0:
                hist_strong_24h[cid] += np.int32(1)
                hist_strong_72h[cid] += np.int32(1)
            if first_seen_b[cid] < 0:
                first_seen_b[cid] = b_idx
            if first_seen_hist_b[cid] < 0:
                first_seen_hist_b[cid] = b_idx
            if b_hist_fresh[i] != 0 and first_seen_fresh_hist_b[cid] < 0:
                first_seen_fresh_hist_b[cid] = b_idx


@njit
def _evict_bucket_nb(
    b_cand_cids: np.ndarray,
    b_hist_cids: np.ndarray,
    b_hist_strong: np.ndarray,
    pool_cnt: np.ndarray,
    hist_cnt: np.ndarray,
    hist_strong: np.ndarray,
) -> None:
    nc = b_cand_cids.shape[0]
    for i in range(nc):
        cid = b_cand_cids[i]
        if cid >= 0:
            v = pool_cnt[cid] - np.int32(1)
            pool_cnt[cid] = v if v > 0 else np.int32(0)

    nh = b_hist_cids.shape[0]
    for i in range(nh):
        cid = b_hist_cids[i]
        if cid >= 0:
            v = hist_cnt[cid] - np.int32(1)
            hist_cnt[cid] = v if v > 0 else np.int32(0)
            if b_hist_strong[i] != 0:
                vs = hist_strong[cid] - np.int32(1)
                hist_strong[cid] = vs if vs > 0 else np.int32(0)


def _compute_cross_split_user_audit(
    splits: Tuple[SplitMemmap, SplitMemmap, SplitMemmap],
    val_early_mask: np.ndarray,
) -> Dict[str, object]:
    """Каузальный аудит сквозных повторов реальных пользователей (user_id > 0) и доли user_id == 0."""
    tr, val, te = splits
    tr_u = np.asarray(tr.user_id, dtype=np.int64)
    val_u = np.asarray(val.user_id, dtype=np.int64)
    te_u = np.asarray(te.user_id, dtype=np.int64)

    tr_ts = np.asarray(tr.feed_ts, dtype=np.int64)
    val_ts = np.asarray(val.feed_ts, dtype=np.int64)
    te_ts = np.asarray(te.feed_ts, dtype=np.int64)

    tr_u_nz = np.unique(tr_u[tr_u > 0])
    val_e_mask = np.asarray(val_early_mask, dtype=np.bool_)
    val_u_early_nz = np.unique(val_u[val_e_mask & (val_u > 0)])
    val_u_late_nz = np.unique(val_u[(~val_e_mask) & (val_u > 0)])
    val_u_all_nz = np.unique(val_u[val_u > 0])
    te_u_nz = np.unique(te_u[te_u > 0])
    tr_or_val_u_nz = np.union1d(tr_u_nz, val_u_all_nz)

    def _overlap_share(src: np.ndarray, ref: np.ndarray) -> float:
        if len(src) == 0 or len(ref) == 0:
            return 0.0
        return float(np.isin(src, ref).mean())

    # Точная доля лент с user_id > 0, имеющих строго более раннюю ленту (t_prev < t_feed)
    # в сквозном потоке train -> val -> test
    all_u = np.concatenate([tr_u, val_u, te_u])
    all_ts = np.concatenate([tr_ts, val_ts, te_ts])
    all_sp = np.concatenate(
        [
            np.zeros(tr.n_feeds, dtype=np.int8),
            np.ones(val.n_feeds, dtype=np.int8),
            np.full(te.n_feeds, 2, dtype=np.int8),
        ]
    )
    all_lf = np.concatenate(
        [
            np.arange(tr.n_feeds, dtype=np.int32),
            np.arange(val.n_feeds, dtype=np.int32),
            np.arange(te.n_feeds, dtype=np.int32),
        ]
    )

    has_prev_feed = np.zeros(len(all_u), dtype=np.bool_)
    nz_idx = np.flatnonzero(all_u > 0)
    if len(nz_idx) > 0:
        u_nz = all_u[nz_idx]
        t_nz = all_ts[nz_idx]
        order = np.lexsort((t_nz, u_nz))
        idx_s = nz_idx[order]
        u_s = all_u[idx_s]
        t_s = all_ts[idx_s]
        # Первая временная метка каждого user_id: лента имеет t_prev < t_feed <=> t_feed > min_ts(user)
        first_pos = np.empty(len(u_s), dtype=np.bool_)
        first_pos[0] = True
        first_pos[1:] = u_s[1:] != u_s[:-1]
        group_ids = np.cumsum(first_pos) - 1
        min_ts_per_user = t_s[first_pos]
        has_prev_feed[idx_s] = t_s > min_ts_per_user[group_ids]

    tr_has_prev = has_prev_feed[: tr.n_feeds]
    val_has_prev = has_prev_feed[tr.n_feeds : tr.n_feeds + val.n_feeds]
    te_has_prev = has_prev_feed[tr.n_feeds + val.n_feeds :]

    def _safe_mean(arr: np.ndarray) -> float:
        return float(arr.mean()) if len(arr) > 0 else 0.0

    return {
        "anon_user_id_0": {
            "train_feeds": int(np.sum(tr_u == 0)),
            "train_share": _safe_mean(tr_u == 0),
            "val_early_feeds": int(np.sum((val_u == 0) & val_e_mask)),
            "val_early_share": _safe_mean((val_u == 0)[val_e_mask]),
            "val_late_feeds": int(np.sum((val_u == 0) & (~val_e_mask))),
            "val_late_share": _safe_mean((val_u == 0)[~val_e_mask]),
            "val_all_feeds": int(np.sum(val_u == 0)),
            "val_all_share": _safe_mean(val_u == 0),
            "test_feeds": int(np.sum(te_u == 0)),
            "test_share": _safe_mean(te_u == 0),
        },
        "unique_nonzero_users": {
            "train": int(len(tr_u_nz)),
            "val_early": int(len(val_u_early_nz)),
            "val_late": int(len(val_u_late_nz)),
            "val_all": int(len(val_u_all_nz)),
            "test": int(len(te_u_nz)),
        },
        "cross_split_user_overlaps_nonzero": {
            "val_early_in_train": _overlap_share(val_u_early_nz, tr_u_nz),
            "val_late_in_train": _overlap_share(val_u_late_nz, tr_u_nz),
            "val_all_in_train": _overlap_share(val_u_all_nz, tr_u_nz),
            "test_in_train": _overlap_share(te_u_nz, tr_u_nz),
            "test_in_val_early": _overlap_share(te_u_nz, val_u_early_nz),
            "test_in_val_late": _overlap_share(te_u_nz, val_u_late_nz),
            "test_in_val_all": _overlap_share(te_u_nz, val_u_all_nz),
            "test_in_train_or_val": _overlap_share(te_u_nz, tr_or_val_u_nz),
        },
        "causal_feed_level_has_prev_feed_nonzero": {
            "train_all_feeds_share": _safe_mean(tr_has_prev),
            "val_early_all_feeds_share": _safe_mean(val_has_prev[val_e_mask]),
            "val_late_all_feeds_share": _safe_mean(val_has_prev[~val_e_mask]),
            "val_all_feeds_share": _safe_mean(val_has_prev),
            "test_all_feeds_share": _safe_mean(te_has_prev),
        },
    }


def _format_audit_table(audit_counts: np.ndarray) -> Dict[str, Dict[str, object]]:
    out: Dict[str, Dict[str, object]] = {}
    metric_names = (
        "24h_pool",
        "24h_hist",
        "24h_any",
        "72h_pool",
        "72h_hist",
        "72h_any",
        "all_pool",
        "all_hist",
        "all_any",
        "fresh_all_pool",
        "fresh_all_hist",
        "fresh_all_any",
    )
    for g, gname in enumerate(AUDIT_GROUP_NAMES):
        tot = int(audit_counts[g, 0])
        denom = max(1, tot)
        entry: Dict[str, object] = {"n_rows": tot}
        for m_idx, m_name in enumerate(metric_names, start=1):
            entry[m_name] = float(audit_counts[g, m_idx] / denom) if tot > 0 else 0.0
        out[gname] = entry
    return out


def compute_intraday_and_audit(
    splits: Tuple[SplitMemmap, SplitMemmap, SplitMemmap],
    outputs: Tuple[np.ndarray, np.ndarray, np.ndarray],
    val_early_mask: Optional[np.ndarray] = None,
    val_is_w4: Optional[np.ndarray] = None,
    val_is_w4_clean: Optional[np.ndarray] = None,
    uniq_items: Optional[np.ndarray] = None,
    verbose: bool = True,
) -> Tuple[Dict[str, object], np.ndarray]:
    """Строит Блок 3 (13 внутридневных признаков 24ч/72ч) и Блок 1 (каузальный аудит).

    Возвращает `(causal_audit_dict, uniq_items)` для повторного использования `uniq_items`
    в `fresh_graph.py`.
    """
    t0 = time.time()
    tr, val, te = splits
    out_tr, out_val, out_te = outputs

    if uniq_items is None:
        if verbose:
            print("[Block 1+3] Building compact global item_id vocabulary...", flush=True)
        uniq_items = build_unique_item_vocab(splits)
    n_vocab = int(len(uniq_items))
    if verbose:
        print(
            f"[Block 1+3] Vocabulary V={n_vocab:,} unique items ({time.time() - t0:.1f}s)",
            flush=True,
        )

    # Маски val_meta для аудита (если не переданы — безопасные дефолты)
    ve_mask = (
        np.ascontiguousarray(val_early_mask, dtype=np.bool_)
        if val_early_mask is not None
        else np.ones(val.n_feeds, dtype=np.bool_)
    )
    vw4_mask = (
        np.ascontiguousarray(val_is_w4, dtype=np.bool_)
        if val_is_w4 is not None
        else np.zeros(val.n_feeds, dtype=np.bool_)
    )
    vw4c_mask = (
        np.ascontiguousarray(val_is_w4_clean, dtype=np.bool_)
        if val_is_w4_clean is not None
        else np.zeros(val.n_feeds, dtype=np.bool_)
    )

    # Разметка холодных товаров относительно train (для аудита Блока 1)
    seen_train_cand = np.zeros(n_vocab, dtype=np.uint8)
    seen_train_hist = np.zeros(n_vocab, dtype=np.uint8)
    if n_vocab > 0:
        if tr.n_cands > 0:
            _mark_items_present_parallel_nb(
                as_raw_ndarray(tr.cand_item_id), uniq_items, seen_train_cand
            )
        if tr.n_hists > 0:
            _mark_items_present_parallel_nb(
                as_raw_ndarray(tr.hist_item_id), uniq_items, seen_train_hist
            )

    # Объединяем все ленты train + val + test и сортируем строго по feed_ts
    n_all_feeds = tr.n_feeds + val.n_feeds + te.n_feeds
    all_ts = np.concatenate(
        [
            np.asarray(tr.feed_ts, dtype=np.int64),
            np.asarray(val.feed_ts, dtype=np.int64),
            np.asarray(te.feed_ts, dtype=np.int64),
        ]
    )
    all_split = np.concatenate(
        [
            np.zeros(tr.n_feeds, dtype=np.int8),
            np.ones(val.n_feeds, dtype=np.int8),
            np.full(te.n_feeds, 2, dtype=np.int8),
        ]
    )
    all_lf = np.concatenate(
        [
            np.arange(tr.n_feeds, dtype=np.int32),
            np.arange(val.n_feeds, dtype=np.int32),
            np.arange(te.n_feeds, dtype=np.int32),
        ]
    )

    if n_all_feeds == 0:
        audit_report = {
            "causality_rule": "strict t_source < t_feed grouped by unique feed_ts",
            "n_unique_items": n_vocab,
            "n_ts_buckets": 0,
            "cold_coverage": _format_audit_table(
                np.zeros((N_AUDIT_GROUPS, N_AUDIT_METRICS), dtype=np.int64)
            ),
            "cross_split_users": _compute_cross_split_user_audit(splits, ve_mask),
        }
        return audit_report, uniq_items

    order = np.lexsort((all_lf, all_split, all_ts))
    sorted_ts = np.ascontiguousarray(all_ts[order], dtype=np.int64)
    sorted_split = np.ascontiguousarray(all_split[order], dtype=np.int8)
    sorted_lf = np.ascontiguousarray(all_lf[order], dtype=np.int32)
    del all_ts, all_split, all_lf, order

    # Группировка по уникальным feed_ts
    change_idx = np.flatnonzero(sorted_ts[1:] != sorted_ts[:-1]) + 1
    bucket_starts = np.concatenate(
        [np.array([0], dtype=np.int64), change_idx.astype(np.int64)]
    )
    bucket_ptr = np.concatenate(
        [bucket_starts, np.array([n_all_feeds], dtype=np.int64)]
    )
    bucket_ts = np.ascontiguousarray(sorted_ts[bucket_starts], dtype=np.int64)
    n_buckets = int(len(bucket_ts))
    del sorted_ts, change_idx, bucket_starts

    # Счётчики скользящего окна 24ч / 72ч и first_seen (по индексу бакета -> нет переполнения int32)
    pool_cnt_24h = np.zeros(n_vocab, dtype=np.int32)
    pool_cnt_72h = np.zeros(n_vocab, dtype=np.int32)
    hist_cnt_24h = np.zeros(n_vocab, dtype=np.int32)
    hist_cnt_72h = np.zeros(n_vocab, dtype=np.int32)
    hist_strong_24h = np.zeros(n_vocab, dtype=np.int32)
    hist_strong_72h = np.zeros(n_vocab, dtype=np.int32)

    first_seen_b = np.full(n_vocab, -1, dtype=np.int32)
    first_seen_pool_b = np.full(n_vocab, -1, dtype=np.int32)
    first_seen_hist_b = np.full(n_vocab, -1, dtype=np.int32)
    first_seen_fresh_pool_b = np.full(n_vocab, -1, dtype=np.int32)
    first_seen_fresh_hist_b = np.full(n_vocab, -1, dtype=np.int32)

    audit_counts = np.zeros((N_AUDIT_GROUPS, N_AUDIT_METRICS), dtype=np.int64)

    # Zero-copy raw ndarray views для Numba
    tr_c_ptr = as_raw_ndarray(tr.feed_indptr)
    tr_c_item = as_raw_ndarray(tr.cand_item_id)
    tr_f15 = as_raw_ndarray(tr.cand_f1_f5)
    tr_h_ptr = as_raw_ndarray(tr.hist_indptr)
    tr_h_item = as_raw_ndarray(tr.hist_item_id)
    tr_h_et = as_raw_ndarray(tr.hist_event_type)
    out_tr_raw = as_raw_ndarray(out_tr)

    val_c_ptr = as_raw_ndarray(val.feed_indptr)
    val_c_item = as_raw_ndarray(val.cand_item_id)
    val_f15 = as_raw_ndarray(val.cand_f1_f5)
    val_h_ptr = as_raw_ndarray(val.hist_indptr)
    val_h_item = as_raw_ndarray(val.hist_item_id)
    val_h_et = as_raw_ndarray(val.hist_event_type)
    out_val_raw = as_raw_ndarray(out_val)

    te_c_ptr = as_raw_ndarray(te.feed_indptr)
    te_c_item = as_raw_ndarray(te.cand_item_id)
    te_f15 = as_raw_ndarray(te.cand_f1_f5)
    te_h_ptr = as_raw_ndarray(te.hist_indptr)
    te_h_item = as_raw_ndarray(te.hist_item_id)
    te_h_et = as_raw_ndarray(te.hist_event_type)
    out_te_raw = as_raw_ndarray(out_te)

    col_start = np.int64(BLOCK3_SLICE[0])

    # Двухуказательная очередь бакетов (хранит компактные int32 только в пределах 72ч!)
    queue: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    ptr_24 = 0
    ptr_72 = 0

    t_loop = time.time()
    log_every = max(1, n_buckets // 10)
    for b in range(n_buckets):
        t_now = np.int64(bucket_ts[b])

        # 1) Вытесняем просроченные бакеты (> 24ч и > 72ч)
        while ptr_24 < b and (t_now - bucket_ts[ptr_24]) > SEC_24H:
            q_c, q_h, q_s = queue[ptr_24]
            _evict_bucket_nb(
                q_c, q_h, q_s, pool_cnt_24h, hist_cnt_24h, hist_strong_24h
            )
            ptr_24 += 1

        while ptr_72 < b and (t_now - bucket_ts[ptr_72]) > SEC_72H:
            q_c, q_h, q_s = queue.pop(ptr_72)
            _evict_bucket_nb(
                q_c, q_h, q_s, pool_cnt_72h, hist_cnt_72h, hist_strong_72h
            )
            ptr_72 += 1

        # 2) Запрос ВСЕХ лент в бакете b (строго против состояния t_source < t_now)
        p0 = np.int64(bucket_ptr[b])
        p1 = np.int64(bucket_ptr[b + 1])
        c_off, h_off = _bucket_offsets_nb(
            sorted_split,
            sorted_lf,
            p0,
            p1,
            tr_c_ptr,
            val_c_ptr,
            te_c_ptr,
            tr_h_ptr,
            val_h_ptr,
            te_h_ptr,
        )
        n_bc = int(c_off[-1])
        n_bh = int(h_off[-1])

        b_cand_cids = np.empty(n_bc, dtype=np.int32)
        b_cand_fresh = np.empty(n_bc, dtype=np.uint8)
        b_hist_cids = np.empty(n_bh, dtype=np.int32)
        b_hist_strong = np.empty(n_bh, dtype=np.uint8)
        b_hist_fresh = np.empty(n_bh, dtype=np.uint8)

        _query_and_map_bucket_nb(
            sorted_split,
            sorted_lf,
            p0,
            p1,
            t_now,
            bucket_ts,
            c_off,
            h_off,
            uniq_items,
            pool_cnt_24h,
            pool_cnt_72h,
            hist_cnt_24h,
            hist_cnt_72h,
            hist_strong_24h,
            hist_strong_72h,
            first_seen_b,
            tr_c_ptr,
            tr_c_item,
            tr_f15,
            tr_h_ptr,
            tr_h_item,
            tr_h_et,
            out_tr_raw,
            val_c_ptr,
            val_c_item,
            val_f15,
            val_h_ptr,
            val_h_item,
            val_h_et,
            out_val_raw,
            te_c_ptr,
            te_c_item,
            te_f15,
            te_h_ptr,
            te_h_item,
            te_h_et,
            out_te_raw,
            col_start,
            b_cand_cids,
            b_cand_fresh,
            b_hist_cids,
            b_hist_strong,
            b_hist_fresh,
        )

        # Каузальный аудит на val_early / test до вставки текущего бакета b
        if np.any(sorted_split[p0:p1] > 0):
            _audit_bucket_nb(
                sorted_split,
                sorted_lf,
                p0,
                p1,
                c_off,
                b_cand_cids,
                ve_mask,
                vw4_mask,
                vw4c_mask,
                seen_train_cand,
                seen_train_hist,
                pool_cnt_24h,
                pool_cnt_72h,
                hist_cnt_24h,
                hist_cnt_72h,
                first_seen_pool_b,
                first_seen_hist_b,
                first_seen_fresh_pool_b,
                first_seen_fresh_hist_b,
                audit_counts,
            )

        # 3) Вставка бакета b в счётчики и очередь
        _insert_bucket_nb(
            np.int32(b),
            b_cand_cids,
            b_cand_fresh,
            b_hist_cids,
            b_hist_strong,
            b_hist_fresh,
            pool_cnt_24h,
            pool_cnt_72h,
            hist_cnt_24h,
            hist_cnt_72h,
            hist_strong_24h,
            hist_strong_72h,
            first_seen_b,
            first_seen_pool_b,
            first_seen_hist_b,
            first_seen_fresh_pool_b,
            first_seen_fresh_hist_b,
        )
        queue[b] = (b_cand_cids, b_hist_cids, b_hist_strong)

        if verbose and ((b + 1) % log_every == 0 or (b + 1) == n_buckets):
            print(
                f"  [Block 1+3] bucket {b + 1:,}/{n_buckets:,} | active_q={len(queue):,} "
                f"| elapsed={time.time() - t_loop:.1f}s",
                flush=True,
            )

    queue.clear()

    audit_report = {
        "causality_rule": "strict t_source < t_feed grouped by unique feed_ts (evict -> query -> insert)",
        "late_labels_used": False,
        "target_opened": False,
        "n_unique_items_all": n_vocab,
        "n_unique_train_cand_items": int(seen_train_cand.sum()),
        "n_unique_train_all_items": int(((seen_train_cand != 0) | (seen_train_hist != 0)).sum()),
        "n_ts_buckets": n_buckets,
        "elapsed_sec": round(time.time() - t0, 2),
        "cold_coverage": _format_audit_table(audit_counts),
        "cross_split_users": _compute_cross_split_user_audit(splits, ve_mask),
    }

    if verbose:
        te_cold = audit_report["cold_coverage"]["test_cold_vs_train_cands"]
        ve_w4 = audit_report["cold_coverage"]["val_early_w4_cold_vs_train_cands"]
        print(
            f"[Block 1+3] Done in {audit_report['elapsed_sec']}s | "
            f"test_cold 24h={te_cold['24h_any']:.4f}, 72h={te_cold['72h_any']:.4f}, "
            f"fresh_all={te_cold['fresh_all_any']:.4f} | "
            f"val_W4_cold 24h={ve_w4['24h_any']:.4f}, fresh_all={ve_w4['fresh_all_any']:.4f}",
            flush=True,
        )

    return audit_report, uniq_items
