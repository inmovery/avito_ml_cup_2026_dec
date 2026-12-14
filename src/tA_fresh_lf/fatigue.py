"""Блок 4 — Кросс-ленточная усталость пользователя (User-Session Impression Fatigue).

Единый хронологический поток train -> val -> test:
- Строгий guard user_id == 0: анонимные ленты НИКОГДА не агрегируются; все 12 признаков
  усталости для user_id == 0 принудительно равны 0.0.
- Строгая каузальность t_prev < t_feed: ленты одного пользователя группируются по
  уникальным значениям feed_ts (сначала опрашиваются ВСЕ ленты с меткой t против состояния
  из t_prev < t, и только затем все ленты с меткой t добавляются в состояние).
- Near-duplicate (cos > 0.95) и max_prev_cos_72h считаются по item_emb_fp16.npy каждого
  сплита через точный IEEE-754 LUT (uint16 -> float32), строго маскируя cand_emb_idx == -1,
  с кольцевым буфером последних 512 валидных кандидатов пользователя.
"""

from __future__ import annotations

import math
import time
from typing import Dict, Tuple

import numpy as np
from numba import njit, prange

from . import (
    BLOCK4_SLICE,
    SEC_24H,
    SEC_72H,
    SplitMemmap,
    as_raw_ndarray,
)


def _build_fp16_lut() -> np.ndarray:
    """Точная таблица декодирования IEEE-754 float16 (uint16 bits) -> float32 без NaN/Inf."""
    raw = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)
    return np.ascontiguousarray(np.where(np.isfinite(raw), raw, np.float32(0.0)), dtype=np.float32)


FP16_LUT: np.ndarray = _build_fp16_lut()


@njit(inline="always")
def _hash_slot(key: np.int64, mask: np.int64) -> np.int64:
    h = np.uint64(key) * np.uint64(0x9E3779B97F4A7C15)
    h = h ^ (h >> np.uint64(32))
    return np.int64(h & np.uint64(mask))


@njit(inline="always")
def _ht_find(
    key: np.int64,
    ht_used: np.ndarray,
    ht_key: np.ndarray,
    mask: np.int64,
) -> np.int64:
    slot = _hash_slot(key, mask)
    while ht_used[slot] != 0:
        if ht_key[slot] == key:
            return slot
        slot = (slot + 1) & mask
    return np.int64(-1)


@njit(inline="always")
def _ht_get_or_insert(
    key: np.int64,
    ht_used: np.ndarray,
    ht_key: np.ndarray,
    ht_cnt_all: np.ndarray,
    ht_cnt_72h: np.ndarray,
    ht_cnt_24h: np.ndarray,
    ht_last_ts: np.ndarray,
    touched: np.ndarray,
    n_touched: np.int64,
    mask: np.int64,
) -> Tuple[np.int64, np.int64]:
    slot = _hash_slot(key, mask)
    while ht_used[slot] != 0:
        if ht_key[slot] == key:
            return slot, n_touched
        slot = (slot + 1) & mask
    ht_used[slot] = np.uint8(1)
    ht_key[slot] = key
    ht_cnt_all[slot] = np.int32(0)
    ht_cnt_72h[slot] = np.int32(0)
    ht_cnt_24h[slot] = np.int32(0)
    ht_last_ts[slot] = np.int64(0)
    touched[n_touched] = np.int32(slot)
    return slot, n_touched + 1


@njit(inline="always")
def _decode_and_norm_emb(
    emb_u16: np.ndarray,
    eidx: np.int32,
    fp16_lut: np.ndarray,
    out_vec: np.ndarray,
) -> bool:
    if eidx < 0 or eidx >= emb_u16.shape[0]:
        return False
    norm2 = np.float32(0.0)
    for d in range(128):
        v = fp16_lut[emb_u16[eidx, d]]
        out_vec[d] = v
        norm2 += v * v
    if norm2 <= np.float32(1e-24):
        return False
    inv_norm = np.float32(1.0 / math.sqrt(float(norm2)))
    for d in range(128):
        out_vec[d] *= inv_norm
    return True


@njit(parallel=True)
def _zero_block4_nb(out_arr: np.ndarray, col_start: np.int64) -> None:
    n = out_arr.shape[0]
    for i in prange(n):
        for c in range(12):
            out_arr[i, col_start + c] = np.float32(0.0)


@njit(parallel=True)
def _compute_fatigue_chunks_nb(
    chunk_u_ptr: np.ndarray,
    chunk_ht_cap: np.ndarray,
    grp_starts: np.ndarray,
    grp_ends: np.ndarray,
    sorted_ts: np.ndarray,
    sorted_split: np.ndarray,
    sorted_lf: np.ndarray,
    max_prev_embs: np.int64,
    cat_cap: np.int64,
    fp16_lut: np.ndarray,
    tr_c_ptr: np.ndarray,
    tr_c_item: np.ndarray,
    tr_c_cat: np.ndarray,
    tr_c_eidx: np.ndarray,
    tr_emb_u16: np.ndarray,
    out_tr: np.ndarray,
    val_c_ptr: np.ndarray,
    val_c_item: np.ndarray,
    val_c_cat: np.ndarray,
    val_c_eidx: np.ndarray,
    val_emb_u16: np.ndarray,
    out_val: np.ndarray,
    te_c_ptr: np.ndarray,
    te_c_item: np.ndarray,
    te_c_cat: np.ndarray,
    te_c_eidx: np.ndarray,
    te_emb_u16: np.ndarray,
    out_te: np.ndarray,
    col_start: np.int64,
) -> None:
    n_chunks = chunk_u_ptr.shape[0] - 1
    for ch in prange(n_chunks):
        u0 = chunk_u_ptr[ch]
        u1 = chunk_u_ptr[ch + 1]
        if u0 >= u1:
            continue

        ht_cap = chunk_ht_cap[ch]
        mask = ht_cap - 1

        # Выделяем рабочие буферы ОДИН раз на чанк (0 аллокаций внутри цикла пользователей)
        ht_used = np.zeros(ht_cap, dtype=np.uint8)
        ht_key = np.empty(ht_cap, dtype=np.int64)
        ht_cnt_all = np.zeros(ht_cap, dtype=np.int32)
        ht_cnt_72h = np.zeros(ht_cap, dtype=np.int32)
        ht_cnt_24h = np.zeros(ht_cap, dtype=np.int32)
        ht_last_ts = np.zeros(ht_cap, dtype=np.int64)
        touched = np.empty(ht_cap, dtype=np.int32)

        cat_cnt_24h = np.zeros(cat_cap, dtype=np.int32)
        cat_cnt_72h = np.zeros(cat_cap, dtype=np.int32)
        touched_cats = np.empty(cat_cap, dtype=np.int32)
        cat_seen = np.zeros(cat_cap, dtype=np.uint8)

        prev_emb = np.empty((max_prev_embs, 128), dtype=np.float32)
        prev_emb_ts = np.empty(max_prev_embs, dtype=np.int64)
        cur_vec = np.empty(128, dtype=np.float32)

        for u_idx in range(u0, u1):
            g0 = grp_starts[u_idx]
            g1 = grp_ends[u_idx]

            n_touched = np.int64(0)
            n_touched_cats = np.int64(0)
            ring_head = np.int64(0)
            ring_len = np.int64(0)
            evict_24 = g0
            evict_72 = g0
            has_prev = False
            last_feed_ts = np.int64(0)

            p = g0
            while p < g1:
                t_now = sorted_ts[p]
                p_end = p + 1
                while p_end < g1 and sorted_ts[p_end] == t_now:
                    p_end += 1

                # 1) Вытесняем ленты старше 24ч и 72ч
                while evict_24 < p and (t_now - sorted_ts[evict_24]) > SEC_24H:
                    sp_e = sorted_split[evict_24]
                    lf_e = sorted_lf[evict_24]
                    if sp_e == 0:
                        es, ee = tr_c_ptr[lf_e], tr_c_ptr[lf_e + 1]
                        e_it, e_cat = tr_c_item, tr_c_cat
                    elif sp_e == 1:
                        es, ee = val_c_ptr[lf_e], val_c_ptr[lf_e + 1]
                        e_it, e_cat = val_c_item, val_c_cat
                    else:
                        es, ee = te_c_ptr[lf_e], te_c_ptr[lf_e + 1]
                        e_it, e_cat = te_c_item, te_c_cat

                    for row in range(es, ee):
                        sl = _ht_find(e_it[row], ht_used, ht_key, mask)
                        if sl >= 0:
                            v = ht_cnt_24h[sl] - np.int32(1)
                            ht_cnt_24h[sl] = v if v > 0 else np.int32(0)
                        c_id = np.int64(e_cat[row])
                        if 0 <= c_id < cat_cap:
                            vc = cat_cnt_24h[c_id] - np.int32(1)
                            cat_cnt_24h[c_id] = vc if vc > 0 else np.int32(0)
                    evict_24 += 1

                while evict_72 < p and (t_now - sorted_ts[evict_72]) > SEC_72H:
                    sp_e = sorted_split[evict_72]
                    lf_e = sorted_lf[evict_72]
                    if sp_e == 0:
                        es, ee = tr_c_ptr[lf_e], tr_c_ptr[lf_e + 1]
                        e_it, e_cat = tr_c_item, tr_c_cat
                    elif sp_e == 1:
                        es, ee = val_c_ptr[lf_e], val_c_ptr[lf_e + 1]
                        e_it, e_cat = val_c_item, val_c_cat
                    else:
                        es, ee = te_c_ptr[lf_e], te_c_ptr[lf_e + 1]
                        e_it, e_cat = te_c_item, te_c_cat

                    for row in range(es, ee):
                        sl = _ht_find(e_it[row], ht_used, ht_key, mask)
                        if sl >= 0:
                            v = ht_cnt_72h[sl] - np.int32(1)
                            ht_cnt_72h[sl] = v if v > 0 else np.int32(0)
                        c_id = np.int64(e_cat[row])
                        if 0 <= c_id < cat_cap:
                            vc = cat_cnt_72h[c_id] - np.int32(1)
                            cat_cnt_72h[c_id] = vc if vc > 0 else np.int32(0)
                    evict_72 += 1

                # 2) Опрос ВСЕХ лент в бакете [p, p_end) строго против t_prev < t_now
                if has_prev:
                    dt_feed_sec = float(t_now - last_feed_ts)
                    if dt_feed_sec < 0.0:
                        dt_feed_sec = 0.0
                    log_dt_feed_h = np.float32(math.log1p(dt_feed_sec / 3600.0))

                    for q in range(p, p_end):
                        sp_q = sorted_split[q]
                        lf_q = sorted_lf[q]
                        if sp_q == 0:
                            cs, ce = tr_c_ptr[lf_q], tr_c_ptr[lf_q + 1]
                            q_it, q_cat, q_eidx, q_emb, q_out = (
                                tr_c_item,
                                tr_c_cat,
                                tr_c_eidx,
                                tr_emb_u16,
                                out_tr,
                            )
                        elif sp_q == 1:
                            cs, ce = val_c_ptr[lf_q], val_c_ptr[lf_q + 1]
                            q_it, q_cat, q_eidx, q_emb, q_out = (
                                val_c_item,
                                val_c_cat,
                                val_c_eidx,
                                val_emb_u16,
                                out_val,
                            )
                        else:
                            cs, ce = te_c_ptr[lf_q], te_c_ptr[lf_q + 1]
                            q_it, q_cat, q_eidx, q_emb, q_out = (
                                te_c_item,
                                te_c_cat,
                                te_c_eidx,
                                te_emb_u16,
                                out_te,
                            )

                        for row in range(cs, ce):
                            sl = _ht_find(q_it[row], ht_used, ht_key, mask)
                            if sl >= 0:
                                imp_24 = ht_cnt_24h[sl]
                                imp_72 = ht_cnt_72h[sl]
                                imp_all = ht_cnt_all[sl]
                                if imp_all > 0:
                                    dt_it = float(t_now - ht_last_ts[sl])
                                    if dt_it < 0.0:
                                        dt_it = 0.0
                                    log_dt_it_h = np.float32(math.log1p(dt_it / 3600.0))
                                else:
                                    log_dt_it_h = np.float32(0.0)
                            else:
                                imp_24 = np.int32(0)
                                imp_72 = np.int32(0)
                                imp_all = np.int32(0)
                                log_dt_it_h = np.float32(0.0)

                            c_id = np.int64(q_cat[row])
                            if 0 <= c_id < cat_cap:
                                cat_24 = cat_cnt_24h[c_id]
                                cat_72 = cat_cnt_72h[c_id]
                            else:
                                cat_24 = np.int32(0)
                                cat_72 = np.int32(0)

                            nd_24 = np.int32(0)
                            nd_72 = np.int32(0)
                            nd_all = np.int32(0)
                            max_cos_72 = np.float32(0.0)

                            if ring_len > 0:
                                if _decode_and_norm_emb(q_emb, q_eidx[row], fp16_lut, cur_vec):
                                    has_cos_72 = False
                                    best_cos_72 = np.float32(-2.0)
                                    for r in range(ring_len):
                                        dot = np.float32(0.0)
                                        for d in range(128):
                                            dot += cur_vec[d] * prev_emb[r, d]
                                        if dot > np.float32(1.0):
                                            dot = np.float32(1.0)
                                        elif dot < np.float32(-1.0):
                                            dot = np.float32(-1.0)

                                        dt_r = t_now - prev_emb_ts[r]
                                        if dot > np.float32(0.95):
                                            nd_all += np.int32(1)
                                            if dt_r <= SEC_72H:
                                                nd_72 += np.int32(1)
                                                if dt_r <= SEC_24H:
                                                    nd_24 += np.int32(1)
                                        if dt_r <= SEC_72H:
                                            if (not has_cos_72) or (dot > best_cos_72):
                                                best_cos_72 = dot
                                                has_cos_72 = True
                                    if has_cos_72:
                                        max_cos_72 = best_cos_72

                            q_out[row, col_start + 0] = np.float32(1.0)
                            q_out[row, col_start + 1] = log_dt_feed_h
                            q_out[row, col_start + 2] = np.float32(imp_24)
                            q_out[row, col_start + 3] = np.float32(imp_72)
                            q_out[row, col_start + 4] = np.float32(imp_all)
                            q_out[row, col_start + 5] = log_dt_it_h
                            q_out[row, col_start + 6] = np.float32(cat_24)
                            q_out[row, col_start + 7] = np.float32(cat_72)
                            q_out[row, col_start + 8] = np.float32(nd_24)
                            q_out[row, col_start + 9] = np.float32(nd_72)
                            q_out[row, col_start + 10] = np.float32(nd_all)
                            q_out[row, col_start + 11] = max_cos_72

                # 3) Вставка бакета [p, p_end) (пропускаем на последнем бакете пользователя!)
                if p_end < g1:
                    for q in range(p, p_end):
                        sp_q = sorted_split[q]
                        lf_q = sorted_lf[q]
                        if sp_q == 0:
                            cs, ce = tr_c_ptr[lf_q], tr_c_ptr[lf_q + 1]
                            q_it, q_cat, q_eidx, q_emb = (
                                tr_c_item,
                                tr_c_cat,
                                tr_c_eidx,
                                tr_emb_u16,
                            )
                        elif sp_q == 1:
                            cs, ce = val_c_ptr[lf_q], val_c_ptr[lf_q + 1]
                            q_it, q_cat, q_eidx, q_emb = (
                                val_c_item,
                                val_c_cat,
                                val_c_eidx,
                                val_emb_u16,
                            )
                        else:
                            cs, ce = te_c_ptr[lf_q], te_c_ptr[lf_q + 1]
                            q_it, q_cat, q_eidx, q_emb = (
                                te_c_item,
                                te_c_cat,
                                te_c_eidx,
                                te_emb_u16,
                            )

                        for row in range(cs, ce):
                            sl, n_touched = _ht_get_or_insert(
                                q_it[row],
                                ht_used,
                                ht_key,
                                ht_cnt_all,
                                ht_cnt_72h,
                                ht_cnt_24h,
                                ht_last_ts,
                                touched,
                                n_touched,
                                mask,
                            )
                            ht_cnt_all[sl] += np.int32(1)
                            ht_cnt_72h[sl] += np.int32(1)
                            ht_cnt_24h[sl] += np.int32(1)
                            ht_last_ts[sl] = t_now

                            c_id = np.int64(q_cat[row])
                            if 0 <= c_id < cat_cap:
                                if cat_seen[c_id] == 0:
                                    cat_seen[c_id] = np.uint8(1)
                                    touched_cats[n_touched_cats] = np.int32(c_id)
                                    n_touched_cats += 1
                                cat_cnt_24h[c_id] += np.int32(1)
                                cat_cnt_72h[c_id] += np.int32(1)

                            if max_prev_embs > 0:
                                if _decode_and_norm_emb(q_emb, q_eidx[row], fp16_lut, cur_vec):
                                    rslot = ring_head % max_prev_embs
                                    for d in range(128):
                                        prev_emb[rslot, d] = cur_vec[d]
                                    prev_emb_ts[rslot] = t_now
                                    ring_head += 1
                                    if ring_len < max_prev_embs:
                                        ring_len += 1

                    has_prev = True
                    last_feed_ts = t_now

                p = p_end

            # Сброс только использованных слотов хеш-таблицы и категорий за O(touched)
            for ti in range(n_touched):
                ht_used[touched[ti]] = np.uint8(0)
            for ci in range(n_touched_cats):
                cid_reset = touched_cats[ci]
                cat_cnt_24h[cid_reset] = np.int32(0)
                cat_cnt_72h[cid_reset] = np.int32(0)
                cat_seen[cid_reset] = np.uint8(0)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def compute_cross_feed_fatigue(
    splits: Tuple[SplitMemmap, SplitMemmap, SplitMemmap],
    outputs: Tuple[np.ndarray, np.ndarray, np.ndarray],
    max_prev_embs: int = 512,
    n_chunks: int = 128,
    verbose: bool = True,
) -> Dict[str, object]:
    """Считает 12 признаков кросс-ленточной усталости (Блок 4) строго для user_id > 0."""
    t0 = time.time()
    tr, val, te = splits
    out_tr, out_val, out_te = outputs

    col_start = np.int64(BLOCK4_SLICE[0])

    # Гарантированно обнуляем все 12 колонок Блока 4 (в т.ч. user_id == 0 и однократных юзеров)
    for out_arr in (out_tr, out_val, out_te):
        if len(out_arr) > 0:
            _zero_block4_nb(as_raw_ndarray(out_arr), col_start)

    all_uid = np.concatenate(
        [
            np.asarray(tr.user_id, dtype=np.int64),
            np.asarray(val.user_id, dtype=np.int64),
            np.asarray(te.user_id, dtype=np.int64),
        ]
    )
    all_ts = np.concatenate(
        [
            np.asarray(tr.feed_ts, dtype=np.int64),
            np.asarray(val.feed_ts, dtype=np.int64),
            np.asarray(te.feed_ts, dtype=np.int64),
        ]
    )
    all_fid = np.concatenate(
        [
            np.asarray(tr.feed_id, dtype=np.int64),
            np.asarray(val.feed_id, dtype=np.int64),
            np.asarray(te.feed_id, dtype=np.int64),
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
    all_fl = np.concatenate(
        [
            np.diff(np.asarray(tr.feed_indptr, dtype=np.int64)),
            np.diff(np.asarray(val.feed_indptr, dtype=np.int64)),
            np.diff(np.asarray(te.feed_indptr, dtype=np.int64)),
        ]
    )

    n_anon_feeds = int(np.sum(all_uid == 0))
    # Строгий фильтр user_id > 0: user_id == 0 никогда не попадает в группировку!
    nz_idx = np.flatnonzero(all_uid > 0)
    if len(nz_idx) == 0:
        return {
            "n_anon_feeds_zeroed": n_anon_feeds,
            "n_repeat_users_active": 0,
            "n_repeat_feeds_active": 0,
            "elapsed_sec": round(time.time() - t0, 2),
        }

    u_nz = all_uid[nz_idx]
    t_nz = all_ts[nz_idx]
    f_nz = all_fid[nz_idx]
    order_rel = np.lexsort((f_nz, t_nz, u_nz))
    order = nz_idx[order_rel]
    del u_nz, t_nz, f_nz, order_rel, nz_idx

    s_uid = all_uid[order]
    s_ts = np.ascontiguousarray(all_ts[order], dtype=np.int64)
    s_split = np.ascontiguousarray(all_split[order], dtype=np.int8)
    s_lf = np.ascontiguousarray(all_lf[order], dtype=np.int32)
    s_fl = np.ascontiguousarray(all_fl[order], dtype=np.int64)
    del all_uid, all_ts, all_fid, all_split, all_lf, all_fl, order

    # Границы групп пользователей с >= 2 лентами И строго > 1 уникального feed_ts
    chg = np.flatnonzero(s_uid[1:] != s_uid[:-1]) + 1
    starts = np.concatenate([np.array([0], dtype=np.int64), chg.astype(np.int64)])
    ends = np.concatenate([chg.astype(np.int64), np.array([len(s_uid)], dtype=np.int64)])
    del s_uid, chg

    active_mask = ((ends - starts) >= 2) & (s_ts[ends - 1] > s_ts[starts])
    grp_starts = np.ascontiguousarray(starts[active_mask], dtype=np.int64)
    grp_ends = np.ascontiguousarray(ends[active_mask], dtype=np.int64)
    n_repeat_users = int(len(grp_starts))
    n_repeat_feeds = int(np.sum(grp_ends - grp_starts))
    del starts, ends, active_mask

    if verbose:
        print(
            f"[Block 4] Repeat real users (user_id > 0, >1 ts): {n_repeat_users:,} "
            f"({n_repeat_feeds:,} feeds) | anon user_id==0 feeds strictly zeroed: {n_anon_feeds:,}",
            flush=True,
        )

    if n_repeat_users == 0:
        return {
            "n_anon_feeds_zeroed": n_anon_feeds,
            "n_repeat_users_active": 0,
            "n_repeat_feeds_active": 0,
            "elapsed_sec": round(time.time() - t0, 2),
        }

    # Определяем верхнюю границу category_id для O(1) массива категорий
    max_cat = 63
    for sp in splits:
        if sp.n_cands > 0:
            cmax = int(np.max(sp.cand_cat_id))
            if cmax > max_cat:
                max_cat = cmax
    cat_cap = np.int64(max(64, max_cat + 1))

    # Разбиваем повторных пользователей на чанки с оценкой max_prev_cands для ht_cap
    fl_prefix = np.empty(len(s_fl) + 1, dtype=np.int64)
    fl_prefix[0] = 0
    np.cumsum(s_fl, out=fl_prefix[1:])
    user_tot_cands = fl_prefix[grp_ends] - fl_prefix[grp_starts]
    del fl_prefix, s_fl

    eff_chunks = max(1, min(n_chunks, n_repeat_users))
    chunk_u_ptr = np.linspace(0, n_repeat_users, eff_chunks + 1, dtype=np.int64)
    chunk_ht_cap = np.empty(eff_chunks, dtype=np.int64)
    for ch in range(eff_chunks):
        c0, c1 = int(chunk_u_ptr[ch]), int(chunk_u_ptr[ch + 1])
        mx = int(np.max(user_tot_cands[c0:c1])) if c1 > c0 else 16
        chunk_ht_cap[ch] = np.int64(_next_pow2(max(64, 2 * mx + 8)))
    del user_tot_cands

    # Zero-copy uint16 представления item_emb_fp16 для точного LUT-декодирования в Numba
    tr_emb_u16 = as_raw_ndarray(tr.item_emb_fp16).view(np.uint16)
    val_emb_u16 = as_raw_ndarray(val.item_emb_fp16).view(np.uint16)
    te_emb_u16 = as_raw_ndarray(te.item_emb_fp16).view(np.uint16)

    _compute_fatigue_chunks_nb(
        chunk_u_ptr,
        chunk_ht_cap,
        grp_starts,
        grp_ends,
        s_ts,
        s_split,
        s_lf,
        np.int64(max_prev_embs),
        cat_cap,
        FP16_LUT,
        as_raw_ndarray(tr.feed_indptr),
        as_raw_ndarray(tr.cand_item_id),
        as_raw_ndarray(tr.cand_cat_id),
        as_raw_ndarray(tr.cand_emb_idx),
        tr_emb_u16,
        as_raw_ndarray(out_tr),
        as_raw_ndarray(val.feed_indptr),
        as_raw_ndarray(val.cand_item_id),
        as_raw_ndarray(val.cand_cat_id),
        as_raw_ndarray(val.cand_emb_idx),
        val_emb_u16,
        as_raw_ndarray(out_val),
        as_raw_ndarray(te.feed_indptr),
        as_raw_ndarray(te.cand_item_id),
        as_raw_ndarray(te.cand_cat_id),
        as_raw_ndarray(te.cand_emb_idx),
        te_emb_u16,
        as_raw_ndarray(out_te),
        col_start,
    )

    elapsed = round(time.time() - t0, 2)
    if verbose:
        print(f"[Block 4] Cross-feed fatigue complete in {elapsed}s", flush=True)

    return {
        "n_anon_feeds_zeroed": n_anon_feeds,
        "n_repeat_users_active": n_repeat_users,
        "n_repeat_feeds_active": n_repeat_feeds,
        "max_prev_embs": int(max_prev_embs),
        "elapsed_sec": elapsed,
    }
