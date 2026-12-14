"""Блок 2 — Свежий граф историй X_hist_fresh и SVD-128 (дневные каузальные снимки < d МСК).

Для каждого календарного дня d по МСК (`(feed_ts + 3*3600) // 86400`) across train+val+test:
- Граф строится СТРОГО по завершённым дням в скользящем окне `[d - window_days, d - 1]`
  (по умолчанию 14 завершённых дней < d). Для первого дня train окно пусто -> 0.0.
- В активный словарь попадают товары с document frequency `>= 2` лент в окне `< d`,
  упорядоченные детерминированно по item_id.
- Веса матрицы feed × item: `1.0` для `et == 1`, `2.0` для `et >= 2` (с дедупликацией
  внутри ленты по max весу).
- Прямое построение разреженной CSC-матрицы `X` -> блочный по столбцам Randomized SVD
  (`n_components = 128`, поддержка ускорения на CUDA при `--device cuda` и многоядерного
  Numba SpMM на CPU) с пиковым потреблением VRAM < 5 ГБ даже при 30M столбцов.
- Для каждого кандидата c на дне d и до 32 самых свежих различных активных товаров
  истории `h != c` считаются 8 признаков:
  `fresh_cooc_cos_{max,mean}`, `fresh_svd128_cos_{max,mean}`,
  `fresh_svd128_dot_{max,mean}`, `fresh_has_pair`, `fresh_has_svd`.
"""

from __future__ import annotations

import gc
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from numba import njit, prange

from . import (
    BLOCK2_SLICE,
    SplitMemmap,
    as_raw_ndarray,
    build_unique_item_vocab,
    msk_day_from_ts,
)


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


@njit(inline="always")
def _sort_cid_w_inplace(
    cids: np.ndarray, ws: np.ndarray, start: np.int64, n: np.int64
) -> None:
    gap = np.int64(1)
    while gap < n // 3:
        gap = gap * 3 + 1
    while gap >= 1:
        for i in range(gap, n):
            key_c = cids[start + i]
            key_w = ws[start + i]
            j = i
            while j >= gap and cids[start + j - gap] > key_c:
                cids[start + j] = cids[start + j - gap]
                ws[start + j] = ws[start + j - gap]
                j -= gap
            cids[start + j] = key_c
            ws[start + j] = key_w
        gap //= 3


@njit(parallel=True)
def _zero_block2_nb(out_arr: np.ndarray, col_start: np.int64) -> None:
    n = out_arr.shape[0]
    for i in prange(n):
        for c in range(8):
            out_arr[i, col_start + c] = np.float32(0.0)


@njit
def _day_hist_raw_offsets_nb(
    day_split: np.ndarray,
    day_lf: np.ndarray,
    p0: np.int64,
    p1: np.int64,
    tr_h_ptr: np.ndarray,
    val_h_ptr: np.ndarray,
    te_h_ptr: np.ndarray,
) -> np.ndarray:
    nf = p1 - p0
    off = np.empty(nf + 1, dtype=np.int64)
    acc = np.int64(0)
    off[0] = 0
    for k in range(nf):
        sp = day_split[p0 + k]
        lf = day_lf[p0 + k]
        if sp == 0:
            acc += tr_h_ptr[lf + 1] - tr_h_ptr[lf]
        elif sp == 1:
            acc += val_h_ptr[lf + 1] - val_h_ptr[lf]
        else:
            acc += te_h_ptr[lf + 1] - te_h_ptr[lf]
        off[k + 1] = acc
    return off


@njit(parallel=True)
def _extract_dedup_pass1_nb(
    day_split: np.ndarray,
    day_lf: np.ndarray,
    p0: np.int64,
    p1: np.int64,
    raw_off: np.ndarray,
    uniq_items: np.ndarray,
    tr_h_ptr: np.ndarray,
    tr_h_item: np.ndarray,
    tr_h_et: np.ndarray,
    val_h_ptr: np.ndarray,
    val_h_item: np.ndarray,
    val_h_et: np.ndarray,
    te_h_ptr: np.ndarray,
    te_h_item: np.ndarray,
    te_h_et: np.ndarray,
    tmp_cid: np.ndarray,
    tmp_w: np.ndarray,
    dedup_lens: np.ndarray,
) -> None:
    nf = p1 - p0
    for k in prange(nf):
        sp = day_split[p0 + k]
        lf = day_lf[p0 + k]
        if sp == 0:
            hs, he = tr_h_ptr[lf], tr_h_ptr[lf + 1]
            h_item, h_et = tr_h_item, tr_h_et
        elif sp == 1:
            hs, he = val_h_ptr[lf], val_h_ptr[lf + 1]
            h_item, h_et = val_h_item, val_h_et
        else:
            hs, he = te_h_ptr[lf], te_h_ptr[lf + 1]
            h_item, h_et = te_h_item, te_h_et

        base = raw_off[k]
        valid_n = np.int64(0)
        for row in range(hs, he):
            cid = _bsearch_i64(uniq_items, h_item[row])
            if cid >= 0:
                tmp_cid[base + valid_n] = cid
                tmp_w[base + valid_n] = np.uint8(2) if h_et[row] >= 2 else np.uint8(1)
                valid_n += 1

        if valid_n == 0:
            dedup_lens[k] = np.int64(0)
            continue

        _sort_cid_w_inplace(tmp_cid, tmp_w, base, valid_n)

        out_len = np.int64(0)
        prev_c = tmp_cid[base]
        prev_w = tmp_w[base]
        for i in range(1, valid_n):
            cc = tmp_cid[base + i]
            ww = tmp_w[base + i]
            if cc == prev_c:
                if ww > prev_w:
                    prev_w = ww
            else:
                tmp_cid[base + out_len] = prev_c
                tmp_w[base + out_len] = prev_w
                out_len += 1
                prev_c = cc
                prev_w = ww
        tmp_cid[base + out_len] = prev_c
        tmp_w[base + out_len] = prev_w
        out_len += 1
        dedup_lens[k] = out_len


@njit(parallel=True)
def _compact_dedup_pass2_nb(
    raw_off: np.ndarray,
    dedup_indptr: np.ndarray,
    tmp_cid: np.ndarray,
    tmp_w: np.ndarray,
    out_cid: np.ndarray,
    out_w: np.ndarray,
) -> None:
    nf = dedup_indptr.shape[0] - 1
    for k in prange(nf):
        src0 = raw_off[k]
        dst0 = dedup_indptr[k]
        cnt = dedup_indptr[k + 1] - dst0
        for i in range(cnt):
            out_cid[dst0 + i] = tmp_cid[src0 + i]
            out_w[dst0 + i] = tmp_w[src0 + i]


@njit
def _update_df_nb(day_cid: np.ndarray, win_item_df: np.ndarray, delta: np.int32) -> None:
    n = day_cid.shape[0]
    for i in range(n):
        win_item_df[day_cid[i]] += delta


@njit
def _fill_csc_from_day_nb(
    day_indptr: np.ndarray,
    day_cid: np.ndarray,
    day_w: np.ndarray,
    row_offset: np.int32,
    cid_to_active: np.ndarray,
    write_ptr: np.ndarray,
    csc_row_idx: np.ndarray,
    csc_data: np.ndarray,
) -> None:
    nf = day_indptr.shape[0] - 1
    for k in range(nf):
        r = row_offset + np.int32(k)
        s = day_indptr[k]
        e = day_indptr[k + 1]
        for p in range(s, e):
            a = cid_to_active[day_cid[p]]
            if a >= 0:
                dst = write_ptr[a]
                csc_row_idx[dst] = r
                csc_data[dst] = np.float32(day_w[p])
                write_ptr[a] = dst + 1


@njit(parallel=True)
def _compute_col_norms_nb(
    csc_indptr: np.ndarray,
    csc_data: np.ndarray,
    col_norm: np.ndarray,
) -> None:
    n_cols = csc_indptr.shape[0] - 1
    for a in prange(n_cols):
        p0 = csc_indptr[a]
        p1 = csc_indptr[a + 1]
        s2 = np.float64(0.0)
        for p in range(p0, p1):
            v = np.float64(csc_data[p])
            s2 += v * v
        col_norm[a] = np.float32(math.sqrt(s2))


@njit
def _csc_block_to_csr_nb(
    csc_indptr: np.ndarray,
    csc_row_idx: np.ndarray,
    csc_data: np.ndarray,
    c0: np.int64,
    c1: np.int64,
    n_rows: np.int64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    p0 = csc_indptr[c0]
    p1 = csc_indptr[c1]
    bnnz = p1 - p0
    bc = c1 - c0

    csr_indptr = np.zeros(n_rows + 1, dtype=np.int64)
    for p in range(p0, p1):
        csr_indptr[csc_row_idx[p] + 1] += 1
    for r in range(n_rows):
        csr_indptr[r + 1] += csr_indptr[r]

    csr_col = np.empty(bnnz, dtype=np.int32)
    csr_val = np.empty(bnnz, dtype=np.float32)
    wptr = csr_indptr[:-1].copy()

    for j in range(bc):
        s = csc_indptr[c0 + j]
        e = csc_indptr[c0 + j + 1]
        j32 = np.int32(j)
        for p in range(s, e):
            r = csc_row_idx[p]
            dst = wptr[r]
            csr_col[dst] = j32
            csr_val[dst] = csc_data[p]
            wptr[r] = dst + 1

    return csr_indptr, csr_col, csr_val


@njit(parallel=True)
def _spmm_csc_t_dense_nb(
    csc_indptr: np.ndarray,
    csc_row_idx: np.ndarray,
    csc_data: np.ndarray,
    c0: np.int64,
    c1: np.int64,
    Q: np.ndarray,
    W_out: np.ndarray,
) -> None:
    """W_out[j, :] = X_b[:, j]^T @ Q (параллельно по столбцам j -> 0 гонок, битово детерминировано)."""
    bc = c1 - c0
    r_dim = Q.shape[1]
    for j in prange(bc):
        s = csc_indptr[c0 + j]
        e = csc_indptr[c0 + j + 1]
        for m in range(r_dim):
            W_out[j, m] = np.float32(0.0)
        for p in range(s, e):
            row = csc_row_idx[p]
            val = csc_data[p]
            for m in range(r_dim):
                W_out[j, m] += val * Q[row, m]


@njit(parallel=True)
def _spmm_csr_dense_add_nb(
    csr_indptr: np.ndarray,
    csr_col: np.ndarray,
    csr_val: np.ndarray,
    W_b: np.ndarray,
    Y_acc: np.ndarray,
) -> None:
    """Y_acc[row, :] += X_b[row, :] @ W_b (параллельно по строкам -> 0 гонок, битово детерминировано)."""
    n_rows = csr_indptr.shape[0] - 1
    r_dim = W_b.shape[1]
    for row in prange(n_rows):
        s = csr_indptr[row]
        e = csr_indptr[row + 1]
        if s >= e:
            continue
        for p in range(s, e):
            col = csr_col[p]
            val = csr_val[p]
            for m in range(r_dim):
                Y_acc[row, m] += val * W_b[col, m]


@njit(parallel=True)
def _project_query_items_nb(
    query_active_ids: np.ndarray,
    csc_indptr: np.ndarray,
    csc_row_idx: np.ndarray,
    csc_data: np.ndarray,
    Q_basis: np.ndarray,
    proj: np.ndarray,
    E_dot: np.ndarray,
    V_cos: np.ndarray,
    has_svd_vec: np.ndarray,
) -> None:
    """Для каждого активного товара на дне d считает E_dot = (X[:, a]^T Q) @ proj и V_cos."""
    nq = query_active_ids.shape[0]
    if nq == 0:
        return
    r_dim = Q_basis.shape[1]
    k_eff = proj.shape[1]
    n_chunks = 64 if nq >= 64 else nq
    for ch in prange(n_chunks):
        q0 = (nq * ch) // n_chunks
        q1 = (nq * (ch + 1)) // n_chunks
        b_vec = np.empty(r_dim, dtype=np.float32)
        for qi in range(q0, q1):
            a = query_active_ids[qi]
            s = csc_indptr[a]
            e = csc_indptr[a + 1]
            for j in range(r_dim):
                b_vec[j] = np.float32(0.0)
            for p in range(s, e):
                row = csc_row_idx[p]
                val = csc_data[p]
                for j in range(r_dim):
                    b_vec[j] += val * Q_basis[row, j]

            norm2 = np.float64(0.0)
            for m in range(k_eff):
                acc = np.float64(0.0)
                for j in range(r_dim):
                    acc += np.float64(b_vec[j]) * np.float64(proj[j, m])
                v32 = np.float32(acc)
                E_dot[qi, m] = v32
                norm2 += np.float64(v32) * np.float64(v32)

            if norm2 > 1e-24:
                inv_n = np.float32(1.0 / math.sqrt(norm2))
                for m in range(k_eff):
                    V_cos[qi, m] = E_dot[qi, m] * inv_n
                has_svd_vec[qi] = np.uint8(1)
            else:
                for m in range(k_eff):
                    V_cos[qi, m] = np.float32(0.0)
                has_svd_vec[qi] = np.uint8(0)


@njit(parallel=True)
def _mark_day_query_active_nb(
    day_split: np.ndarray,
    day_lf: np.ndarray,
    p0: np.int64,
    p1: np.int64,
    uniq_items: np.ndarray,
    cid_to_active: np.ndarray,
    tr_c_ptr: np.ndarray,
    tr_c_item: np.ndarray,
    tr_h_ptr: np.ndarray,
    tr_h_item: np.ndarray,
    val_c_ptr: np.ndarray,
    val_c_item: np.ndarray,
    val_h_ptr: np.ndarray,
    val_h_item: np.ndarray,
    te_c_ptr: np.ndarray,
    te_c_item: np.ndarray,
    te_h_ptr: np.ndarray,
    te_h_item: np.ndarray,
    active_used: np.ndarray,
) -> None:
    nf = p1 - p0
    for k in prange(nf):
        sp = day_split[p0 + k]
        lf = day_lf[p0 + k]
        if sp == 0:
            cs, ce = tr_c_ptr[lf], tr_c_ptr[lf + 1]
            hs, he = tr_h_ptr[lf], tr_h_ptr[lf + 1]
            c_it, h_it = tr_c_item, tr_h_item
        elif sp == 1:
            cs, ce = val_c_ptr[lf], val_c_ptr[lf + 1]
            hs, he = val_h_ptr[lf], val_h_ptr[lf + 1]
            c_it, h_it = val_c_item, val_h_item
        else:
            cs, ce = te_c_ptr[lf], te_c_ptr[lf + 1]
            hs, he = te_h_ptr[lf], te_h_ptr[lf + 1]
            c_it, h_it = te_c_item, te_h_item

        for r in range(cs, ce):
            cid = _bsearch_i64(uniq_items, c_it[r])
            if cid >= 0:
                a = cid_to_active[cid]
                if a >= 0:
                    active_used[a] = np.uint8(1)
        for r in range(hs, he):
            cid = _bsearch_i64(uniq_items, h_it[r])
            if cid >= 0:
                a = cid_to_active[cid]
                if a >= 0:
                    active_used[a] = np.uint8(1)


@njit(inline="always")
def _csc_col_dot(
    csc_row_idx: np.ndarray,
    csc_data: np.ndarray,
    a0: np.int64,
    a1: np.int64,
    b0: np.int64,
    b1: np.int64,
) -> np.float32:
    la = a1 - a0
    lb = b1 - b0
    if la <= 0 or lb <= 0:
        return np.float32(0.0)
    if csc_row_idx[a1 - 1] < csc_row_idx[b0] or csc_row_idx[b1 - 1] < csc_row_idx[a0]:
        return np.float32(0.0)

    # Убедимся, что a — более короткий столбец
    if la > lb:
        a0, b0 = b0, a0
        a1, b1 = b1, a1
        la, lb = lb, la

    acc = np.float64(0.0)
    if la * 8 < lb:
        # Монотонный бинарный поиск по более длинному столбцу
        blo = b0
        for ia in range(a0, a1):
            key = csc_row_idx[ia]
            if blo >= b1 or key > csc_row_idx[b1 - 1]:
                break
            lo = blo
            hi = b1
            while lo < hi:
                mid = (lo + hi) >> 1
                if csc_row_idx[mid] < key:
                    lo = mid + 1
                else:
                    hi = mid
            blo = lo
            if blo < b1 and csc_row_idx[blo] == key:
                acc += np.float64(csc_data[ia]) * np.float64(csc_data[blo])
                blo += 1
    else:
        ia = a0
        ib = b0
        while ia < a1 and ib < b1:
            ra = csc_row_idx[ia]
            rb = csc_row_idx[ib]
            if ra == rb:
                acc += np.float64(csc_data[ia]) * np.float64(csc_data[ib])
                ia += 1
                ib += 1
            elif ra < rb:
                ia += 1
            else:
                ib += 1
    return np.float32(acc)


@njit(parallel=True)
def _score_day_feeds_nb(
    day_split: np.ndarray,
    day_lf: np.ndarray,
    p0: np.int64,
    p1: np.int64,
    max_hist_items: np.int64,
    uniq_items: np.ndarray,
    cid_to_active: np.ndarray,
    active_to_q: np.ndarray,
    csc_indptr: np.ndarray,
    csc_row_idx: np.ndarray,
    csc_data: np.ndarray,
    col_norm: np.ndarray,
    E_dot: np.ndarray,
    V_cos: np.ndarray,
    has_svd_vec: np.ndarray,
    tr_c_ptr: np.ndarray,
    tr_c_item: np.ndarray,
    tr_h_ptr: np.ndarray,
    tr_h_item: np.ndarray,
    out_tr: np.ndarray,
    val_c_ptr: np.ndarray,
    val_c_item: np.ndarray,
    val_h_ptr: np.ndarray,
    val_h_item: np.ndarray,
    out_val: np.ndarray,
    te_c_ptr: np.ndarray,
    te_c_item: np.ndarray,
    te_h_ptr: np.ndarray,
    te_h_item: np.ndarray,
    out_te: np.ndarray,
    col_start: np.int64,
) -> None:
    nf = p1 - p0
    k_eff = V_cos.shape[1]
    buf_cap = max_hist_items + 1

    for k in prange(nf):
        sp = day_split[p0 + k]
        lf = day_lf[p0 + k]
        if sp == 0:
            cs, ce = tr_c_ptr[lf], tr_c_ptr[lf + 1]
            hs, he = tr_h_ptr[lf], tr_h_ptr[lf + 1]
            c_it, h_it, out = tr_c_item, tr_h_item, out_tr
        elif sp == 1:
            cs, ce = val_c_ptr[lf], val_c_ptr[lf + 1]
            hs, he = val_h_ptr[lf], val_h_ptr[lf + 1]
            c_it, h_it, out = val_c_item, val_h_item, out_val
        else:
            cs, ce = te_c_ptr[lf], te_c_ptr[lf + 1]
            hs, he = te_h_ptr[lf], te_h_ptr[lf + 1]
            c_it, h_it, out = te_c_item, te_h_item, out_te

        if hs >= he or cs >= ce:
            continue

        # Собираем до (max_hist_items + 1) самых свежих различных активных товаров истории
        h_act = np.empty(buf_cap, dtype=np.int32)
        h_q = np.empty(buf_cap, dtype=np.int32)
        n_h = np.int64(0)
        for hp in range(hs, he):
            cid = _bsearch_i64(uniq_items, h_it[hp])
            if cid < 0:
                continue
            a_h = cid_to_active[cid]
            if a_h < 0:
                continue
            q_h = active_to_q[a_h]
            if q_h < 0:
                continue
            dup = False
            for t in range(n_h):
                if h_act[t] == a_h:
                    dup = True
                    break
            if not dup:
                h_act[n_h] = a_h
                h_q[n_h] = q_h
                n_h += 1
                if n_h >= buf_cap:
                    break

        if n_h == 0:
            continue

        for row in range(cs, ce):
            cid_c = _bsearch_i64(uniq_items, c_it[row])
            if cid_c < 0:
                continue
            a_c = cid_to_active[cid_c]
            if a_c < 0:
                continue
            q_c = active_to_q[a_c]
            if q_c < 0:
                continue

            c_p0 = csc_indptr[a_c]
            c_p1 = csc_indptr[a_c + 1]
            c_nrm = col_norm[a_c]
            c_svd_ok = has_svd_vec[q_c] != 0

            cooc_max = np.float32(0.0)
            cooc_sum = np.float64(0.0)
            cooc_n = np.int32(0)
            has_pair = np.float32(0.0)

            svd_cos_max = np.float32(-2.0)
            svd_cos_sum = np.float64(0.0)
            svd_dot_max = np.float32(-1e30)
            svd_dot_sum = np.float64(0.0)
            svd_n = np.int32(0)

            used_h = np.int64(0)
            for hi in range(n_h):
                a_h = h_act[hi]
                # Строго h != c (исключаем самосовпадение)
                if a_h == a_c:
                    continue
                if used_h >= max_hist_items:
                    break
                used_h += 1

                # 1) Точный свежий cooc cosine
                h_nrm = col_norm[a_h]
                denom = c_nrm * h_nrm
                if denom > np.float32(1e-12):
                    sp_dot = _csc_col_dot(
                        csc_row_idx,
                        csc_data,
                        c_p0,
                        c_p1,
                        csc_indptr[a_h],
                        csc_indptr[a_h + 1],
                    )
                    cooc_c = sp_dot / denom
                    if cooc_c > np.float32(1.0):
                        cooc_c = np.float32(1.0)
                    elif cooc_c < np.float32(0.0):
                        cooc_c = np.float32(0.0)
                else:
                    cooc_c = np.float32(0.0)

                if cooc_c > np.float32(0.0):
                    has_pair = np.float32(1.0)
                if cooc_c > cooc_max:
                    cooc_max = cooc_c
                cooc_sum += np.float64(cooc_c)
                cooc_n += np.int32(1)

                # 2) SVD-128 cosine & dot
                q_h = h_q[hi]
                if c_svd_ok and (has_svd_vec[q_h] != 0):
                    scos = np.float32(0.0)
                    sdot = np.float32(0.0)
                    for m in range(k_eff):
                        scos += V_cos[q_c, m] * V_cos[q_h, m]
                        sdot += E_dot[q_c, m] * E_dot[q_h, m]
                    if scos > np.float32(1.0):
                        scos = np.float32(1.0)
                    elif scos < np.float32(-1.0):
                        scos = np.float32(-1.0)

                    if svd_n == 0 or scos > svd_cos_max:
                        svd_cos_max = scos
                    if svd_n == 0 or sdot > svd_dot_max:
                        svd_dot_max = sdot
                    svd_cos_sum += np.float64(scos)
                    svd_dot_sum += np.float64(sdot)
                    svd_n += np.int32(1)

            if cooc_n > 0:
                out[row, col_start + 0] = cooc_max
                out[row, col_start + 1] = np.float32(cooc_sum / float(cooc_n))
            if svd_n > 0:
                out[row, col_start + 2] = svd_cos_max
                out[row, col_start + 3] = np.float32(svd_cos_sum / float(svd_n))
                out[row, col_start + 4] = svd_dot_max
                out[row, col_start + 5] = np.float32(svd_dot_sum / float(svd_n))
            out[row, col_start + 6] = has_pair
            out[row, col_start + 7] = np.float32(1.0) if svd_n > 0 else np.float32(0.0)


def _finalize_svd_proj(
    gram: np.ndarray, k_eff: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Из симметричной матрицы Грама B^T B (r × r, float64) строит проекцию U_b @ diag(1/sqrt(S))."""
    gram_sym = 0.5 * (gram + gram.T)
    eigvals, eigvecs = np.linalg.eigh(gram_sym)
    # eigh возвращает по возрастанию -> разворачиваем в убывание
    eigvals = eigvals[::-1]
    eigvecs = eigvecs[:, ::-1]

    s_vals = np.sqrt(np.maximum(eigvals[:k_eff], 0.0))
    u_small = eigvecs[:, :k_eff]

    s_max = float(s_vals[0]) if len(s_vals) > 0 else 0.0
    thresh = 1e-6 * max(s_max, 1e-12)
    inv_sqrt_s = np.where(s_vals > thresh, 1.0 / np.sqrt(np.maximum(s_vals, 1e-30)), 0.0)
    proj = np.ascontiguousarray((u_small * inv_sqrt_s[None, :]).astype(np.float32))
    return proj, s_vals


def _randomized_svd_basis_cpu(
    csc_indptr: np.ndarray,
    csc_row_idx: np.ndarray,
    csc_data: np.ndarray,
    n_rows: int,
    n_cols: int,
    k_eff: int,
    n_oversamples: int,
    n_iter: int,
    seed: int,
    col_block_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Детерминированный блочный по столбцам Randomized SVD на CPU (Numba parallel SpMM)."""
    r_dim = min(k_eff + n_oversamples, n_rows, n_cols)
    rng = np.random.default_rng(seed)
    Q = rng.standard_normal((n_rows, r_dim)).astype(np.float32)
    Q, _ = np.linalg.qr(Q, mode="reduced")
    Q = np.ascontiguousarray(Q, dtype=np.float32)

    Y_acc = np.empty((n_rows, r_dim), dtype=np.float32)

    for _ in range(n_iter):
        Y_acc.fill(0.0)
        for c0 in range(0, n_cols, col_block_size):
            c1 = min(c0 + col_block_size, n_cols)
            p0 = int(csc_indptr[c0])
            p1 = int(csc_indptr[c1])
            if p1 <= p0:
                continue
            bc = c1 - c0
            W_b = np.empty((bc, r_dim), dtype=np.float32)
            _spmm_csc_t_dense_nb(
                csc_indptr, csc_row_idx, csc_data, np.int64(c0), np.int64(c1), Q, W_b
            )
            csr_ptr, csr_col, csr_val = _csc_block_to_csr_nb(
                csc_indptr,
                csc_row_idx,
                csc_data,
                np.int64(c0),
                np.int64(c1),
                np.int64(n_rows),
            )
            _spmm_csr_dense_add_nb(csr_ptr, csr_col, csr_val, W_b, Y_acc)
            del W_b, csr_ptr, csr_col, csr_val

        Q, _ = np.linalg.qr(Y_acc, mode="reduced")
        Q = np.ascontiguousarray(Q, dtype=np.float32)

    del Y_acc

    # Финальный проход: накапливаем матрицу Грама B^T B в float64
    gram = np.zeros((r_dim, r_dim), dtype=np.float64)
    for c0 in range(0, n_cols, col_block_size):
        c1 = min(c0 + col_block_size, n_cols)
        p0 = int(csc_indptr[c0])
        p1 = int(csc_indptr[c1])
        if p1 <= p0:
            continue
        bc = c1 - c0
        B_b = np.empty((bc, r_dim), dtype=np.float32)
        _spmm_csc_t_dense_nb(
            csc_indptr, csc_row_idx, csc_data, np.int64(c0), np.int64(c1), Q, B_b
        )
        B_f64 = B_b.astype(np.float64)
        gram += B_f64.T @ B_f64
        del B_b, B_f64

    proj, s_vals = _finalize_svd_proj(gram, k_eff)
    return Q, proj, s_vals


def _randomized_svd_basis_gpu(
    csc_indptr: np.ndarray,
    csc_row_idx: np.ndarray,
    csc_data: np.ndarray,
    n_rows: int,
    n_cols: int,
    k_eff: int,
    n_oversamples: int,
    n_iter: int,
    seed: int,
    col_block_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Блочный по столбцам Randomized SVD на CUDA (пик VRAM < 5 ГБ даже при 30M столбцов)."""
    import torch

    r_dim = min(k_eff + n_oversamples, n_rows, n_cols)
    rng = np.random.default_rng(seed)
    Q_np = rng.standard_normal((n_rows, r_dim)).astype(np.float32)

    with torch.no_grad():
        Q = torch.from_numpy(Q_np).to("cuda", dtype=torch.float32)
        del Q_np
        Q, _ = torch.linalg.qr(Q, mode="reduced")
        Q = Q.contiguous()

        Y_acc = torch.empty((n_rows, r_dim), dtype=torch.float32, device="cuda")

        for _ in range(n_iter):
            Y_acc.zero_()
            for c0 in range(0, n_cols, col_block_size):
                c1 = min(c0 + col_block_size, n_cols)
                p0 = int(csc_indptr[c0])
                p1 = int(csc_indptr[c1])
                if p1 <= p0:
                    continue
                bc = c1 - c0

                # X_b^T в CSR — это буквально срез CSC без конвертации
                crow_t = torch.from_numpy(
                    (csc_indptr[c0 : c1 + 1] - p0).astype(np.int64, copy=False)
                ).to("cuda")
                col_t = torch.from_numpy(
                    csc_row_idx[p0:p1].astype(np.int64, copy=False)
                ).to("cuda")
                val_t = torch.from_numpy(csc_data[p0:p1]).to("cuda", dtype=torch.float32)
                X_b_T_csr = torch.sparse_csr_tensor(
                    crow_t, col_t, val_t, size=(bc, n_rows), dtype=torch.float32, device="cuda"
                )
                W_b = torch.sparse.mm(X_b_T_csr, Q).contiguous()
                del X_b_T_csr, crow_t, col_t, val_t

                # X_b в CSR для стабильного и быстрого cuSPARSE CSR @ dense
                csr_ptr, csr_col, csr_val = _csc_block_to_csr_nb(
                    csc_indptr,
                    csc_row_idx,
                    csc_data,
                    np.int64(c0),
                    np.int64(c1),
                    np.int64(n_rows),
                )
                crow_f = torch.from_numpy(csr_ptr.astype(np.int64, copy=False)).to("cuda")
                col_f = torch.from_numpy(csr_col.astype(np.int64, copy=False)).to("cuda")
                val_f = torch.from_numpy(csr_val).to("cuda", dtype=torch.float32)
                X_b_csr = torch.sparse_csr_tensor(
                    crow_f, col_f, val_f, size=(n_rows, bc), dtype=torch.float32, device="cuda"
                )
                Y_acc.add_(torch.sparse.mm(X_b_csr, W_b))
                del X_b_csr, crow_f, col_f, val_f, W_b, csr_ptr, csr_col, csr_val

            Q, _ = torch.linalg.qr(Y_acc, mode="reduced")
            Q = Q.contiguous()

        del Y_acc

        gram_gpu = torch.zeros((r_dim, r_dim), dtype=torch.float64, device="cuda")
        for c0 in range(0, n_cols, col_block_size):
            c1 = min(c0 + col_block_size, n_cols)
            p0 = int(csc_indptr[c0])
            p1 = int(csc_indptr[c1])
            if p1 <= p0:
                continue
            bc = c1 - c0
            crow_t = torch.from_numpy(
                (csc_indptr[c0 : c1 + 1] - p0).astype(np.int64, copy=False)
            ).to("cuda")
            col_t = torch.from_numpy(
                csc_row_idx[p0:p1].astype(np.int64, copy=False)
            ).to("cuda")
            val_t = torch.from_numpy(csc_data[p0:p1]).to("cuda", dtype=torch.float32)
            X_b_T_csr = torch.sparse_csr_tensor(
                crow_t, col_t, val_t, size=(bc, n_rows), dtype=torch.float32, device="cuda"
            )
            B_b = torch.sparse.mm(X_b_T_csr, Q).to(torch.float64)
            gram_gpu.add_(B_b.T @ B_b)
            del X_b_T_csr, crow_t, col_t, val_t, B_b

        Q_out = np.ascontiguousarray(Q.cpu().numpy(), dtype=np.float32)
        gram_np = gram_gpu.cpu().numpy()
        del Q, gram_gpu
        torch.cuda.empty_cache()

    proj, s_vals = _finalize_svd_proj(gram_np, k_eff)
    return Q_out, proj, s_vals


def _resolve_use_cuda(device: str) -> bool:
    if device == "cpu":
        return False
    try:
        import torch

        avail = bool(torch.cuda.is_available())
    except ImportError:
        avail = False
    if device == "cuda" and not avail:
        raise RuntimeError("--device cuda requested, but PyTorch CUDA is not available.")
    return avail


def _extract_day_history(
    day_split: np.ndarray,
    day_lf: np.ndarray,
    p0: int,
    p1: int,
    uniq_items: np.ndarray,
    tr_h_ptr: np.ndarray,
    tr_h_item: np.ndarray,
    tr_h_et: np.ndarray,
    val_h_ptr: np.ndarray,
    val_h_item: np.ndarray,
    val_h_et: np.ndarray,
    te_h_ptr: np.ndarray,
    te_h_item: np.ndarray,
    te_h_et: np.ndarray,
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    nf = p1 - p0
    raw_off = _day_hist_raw_offsets_nb(
        day_split, day_lf, np.int64(p0), np.int64(p1), tr_h_ptr, val_h_ptr, te_h_ptr
    )
    tot_raw = int(raw_off[-1])
    if tot_raw == 0:
        return (
            nf,
            np.zeros(nf + 1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.uint8),
        )

    tmp_cid = np.empty(tot_raw, dtype=np.int32)
    tmp_w = np.empty(tot_raw, dtype=np.uint8)
    dedup_lens = np.empty(nf, dtype=np.int64)

    _extract_dedup_pass1_nb(
        day_split,
        day_lf,
        np.int64(p0),
        np.int64(p1),
        raw_off,
        uniq_items,
        tr_h_ptr,
        tr_h_item,
        tr_h_et,
        val_h_ptr,
        val_h_item,
        val_h_et,
        te_h_ptr,
        te_h_item,
        te_h_et,
        tmp_cid,
        tmp_w,
        dedup_lens,
    )

    dedup_indptr = np.empty(nf + 1, dtype=np.int64)
    dedup_indptr[0] = 0
    np.cumsum(dedup_lens, out=dedup_indptr[1:])
    tot_dedup = int(dedup_indptr[-1])

    out_cid = np.empty(tot_dedup, dtype=np.int32)
    out_w = np.empty(tot_dedup, dtype=np.uint8)
    _compact_dedup_pass2_nb(raw_off, dedup_indptr, tmp_cid, tmp_w, out_cid, out_w)
    del tmp_cid, tmp_w, dedup_lens, raw_off
    return nf, dedup_indptr, out_cid, out_w


def compute_fresh_graph_svd(
    splits: Tuple[SplitMemmap, SplitMemmap, SplitMemmap],
    outputs: Tuple[np.ndarray, np.ndarray, np.ndarray],
    uniq_items: Optional[np.ndarray] = None,
    svd_dim: int = 128,
    window_days: int = 14,
    n_oversamples: int = 16,
    n_iter: int = 2,
    max_hist_items: int = 32,
    device: str = "auto",
    col_block_size: int = 1_000_000,
    verbose: bool = True,
) -> Dict[str, object]:
    """Строит Блок 2 (свежий граф историй X_hist_fresh + SVD-128, дневные снимки < d МСК)."""
    t0 = time.time()
    tr, val, te = splits
    out_tr, out_val, out_te = outputs

    col_start = np.int64(BLOCK2_SLICE[0])
    for out_arr in (out_tr, out_val, out_te):
        if len(out_arr) > 0:
            _zero_block2_nb(as_raw_ndarray(out_arr), col_start)

    if uniq_items is None:
        uniq_items = build_unique_item_vocab(splits)
    n_vocab = int(len(uniq_items))

    use_cuda = _resolve_use_cuda(device)
    if verbose:
        print(
            f"[Block 2] Fresh History Graph + SVD-{svd_dim} | window={window_days}d | "
            f"backend={'CUDA' if use_cuda else 'CPU-Numba'} | V={n_vocab:,}",
            flush=True,
        )

    n_all_feeds = tr.n_feeds + val.n_feeds + te.n_feeds
    if n_all_feeds == 0 or n_vocab == 0:
        return {
            "backend": "cuda" if use_cuda else "cpu",
            "svd_dim": int(svd_dim),
            "window_days": int(window_days),
            "n_days": 0,
            "days": [],
            "elapsed_sec": round(time.time() - t0, 2),
        }

    all_day = np.concatenate(
        [
            msk_day_from_ts(tr.feed_ts),
            msk_day_from_ts(val.feed_ts),
            msk_day_from_ts(te.feed_ts),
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

    # Сортируем по (msk_day, split, local_feed_idx) -> строго последовательный доступ внутри дня!
    order = np.lexsort((all_lf, all_split, all_day))
    day_sorted = np.ascontiguousarray(all_day[order], dtype=np.int64)
    day_split = np.ascontiguousarray(all_split[order], dtype=np.int8)
    day_lf = np.ascontiguousarray(all_lf[order], dtype=np.int32)
    del all_day, all_split, all_lf, order

    chg = np.flatnonzero(day_sorted[1:] != day_sorted[:-1]) + 1
    d_starts = np.concatenate([np.array([0], dtype=np.int64), chg.astype(np.int64)])
    day_ptr = np.concatenate([d_starts, np.array([n_all_feeds], dtype=np.int64)])
    unique_days = np.ascontiguousarray(day_sorted[d_starts], dtype=np.int64)
    n_days = int(len(unique_days))
    del day_sorted, chg, d_starts

    tr_c_ptr = as_raw_ndarray(tr.feed_indptr)
    tr_c_item = as_raw_ndarray(tr.cand_item_id)
    tr_h_ptr = as_raw_ndarray(tr.hist_indptr)
    tr_h_item = as_raw_ndarray(tr.hist_item_id)
    tr_h_et = as_raw_ndarray(tr.hist_event_type)
    out_tr_raw = as_raw_ndarray(out_tr)

    val_c_ptr = as_raw_ndarray(val.feed_indptr)
    val_c_item = as_raw_ndarray(val.cand_item_id)
    val_h_ptr = as_raw_ndarray(val.hist_indptr)
    val_h_item = as_raw_ndarray(val.hist_item_id)
    val_h_et = as_raw_ndarray(val.hist_event_type)
    out_val_raw = as_raw_ndarray(out_val)

    te_c_ptr = as_raw_ndarray(te.feed_indptr)
    te_c_item = as_raw_ndarray(te.cand_item_id)
    te_h_ptr = as_raw_ndarray(te.hist_indptr)
    te_h_item = as_raw_ndarray(te.hist_item_id)
    te_h_et = as_raw_ndarray(te.hist_event_type)
    out_te_raw = as_raw_ndarray(out_te)

    win_item_df = np.zeros(n_vocab, dtype=np.int32)
    cid_to_active = np.full(n_vocab, -1, dtype=np.int32)
    window_cache: Dict[int, Tuple[int, np.ndarray, np.ndarray, np.ndarray]] = {}
    win_day_list: List[int] = []
    day_summaries: List[Dict[str, object]] = []

    for di in range(n_days):
        t_day = time.time()
        d = int(unique_days[di])
        p0 = int(day_ptr[di])
        p1 = int(day_ptr[di + 1])
        nf_day = p1 - p0

        # 1) Вытесняем дни строго старше (d - window_days)
        min_keep_day = d - window_days
        while win_day_list and win_day_list[0] < min_keep_day:
            d_old = win_day_list.pop(0)
            _, _, old_cid, _ = window_cache.pop(d_old)
            if len(old_cid) > 0:
                _update_df_nb(old_cid, win_item_df, np.int32(-1))
            del old_cid

        n_win_days_used = len(win_day_list)
        n_win_feeds = sum(window_cache[dk][0] for dk in win_day_list)
        active_cids = np.flatnonzero(win_item_df >= 2).astype(np.int32)
        v_active = int(len(active_cids))

        svd_k_eff = 0
        n_query_active = 0
        nnz_win = 0
        s_top = 0.0

        # 2) Если окно < d непустое и содержит >= 2 активных товаров и >= 2 лент — считаем граф + SVD
        if v_active >= 2 and n_win_feeds >= 2:
            cid_to_active[active_cids] = np.arange(v_active, dtype=np.int32)

            csc_indptr = np.empty(v_active + 1, dtype=np.int64)
            csc_indptr[0] = 0
            np.cumsum(win_item_df[active_cids], dtype=np.int64, out=csc_indptr[1:])
            nnz_win = int(csc_indptr[-1])

            if nnz_win > 0:
                csc_row_idx = np.empty(nnz_win, dtype=np.int32)
                csc_data = np.empty(nnz_win, dtype=np.float32)
                write_ptr = csc_indptr[:-1].copy()

                row_offset = np.int32(0)
                for dk in win_day_list:
                    dk_nf, dk_indptr, dk_cid, dk_w = window_cache[dk]
                    if len(dk_cid) > 0:
                        _fill_csc_from_day_nb(
                            dk_indptr,
                            dk_cid,
                            dk_w,
                            row_offset,
                            cid_to_active,
                            write_ptr,
                            csc_row_idx,
                            csc_data,
                        )
                    row_offset += np.int32(dk_nf)
                del write_ptr

                col_norm = np.empty(v_active, dtype=np.float32)
                _compute_col_norms_nb(csc_indptr, csc_data, col_norm)

                # Находим множество активных товаров, реально встречающихся на дне d
                active_used = np.zeros(v_active, dtype=np.uint8)
                _mark_day_query_active_nb(
                    day_split,
                    day_lf,
                    np.int64(p0),
                    np.int64(p1),
                    uniq_items,
                    cid_to_active,
                    tr_c_ptr,
                    tr_c_item,
                    tr_h_ptr,
                    tr_h_item,
                    val_c_ptr,
                    val_c_item,
                    val_h_ptr,
                    val_h_item,
                    te_c_ptr,
                    te_c_item,
                    te_h_ptr,
                    te_h_item,
                    active_used,
                )
                query_active_ids = np.flatnonzero(active_used).astype(np.int32)
                n_query_active = int(len(query_active_ids))
                del active_used

                if n_query_active >= 2:
                    svd_k_eff = min(svd_dim, n_win_feeds, v_active)
                    seed_d = 202609 + int(d) * 1009

                    if use_cuda:
                        try:
                            Q_basis, proj, s_vals = _randomized_svd_basis_gpu(
                                csc_indptr,
                                csc_row_idx,
                                csc_data,
                                n_win_feeds,
                                v_active,
                                svd_k_eff,
                                n_oversamples,
                                n_iter,
                                seed_d,
                                col_block_size,
                            )
                        except RuntimeError as exc:
                            if device == "cuda":
                                raise
                            print(
                                f"  [Block 2] GPU SVD fallback to CPU on day {d}: {exc}",
                                flush=True,
                            )
                            Q_basis, proj, s_vals = _randomized_svd_basis_cpu(
                                csc_indptr,
                                csc_row_idx,
                                csc_data,
                                n_win_feeds,
                                v_active,
                                svd_k_eff,
                                n_oversamples,
                                n_iter,
                                seed_d,
                                col_block_size,
                            )
                    else:
                        Q_basis, proj, s_vals = _randomized_svd_basis_cpu(
                            csc_indptr,
                            csc_row_idx,
                            csc_data,
                            n_win_feeds,
                            v_active,
                            svd_k_eff,
                            n_oversamples,
                            n_iter,
                            seed_d,
                            col_block_size,
                        )

                    s_top = float(s_vals[0]) if len(s_vals) > 0 else 0.0

                    # Материализуем E_dot и V_cos ТОЛЬКО для товаров query_active_ids дня d!
                    E_dot = np.empty((n_query_active, svd_k_eff), dtype=np.float32)
                    V_cos = np.empty((n_query_active, svd_k_eff), dtype=np.float32)
                    has_svd_vec = np.empty(n_query_active, dtype=np.uint8)
                    _project_query_items_nb(
                        query_active_ids,
                        csc_indptr,
                        csc_row_idx,
                        csc_data,
                        Q_basis,
                        proj,
                        E_dot,
                        V_cos,
                        has_svd_vec,
                    )
                    del Q_basis, proj, s_vals

                    active_to_q = np.full(v_active, -1, dtype=np.int32)
                    active_to_q[query_active_ids] = np.arange(n_query_active, dtype=np.int32)

                    _score_day_feeds_nb(
                        day_split,
                        day_lf,
                        np.int64(p0),
                        np.int64(p1),
                        np.int64(max_hist_items),
                        uniq_items,
                        cid_to_active,
                        active_to_q,
                        csc_indptr,
                        csc_row_idx,
                        csc_data,
                        col_norm,
                        E_dot,
                        V_cos,
                        has_svd_vec,
                        tr_c_ptr,
                        tr_c_item,
                        tr_h_ptr,
                        tr_h_item,
                        out_tr_raw,
                        val_c_ptr,
                        val_c_item,
                        val_h_ptr,
                        val_h_item,
                        out_val_raw,
                        te_c_ptr,
                        te_c_item,
                        te_h_ptr,
                        te_h_item,
                        out_te_raw,
                        col_start,
                    )
                    del E_dot, V_cos, has_svd_vec, active_to_q

                del csc_row_idx, csc_data, col_norm, query_active_ids
            del csc_indptr
            cid_to_active[active_cids] = np.int32(-1)

        # 3) После завершения оценки дня d добавляем историю дня d в окно для будущих дней > d
        if di + 1 < n_days:
            d_nf, d_indptr, d_cid, d_w = _extract_day_history(
                day_split,
                day_lf,
                p0,
                p1,
                uniq_items,
                tr_h_ptr,
                tr_h_item,
                tr_h_et,
                val_h_ptr,
                val_h_item,
                val_h_et,
                te_h_ptr,
                te_h_item,
                te_h_et,
            )
            if len(d_cid) > 0:
                _update_df_nb(d_cid, win_item_df, np.int32(1))
            window_cache[d] = (d_nf, d_indptr, d_cid, d_w)
            win_day_list.append(d)

        day_sec = round(time.time() - t_day, 2)
        day_summaries.append(
            {
                "msk_day": d,
                "n_feeds": nf_day,
                "win_days_used": n_win_days_used,
                "win_feeds": n_win_feeds,
                "v_active_df_ge2": v_active,
                "nnz_win": nnz_win,
                "n_query_active": n_query_active,
                "svd_k": svd_k_eff,
                "s_max": round(s_top, 4),
                "elapsed_sec": day_sec,
            }
        )
        if verbose:
            print(
                f"  [Block 2] day {di + 1}/{n_days} (msk={d}) | feeds={nf_day:,} "
                f"| win_feeds={n_win_feeds:,} | V_act={v_active:,} | nnz={nnz_win:,} "
                f"| Q_act={n_query_active:,} | k={svd_k_eff} | {day_sec:.1f}s",
                flush=True,
            )

    window_cache.clear()
    win_day_list.clear()
    del win_item_df, cid_to_active
    gc.collect()

    elapsed = round(time.time() - t0, 2)
    if verbose:
        print(f"[Block 2] Fresh Graph + SVD-{svd_dim} complete in {elapsed}s", flush=True)

    return {
        "backend": "cuda" if use_cuda else "cpu",
        "svd_dim": int(svd_dim),
        "window_days": int(window_days),
        "n_oversamples": int(n_oversamples),
        "n_iter": int(n_iter),
        "max_hist_items": int(max_hist_items),
        "n_days": n_days,
        "days": day_summaries,
        "elapsed_sec": elapsed,
    }
