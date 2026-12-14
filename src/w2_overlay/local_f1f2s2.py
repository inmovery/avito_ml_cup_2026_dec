"""Local label-free `F1 + F2 + S2` candidate & history geometry features (18 float32 columns).

Invariants:
- ZERO labels (`cand_target` never opened) and ZERO `cand_pos`.
- NO dead `hist_exact_item_match` inside feed (`0.000%` on val).
- Strict `-1` / invalid embedding masking: rows with `emb_idx < 0`, `emb_idx >= N_emb`, or
  `item_emb_valid[emb_idx] == False` are masked to zero before any dot product or centroid.
- No `history__timestamp` used: raw history `[0..H-1]` is newest-first (`j = 0` is newest,
  corresponding to `age_pos = 0` at `H - 1` when reversed to `old -> new`).
- Strictly permutation-equivariant with respect to candidate ordering inside every feed.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

try:
    from numba import njit, prange
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def _wrap(fn):
            return fn
        return _wrap

    prange = range

from src.tD_gbdt_full.features import _as_ndarray_view, get_fp16_lut

LOCAL_F1F2S2_NAMES: Tuple[str, ...] = (
    # F1: M x M near-duplicate density, category centroid & candidate competition over history (9)
    "slate_sim_max",
    "slate_sim_top3_mean",
    "slate_sim_mean",
    "slate_sim_cnt_gt090",
    "slate_sim_weighted_u",
    "cos_to_cat_centroid",
    "hist_comp_max",
    "hist_comp_sum",
    "slate_sim_max_feed_z",
    # F2 + S2: et>=2 vs et==1 polarity, near-dup et==1 fatigue & session intent shift (9)
    "smax_et2p_minus_et1",
    "smean_et2p_minus_et1",
    "cos95_et1_only",
    "n_cos90_et2p",
    "n_cos90_et1",
    "intent_shift_u_short3_long",
    "cand_cos_short3_minus_long",
    "cand_cos_short8_minus_long",
    "cand_cos_short3_minus_long_feed_z",
)
N_LOCAL_F1F2S2: int = len(LOCAL_F1F2S2_NAMES)  # 18


@njit(cache=True)
def _zscore_1d_inplace_nb(vals: np.ndarray, out: np.ndarray) -> None:
    m = vals.shape[0]
    if m <= 1:
        for i in range(m):
            out[i] = np.float32(0.0)
        return
    s1 = 0.0
    for i in range(m):
        s1 += float(vals[i])
    mu = s1 / float(m)
    s2 = 0.0
    for i in range(m):
        d = float(vals[i]) - mu
        s2 += d * d
    sd = math.sqrt(s2 / float(m))
    if sd > 1e-6:
        inv = 1.0 / sd
        for i in range(m):
            z = (float(vals[i]) - mu) * inv
            if z > 10.0:
                z = 10.0
            elif z < -10.0:
                z = -10.0
            out[i] = np.float32(z)
    else:
        for i in range(m):
            out[i] = np.float32(0.0)


@njit(parallel=True, cache=True)
def compute_local_f1f2s2_chunk_nb(
    f_start: int,
    f_end: int,
    feed_indptr: np.ndarray,
    hist_indptr: np.ndarray,
    cand_cat_id: np.ndarray,
    cand_emb_idx: np.ndarray,
    hist_event_type: np.ndarray,
    hist_emb_idx: np.ndarray,
    item_emb_u16: np.ndarray,
    item_emb_valid: np.ndarray,
    has_item_emb_valid: bool,
    user_emb_u16: np.ndarray,
    fp16_lut: np.ndarray,
    max_hist_len: int,
    out_chunk: np.ndarray,
) -> None:
    """Computes all 18 F1+F2+S2 features for feeds `[f_start, f_end)` in parallel."""
    r0 = int(feed_indptr[f_start])
    n_feeds_chunk = f_end - f_start
    n_item_emb = item_emb_u16.shape[0]
    dim = item_emb_u16.shape[1]

    for fi in prange(n_feeds_chunk):
        f = f_start + fi
        c_start = int(feed_indptr[f])
        c_end = int(feed_indptr[f + 1])
        m = c_end - c_start
        if m <= 0:
            continue
        loc0 = c_start - r0
        for i in range(m):
            for c in range(18):
                out_chunk[loc0 + i, c] = np.float32(0.0)

        h_start = int(hist_indptr[f])
        h_end = int(hist_indptr[f + 1])
        h_raw = h_end - h_start
        h = h_raw if h_raw < max_hist_len else max_hist_len

        # 1. Decode user unit vector (for slate_sim_weighted_u)
        u_vec = np.zeros(dim, dtype=np.float32)
        u_nsq = 0.0
        for d in range(dim):
            uv = fp16_lut[int(user_emb_u16[f, d])]
            u_vec[d] = uv
            u_nsq += float(uv) * float(uv)
        u_valid = u_nsq > 1e-6
        if u_valid:
            inv_u = np.float32(1.0 / math.sqrt(u_nsq))
            for d in range(dim):
                u_vec[d] *= inv_u

        # 2. Decode & L2-normalize valid candidate embeddings (strict -1 masking!)
        cand_map = np.empty(m, dtype=np.int32)
        m_valid = 0
        for i in range(m):
            eidx = int(cand_emb_idx[c_start + i])
            ok = (eidx >= 0) and (eidx < n_item_emb)
            if ok and has_item_emb_valid:
                ok = bool(item_emb_valid[eidx])
            if ok:
                cand_map[i] = m_valid
                m_valid += 1
            else:
                cand_map[i] = -1

        c_unit = np.zeros((m_valid, dim), dtype=np.float32)
        c_ok = np.zeros(m, dtype=np.int8)
        u_aff_pos = np.zeros(m_valid, dtype=np.float32)

        for i in range(m):
            cm = cand_map[i]
            if cm < 0:
                continue
            eidx = int(cand_emb_idx[c_start + i])
            nsq = 0.0
            for d in range(dim):
                ev = fp16_lut[int(item_emb_u16[eidx, d])]
                c_unit[cm, d] = ev
                nsq += float(ev) * float(ev)
            if nsq > 1e-6:
                inv_n = np.float32(1.0 / math.sqrt(nsq))
                dot_u = 0.0
                for d in range(dim):
                    nv = c_unit[cm, d] * inv_n
                    c_unit[cm, d] = nv
                    if u_valid:
                        dot_u += float(nv) * float(u_vec[d])
                c_ok[i] = 1
                if dot_u > 0.0:
                    u_aff_pos[cm] = np.float32(dot_u if dot_u <= 1.0 else 1.0)
            else:
                for d in range(dim):
                    c_unit[cm, d] = np.float32(0.0)

        # 3. M x M candidate pairwise cosine matrix & category leave-one-out centroid
        slate_max_arr = np.zeros(m, dtype=np.float32)
        if m_valid >= 2:
            cc_mat = np.dot(c_unit, c_unit.T)  # [m_valid, m_valid]
            for i in range(m):
                if c_ok[i] == 0:
                    continue
                ci = cand_map[i]
                top1 = -2.0
                top2 = -2.0
                top3 = -2.0
                s_sum = 0.0
                n_other = 0
                cnt_90 = 0
                w_u_sum = 0.0
                for j in range(m):
                    if j == i or c_ok[j] == 0:
                        continue
                    cj = cand_map[j]
                    s = float(cc_mat[ci, cj])
                    if s > 1.0:
                        s = 1.0
                    elif s < -1.0:
                        s = -1.0
                    n_other += 1
                    s_sum += s
                    if s > top1:
                        top3 = top2
                        top2 = top1
                        top1 = s
                    elif s > top2:
                        top3 = top2
                        top2 = s
                    elif s > top3:
                        top3 = s
                    if s > 0.90:
                        cnt_90 += 1
                    if s > 0.80:
                        w_u_sum += s * float(u_aff_pos[cj])

                if n_other > 0:
                    slate_max_arr[i] = np.float32(top1)
                    out_chunk[loc0 + i, 0] = np.float32(top1)
                    if n_other == 1:
                        t3m = top1
                    elif n_other == 2:
                        t3m = 0.5 * (top1 + top2)
                    else:
                        t3m = (top1 + top2 + top3) / 3.0
                    out_chunk[loc0 + i, 1] = np.float32(t3m)
                    out_chunk[loc0 + i, 2] = np.float32(s_sum / float(n_other))
                    out_chunk[loc0 + i, 3] = np.float32(math.log1p(float(cnt_90)))
                    out_chunk[loc0 + i, 4] = np.float32(w_u_sum)

            # Category leave-one-out centroid cosine
            cats = np.empty(m, dtype=np.int32)
            for i in range(m):
                cats[i] = int(cand_cat_id[c_start + i])
            cat_order = np.argsort(cats)
            p = 0
            cat_sum = np.empty(dim, dtype=np.float64)
            while p < m:
                q = p + 1
                cur_cat = cats[cat_order[p]]
                while q < m and cats[cat_order[q]] == cur_cat:
                    q += 1
                n_valid_cat = 0
                for d in range(dim):
                    cat_sum[d] = 0.0
                for t in range(p, q):
                    idx_t = cat_order[t]
                    if c_ok[idx_t] == 1:
                        cm = cand_map[idx_t]
                        n_valid_cat += 1
                        for d in range(dim):
                            cat_sum[d] += float(c_unit[cm, d])
                if n_valid_cat >= 2:
                    for t in range(p, q):
                        idx_t = cat_order[t]
                        if c_ok[idx_t] == 1:
                            cm = cand_map[idx_t]
                            rem_nsq = 0.0
                            dot_rem = 0.0
                            for d in range(dim):
                                rv = cat_sum[d] - float(c_unit[cm, d])
                                rem_nsq += rv * rv
                                dot_rem += float(c_unit[cm, d]) * rv
                            if rem_nsq > 1e-10:
                                cos_c = dot_rem / math.sqrt(rem_nsq)
                                if cos_c > 1.0:
                                    cos_c = 1.0
                                elif cos_c < -1.0:
                                    cos_c = -1.0
                                out_chunk[loc0 + idx_t, 5] = np.float32(cos_c)
                p = q

        z_tmp = np.empty(m, dtype=np.float32)
        _zscore_1d_inplace_nb(slate_max_arr, z_tmp)
        for i in range(m):
            out_chunk[loc0 + i, 8] = z_tmp[i]

        # 4. History competition + F2/S2 event polarity & session intent shift
        if h > 0 and m_valid > 0:
            # Raw history [0..h-1] has j=0 as newest (age_pos = 0 at H-1 in chronological order)
            h_rhs = np.empty((dim, h), dtype=np.float32)
            h_et = np.empty(h, dtype=np.int8)
            h_age = np.empty(h, dtype=np.int32)
            h_act = 0

            cent_all = np.zeros(dim, dtype=np.float64)
            cent_s3 = np.zeros(dim, dtype=np.float64)
            cent_s8 = np.zeros(dim, dtype=np.float64)
            n_s3 = 0
            n_s8 = 0
            v_tmp = np.empty(dim, dtype=np.float32)

            for j in range(h):
                eidx = int(hist_emb_idx[h_start + j])
                ok = (eidx >= 0) and (eidx < n_item_emb)
                if ok and has_item_emb_valid:
                    ok = bool(item_emb_valid[eidx])
                if not ok:
                    continue
                nsq = 0.0
                for d in range(dim):
                    ev = fp16_lut[int(item_emb_u16[eidx, d])]
                    v_tmp[d] = ev
                    nsq += float(ev) * float(ev)
                if nsq <= 1e-6:
                    continue
                inv_n = np.float32(1.0 / math.sqrt(nsq))
                for d in range(dim):
                    nv = v_tmp[d] * inv_n
                    h_rhs[d, h_act] = nv
                    cent_all[d] += float(nv)
                    if j < 3:
                        cent_s3[d] += float(nv)
                    if j < 8:
                        cent_s8[d] += float(nv)
                if j < 3:
                    n_s3 += 1
                if j < 8:
                    n_s8 += 1
                h_et[h_act] = hist_event_type[h_start + j]
                h_age[h_act] = j
                h_act += 1

            if h_act > 0:
                if h_act == h:
                    h_mat = h_rhs
                else:
                    h_mat = np.empty((dim, h_act), dtype=np.float32)
                    for d in range(dim):
                        for hj in range(h_act):
                            h_mat[d, hj] = h_rhs[d, hj]

                sim_ch = np.dot(c_unit, h_mat)  # [m_valid, h_act]

                # Candidate competition over each history event (softmax over valid candidates, tau=0.10)
                comp_max = np.zeros(m_valid, dtype=np.float32)
                comp_sum = np.zeros(m_valid, dtype=np.float32)
                probs_col = np.empty(m_valid, dtype=np.float64)
                for hj in range(h_act):
                    mx = -1e9
                    for cm in range(m_valid):
                        sc = float(sim_ch[cm, hj]) * 10.0
                        probs_col[cm] = sc
                        if sc > mx:
                            mx = sc
                    z_sum = 0.0
                    for cm in range(m_valid):
                        ep = math.exp(probs_col[cm] - mx)
                        probs_col[cm] = ep
                        z_sum += ep
                    inv_z = 1.0 / max(z_sum, 1e-12)
                    for cm in range(m_valid):
                        p_cm = np.float32(probs_col[cm] * inv_z)
                        comp_sum[cm] += p_cm
                        if p_cm > comp_max[cm]:
                            comp_max[cm] = p_cm

                # Normalize short3, short8, long centroids for Intent Shift
                c_long_f = np.zeros(dim, dtype=np.float32)
                c_s3_f = np.zeros(dim, dtype=np.float32)
                c_s8_f = np.zeros(dim, dtype=np.float32)
                nsq_l = 0.0
                nsq_3 = 0.0
                nsq_8 = 0.0
                for d in range(dim):
                    nsq_l += cent_all[d] * cent_all[d]
                    nsq_3 += cent_s3[d] * cent_s3[d]
                    nsq_8 += cent_s8[d] * cent_s8[d]
                ok_l = nsq_l > 1e-10
                ok_3 = (n_s3 > 0) and (nsq_3 > 1e-10)
                ok_8 = (n_s8 > 0) and (nsq_8 > 1e-10)
                if ok_l:
                    inv_l = 1.0 / math.sqrt(nsq_l)
                    for d in range(dim):
                        c_long_f[d] = np.float32(cent_all[d] * inv_l)
                if ok_3:
                    inv_3 = 1.0 / math.sqrt(nsq_3)
                    for d in range(dim):
                        c_s3_f[d] = np.float32(cent_s3[d] * inv_3)
                if ok_8:
                    inv_8 = 1.0 / math.sqrt(nsq_8)
                    for d in range(dim):
                        c_s8_f[d] = np.float32(cent_s8[d] * inv_8)

                intent_u_drift = np.float32(0.0)
                if h_act >= 4 and ok_l and ok_3:
                    dot_3l = 0.0
                    for d in range(dim):
                        dot_3l += float(c_s3_f[d]) * float(c_long_f[d])
                    if dot_3l > 1.0:
                        dot_3l = 1.0
                    elif dot_3l < -1.0:
                        dot_3l = -1.0
                    intent_u_drift = np.float32(1.0 - dot_3l)

                shift_s3_arr = np.zeros(m, dtype=np.float32)
                for i in range(m):
                    out_chunk[loc0 + i, 14] = intent_u_drift
                    if c_ok[i] == 0:
                        continue
                    cm = cand_map[i]
                    out_chunk[loc0 + i, 6] = comp_max[cm]
                    out_chunk[loc0 + i, 7] = np.float32(math.log1p(float(comp_sum[cm])))

                    max_et1 = 0.0
                    has_et1 = False
                    sum_et1 = 0.0
                    cnt_et1 = 0
                    max_et2 = 0.0
                    has_et2 = False
                    sum_et2 = 0.0
                    cnt_et2 = 0
                    n95_et1 = 0
                    n95_et2 = 0
                    n90_et1 = 0
                    n90_et2 = 0

                    for hj in range(h_act):
                        s = float(sim_ch[cm, hj])
                        if s > 1.0:
                            s = 1.0
                        elif s < -1.0:
                            s = -1.0
                        et = h_et[hj]
                        if et >= 2:
                            if (not has_et2) or (s > max_et2):
                                max_et2 = s
                                has_et2 = True
                            sum_et2 += s
                            cnt_et2 += 1
                            if s > 0.90:
                                n90_et2 += 1
                            if s > 0.95:
                                n95_et2 += 1
                        else:
                            if (not has_et1) or (s > max_et1):
                                max_et1 = s
                                has_et1 = True
                            sum_et1 += s
                            cnt_et1 += 1
                            if s > 0.90:
                                n90_et1 += 1
                            if s > 0.95:
                                n95_et1 += 1

                    m2 = max_et2 if has_et2 else 0.0
                    m1 = max_et1 if has_et1 else 0.0
                    mu2 = (sum_et2 / float(cnt_et2)) if cnt_et2 > 0 else 0.0
                    mu1 = (sum_et1 / float(cnt_et1)) if cnt_et1 > 0 else 0.0
                    out_chunk[loc0 + i, 9] = np.float32(m2 - m1)
                    out_chunk[loc0 + i, 10] = np.float32(mu2 - mu1)
                    if n95_et1 > 0 and n95_et2 == 0:
                        out_chunk[loc0 + i, 11] = np.float32(math.log1p(float(n95_et1)))
                    out_chunk[loc0 + i, 12] = np.float32(math.log1p(float(n90_et2)))
                    out_chunk[loc0 + i, 13] = np.float32(math.log1p(float(n90_et1)))

                    cos_l = 0.0
                    if ok_l:
                        for d in range(dim):
                            cos_l += float(c_unit[cm, d]) * float(c_long_f[d])
                    cos_3 = cos_l
                    if ok_3:
                        cos_3 = 0.0
                        for d in range(dim):
                            cos_3 += float(c_unit[cm, d]) * float(c_s3_f[d])
                    cos_8 = cos_l
                    if ok_8:
                        cos_8 = 0.0
                        for d in range(dim):
                            cos_8 += float(c_unit[cm, d]) * float(c_s8_f[d])

                    diff_3l = np.float32(cos_3 - cos_l)
                    diff_8l = np.float32(cos_8 - cos_l)
                    shift_s3_arr[i] = diff_3l
                    out_chunk[loc0 + i, 15] = diff_3l
                    out_chunk[loc0 + i, 16] = diff_8l

                _zscore_1d_inplace_nb(shift_s3_arr, z_tmp)
                for i in range(m):
                    out_chunk[loc0 + i, 17] = z_tmp[i]


def compute_local_f1f2s2_arrays(
    feed_indptr: np.ndarray,
    hist_indptr: np.ndarray,
    cand_cat_id: np.ndarray,
    cand_emb_idx: np.ndarray,
    hist_event_type: np.ndarray,
    hist_emb_idx: np.ndarray,
    item_emb_fp16: np.ndarray,
    user_emb_fp16: np.ndarray,
    item_emb_valid: Optional[np.ndarray] = None,
    max_hist_len: int = 256,
    out: Optional[np.ndarray] = None,
    chunk_feeds: int = 50_000,
) -> np.ndarray:
    """Computes `(N_rows, 18)` float32 F1+F2+S2 features from in-memory or memmap arrays."""
    f_ind = _as_ndarray_view(np.asarray(feed_indptr, dtype=np.int64))
    h_ind = _as_ndarray_view(np.asarray(hist_indptr, dtype=np.int64))
    n_feeds = int(len(f_ind) - 1)
    n_rows = int(f_ind[-1])

    if out is None:
        out = np.empty((n_rows, N_LOCAL_F1F2S2), dtype=np.float32)

    item_u16 = _as_ndarray_view(item_emb_fp16).view(np.uint16)
    user_u16 = _as_ndarray_view(user_emb_fp16).view(np.uint16)
    has_iev = item_emb_valid is not None
    iev = (
        _as_ndarray_view(np.asarray(item_emb_valid, dtype=np.bool_))
        if has_iev
        else np.ones(1, dtype=np.bool_)
    )
    lut = get_fp16_lut()

    c_cat = _as_ndarray_view(cand_cat_id)
    c_eidx = _as_ndarray_view(cand_emb_idx)
    h_et = _as_ndarray_view(hist_event_type)
    h_eidx = _as_ndarray_view(hist_emb_idx)

    for f0 in range(0, n_feeds, chunk_feeds):
        f1 = min(n_feeds, f0 + chunk_feeds)
        r0 = int(f_ind[f0])
        r1 = int(f_ind[f1])
        buf = np.empty((r1 - r0, N_LOCAL_F1F2S2), dtype=np.float32)
        compute_local_f1f2s2_chunk_nb(
            f0,
            f1,
            f_ind,
            h_ind,
            c_cat,
            c_eidx,
            h_et,
            h_eidx,
            item_u16,
            iev,
            has_iev,
            user_u16,
            lut,
            int(max_hist_len),
            buf,
        )
        out[r0:r1] = buf
    return out


def compute_local_f1f2s2_split(
    memmap_dir: str | Path,
    split: str,
    out: Optional[np.ndarray] = None,
    max_feeds: int = 0,
    chunk_feeds: int = 50_000,
) -> np.ndarray:
    """Computes `(N_rows, 18)` float32 F1+F2+S2 features for `train`, `val`, or `test` split."""
    d = Path(memmap_dir) / split
    f_ind = np.load(d / "feed_indptr.npy", mmap_mode="r")
    h_ind = np.load(d / "hist_indptr.npy", mmap_mode="r")
    if max_feeds > 0:
        nf = min(int(len(f_ind) - 1), int(max_feeds))
        f_ind = np.asarray(f_ind[: nf + 1], dtype=np.int64)
        h_ind = np.asarray(h_ind[: nf + 1], dtype=np.int64)

    iev_path = d / "item_emb_valid.npy"
    iev = np.load(iev_path, mmap_mode="r") if iev_path.exists() else None
    return compute_local_f1f2s2_arrays(
        feed_indptr=f_ind,
        hist_indptr=h_ind,
        cand_cat_id=np.load(d / "cand_cat_id.npy", mmap_mode="r"),
        cand_emb_idx=np.load(d / "cand_emb_idx.npy", mmap_mode="r"),
        hist_event_type=np.load(d / "hist_event_type.npy", mmap_mode="r"),
        hist_emb_idx=np.load(d / "hist_emb_idx.npy", mmap_mode="r"),
        item_emb_fp16=np.load(d / "item_emb_fp16.npy", mmap_mode="r"),
        user_emb_fp16=np.load(d / "user_emb_fp16.npy", mmap_mode="r"),
        item_emb_valid=iev,
        out=out,
        chunk_feeds=chunk_feeds,
    )
