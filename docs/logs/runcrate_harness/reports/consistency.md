| Группа | Колонок | Покрытие train / val / test | AUC val↔test | AUC train↔val | KS max (колонка) | Лучшая одиночная колонка (NDCG) | Меняется при устаревании |
|---|---:|---|---:|---:|---|---|---:|
| v2_A | 45 | 1.00 / 1.00 / 1.00 | 0.521 | 0.817 | 0.031 (log1p_M) | f1_mul_f4 desc (0.3285) | 0.00 |
| v2_B | 29 | 1.00 / 1.00 / 1.00 | 0.514 | 0.819 | 0.016 (hist_valid_share) | sim_L10_max desc (0.3501) | 0.00 |
| v2_fresh | 45 | 1.00 / 1.00 / 1.00 | 0.958 | 1.000 | 0.407 (fresh_first_seen_age_h) | fresh_svd128_cos_max desc (0.3120) | 0.00 |
| new_local18 | 18 | 1.00 / 1.00 / 1.00 | 0.512 | 0.801 | 0.017 (l18:intent_shift_u_short3_long) | l18:hist_comp_sum desc (0.3341) | 0.00 |
| new_userprev | 5 | 0.28 / 0.31 / 0.30 | 0.604 | 0.627 | 0.342 (up:log_gap_h) | up:cos_prev desc (0.2369) | 0.00 |
| re_srctype | 12 | 0.88 / 0.88 / 0.88 | 0.500 | 0.617 | 0.010 (src:max_s3) | src:max_s1 desc (0.3398) | 0.00 |
| re_comp | 6 | 0.99 / 0.99 / 0.99 | 0.506 | 0.583 | 0.012 (comp:mass128) | comp:mass32 desc (0.3446) | 0.00 |
| new_itemlag | 11 | 0.77 / 0.79 / 0.73 | 0.639 | 0.938 | 0.117 (il:log_imp) | il:log_hist desc (0.3009) | 0.60 |
| new_cluster | 13 | 1.00 / 1.00 / 1.00 | 0.501 | 0.988 | 0.006 (cl1024:log_imp) | cl16384:coec desc (0.2881) | 1.00 |
| new_freshpool | 5 | 1.00 / 1.00 / 1.00 | 0.864 | 0.692 | 0.280 (fp:hist_z) | fp:cand desc (0.2395) | 0.00 |
| new_domain | 1 | 0.00 / 0.90 / 0.91 | 0.498 | 0.950 | 0.000 (dom:p_random) | dom:p_random desc (0.1986) | 0.00 |
| rec_pos | 2 | 1.00 / 1.00 / 1.00 | 0.495 | 1.000 | 0.000 (rec:pos) | rec:pos desc (0.1986) | 0.00 |
| placebo_noise | 8 | 1.00 / 1.00 / 1.00 | 0.497 | 0.499 | 0.004 (noise:2) | noise:7 asc (0.2911) | 0.00 |
| re_posclone | 2 | 1.00 / 1.00 / 1.00 | 0.512 | 0.614 | 0.029 (pc:raw) | pc:raw desc (0.3229) | 0.00 |
| re_covis | 4 | 1.00 / 1.00 / 1.00 | 0.529 | 0.755 | 0.083 (cv:wsum_z) | cv:norm desc (0.2290) | 0.00 |
| re_encoder | 5 | 0.99 / 0.99 / 0.99 | 0.503 | 0.715 | 0.003 (enc:cos_last) | enc:cos_last desc (0.3517) | 0.00 |
| re_luo | 6 | 1.00 / 1.00 / 1.00 | 0.632 | 0.845 | 0.068 (luo:all) | luo:all desc (0.3030) | 0.00 |
| v2_C | 15 | 1.00 / 1.00 / 1.00 | 0.560 | 1.000 | 0.115 (item_imp_prev) | item_eff_imp_prev desc (0.2995) | 0.00 |