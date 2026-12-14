> **Архив.** Рабочий план из хода проекта, оставлен как был: часть утверждений и сроков устарела, не всё запланированное выполнено. Что получилось на самом деле — [`docs/experiments.md`](../experiments.md) и [`docs/results.md`](../results.md).

# Волна 2 и Волна 3 `avito_v2` — Сводная спецификация, гейты и регламент RunPod (`EU-RO-1`)

- **Проект:** `avito_v2` (Avito ML Cup 2026)
- **Инфраструктура:** RunPod Secure Cloud (`EU-RO-1`), постоянный Network Volume `avito-cup` (`id: <volume-id>`, `1 500 ГБ`, точка монтирования `/workspace`, рабочая директория `/workspace/avito_v2/`)
- **Главная цель:** абсолютная максимизация NDCG без искусственного потолка
- **Базовый фундамент (Волна 1 завершена):**
  - `T-A`: `fresh_lf` (`45` признаков `float32`, Ridge OOF `ΔW1 = +0.01889`, `5/5` D36)
  - `T-B`: `E2E-Trans` (`97.86M`, `W1 = 0.357703`)
  - `T-C`: `HSTU + DCNv2 + ApproxNDCG` (`59.94M`, `last W1 = 0.371240`, `soup_tail2 = 0.371552`, `ties = 0`)
  - `T-D`: Full-Train GBDT (`XGBoost W1 = 0.372819`, `W4 = 0.499204`; `LightGBM W1 = 0.372391`; `CatBoost W1 = 0.371116`)
  - `T-E`: Pretrained History Encoders (`HSTU Val R@10 = 0.84228`, `Transformer Val R@10 = 0.83896`)
  - Линейный `per_feed_zscore` бленд Волны 1: **`W1 = 0.376024`** (`+0.003205` к лучшему solo, `5/5` D36, `W4_clean = 0.497490`)

---

## 1. Волна 2: Сборка усиленных семейств, реранкера и контекстного стекинга

Волна 2 объединяет предобученные энкодеры `T-E`, свежие каузальные признаки `T-A`, предсказания Волны 1 (`Super-Teacher R1`), индуктивную графовую модель и второй уровень ранжирования. На протяжении всей Волны 2 **открыты только ранние `7 543` лент `val`** (`val/cand_target_early_only.npy`, `late_labels_used = false`).

### 1.1. Фаза 2.0 — Пре-флайт каузальный и инвариантный гейт (`src/test_wave2_preflight.py`)

Запускается на дешёвом 1-GPU/CPU поде в `EU-RO-1` до старта тяжёлых многокарточных подов. **Запуск Очередей 1–2 разрешён строго после `10/10 PASS`:**

1. **`test_late_val_lock_and_zero_leak`:** отсутствие обращений к `cand_target_locked_full.npy`; `assert_early_only(val_meta)`; нулевая чувствительность к мутации меток поздних `6 880` лент `val`.
2. **`test_pos_clone_strict_train_oof_and_anon_isolation`:** побитовая OOF-изоляция фолдов `cand_pos`; хеширование `user_id == 0` по `feed_id`; запрет чтения `cand_target`, `feed_ts` и сырых ID.
3. **`test_user_zero_cross_feed_and_fold_guard`:** нулевое взаимное влияние разных лент с `user_id == 0` (`max |Δ| == 0`).
4. **`test_split_local_emb_idx_and_minus_one_masking`:** строгая маска `emb_idx == -1` (устойчивость к `NaN`/`1e4` в нулевой строке `item_emb_fp16`, `0 NaN/Inf`) и запрет межсплитового индексирования локальных `emb_idx`.
5. **`test_fresh_gnn_strict_temporal_causality_and_w4_fallback`:** побитовая инвариантность к рёбрам с $t_{\text{source}} \ge t_{\text{feed}}$ (включая $t_{\text{source}} == t_{\text{feed}}$) и гладкий контентный откат при `deg == 0` (`0%` пропусков на `W4`).
6. **`test_setrank_permutation_equivariance_and_ssmax_m_scaling`:** перестановочная эквивариантность `< 1e-5` в `fp32` при $M \in \{7, 180, 300\}$; отключение `g_pos` на `eval()`; отсутствие коллапса `max_p` и `0 NaN` при $M = 1..300$.
7. **`test_tB_v2_no_h1_and_strict_tE_reload`:** `h1_weight == 0.0` по умолчанию в `T-B v2`; загрузка `pretrained_hist_{transformer,hstu}.pt` со `strict=True`; единый порядок `old -> new` (`age_pos = 0` на `H - 1`).
8. **`test_top30_reranker_monotonic_boundary_stitching`:** строгая монотонность на границе `30/31` ($\min(\text{top-30}) > \max(\text{rank } 31..M)$) и корректная обработка $M < 30$.
9. **`test_importance_weights_label_free_and_ess_guard`:** обучение $w(x)$ без меток `cand_target`; клип в `[0.25, 4.0]`; $\mathbb{E}[w] = 1.0$; $\text{ESS} \ge 0.80$.
10. **`test_moe_oof_isolation_no_rank_gauss_and_zero_float32_ties`:** 5-fold `D36` изоляция стекинга; жёсткий запрет `Rank-Gauss`/`rank_pct`; `count_float32_ties == 0`; точный `join` по `(feed_id, item_id)` без изменения порядка строк `sample_submission.parquet`.

---

### 1.2. Фаза 2.1 (Очередь 1) — Общий слой Волны 2 (`W2 Feature Overlay` + `Super-Teacher R1` + `Fresh-GNN`)

- **Рекомендуемый профиль RunPod (`EU-RO-1`, том `<volume-id>`):** `4× NVIDIA RTX PRO 6000 Blackwell Server Edition` (`384 ГБ` VRAM, `112 vCPU`, `754 ГБ` RAM, `$10.76/ч`).
- **Артефакты в `/workspace/avito_v2/data/w2/`:**
  1. **`W2 Feature Overlay` (`w2_overlay_{train,val,test}.npy`, `32` `float32` колонки, `0 NaN/Inf`):**
     - `pos_clone` (`6` фич: `raw`, `feed_z`, `feed_pct`, `cat_gap`, `top1_gap`, `nn_minus_gbdt`): 5-fold user-OOF дуэт (`LightGBM` + `PosCloneSetRankNet`) на `train` `cand_pos` (`-0.7*log(pos+1) - 0.3*(pos/M)`) с OOF-весом надёжности порядка ленты (понижение веса ~13% random-лент `train`) и изоляцией `user_id == 0`. Проверка solo и добавочного вклада на раннем `val` (`D36`, `W4_clean`).
     - Скаляры `T-E` (`8` фич: `cos`, `dot`, `feed_z`, `feed_pct` кандидата к выходным представлениям `pretrained_hist_hstu` и `pretrained_hist_transformer` через компактную проекцию `ReadoutHead(d_model -> 128)`, обученную при замороженных энкодерах на безметочной задаче next-item InfoNCE по дедуплицированным историям `train + test`).
     - Локальная геометрия `F1 + F2 + S2` (`18` фич без меток и без мёртвого внутриленточного `hist_exact_item_match`): `M×M` near-dup (`slate_sim_max`, `top3_mean`, `mean`, `cnt_gt090`, `sim_weighted_u`), `cos_to_cat_centroid`, конкуренция кандидатов за историю (`hist_comp_max`, `hist_comp_sum`), контраст событий (`smax/smean_et2p_minus_et1`, `cos95_et1_only`, `n_cos90_et2p/et1`), сдвиг намерений сессии (`intent_shift_u_short3_long`, `cand_cos_short3/8_minus_long`).
  2. **`Super-Teacher R1` (`teacher_r1_{train,val,test}.npy`, `float32`):**
     - Инференс на всех `246.7M` строках `train`: `T-C` (`soup_tail2 = 0.5*cd_4 + 0.5*last`) + `T-B` (`last`) + 5-fold user-OOF / откалиброванная доля `T-D` (`w_tD ∈ [0.25, 0.35]` со сверкой `SD(top1 - median)` между `train` и ранним `val`) через внутриленточный `per_feed_zscore`.
     - **Гейт приёмки на раннем `val` (`7 543` лент):** `W1 >= 0.374819` (`>= +0.0020` над лучшим solo Волны 1 `0.372819`), победа `5/5` фолдов `D36`, отсутствие просадки на `W4_clean` и `M > 150`.
  3. **Индуктивная `Fresh-GNN` (`src/w2_fresh_gnn/`, `fresh_gnn_{train,val,test}.npy`):**
     - 2–3-слойная `Fresh-GraphSAGE / LightGCN-on-Content` поверх строго каузального графа `t_source < t_feed` (`train ∪ val ∪ test`): вход узла `[unit_item_emb_128, emb_valid, cat_emb, f4, f5]`, обучаемый `zero-degree` гейт (при `deg == 0` гладкий откат к контентному узлу $\to$ `0%` пропусков на `W4`), обучение под `InfoNCE + 0.5*constKD(teacher_r1)`.

---

### 1.3. Фаза 2.2 (Очередь 2) — Усиленные семейства первого уровня (`T-B v2`, `T-C v2` + `abl`, `T-D v2` + `abl`)

Перед запуском полных прогонов выполняется обязательный **1-batch smoke-check** (`0 NaN/Inf`, проверка `strict=True` загрузки `T-E`).

| Модель / ветка | Архитектура, входные признаки и функция потерь | Профиль RunPod (`EU-RO-1`) |
|---|---|---|
| **`T-B v2`** (`Wukong-SetRank-Trans v2`) | `h1_weight = 0.0`; `strict=True` `pretrained_hist_transformer.pt` (`lr_mult = 0.25`); явные 128d косинусы истории + `cosine_bias` в Cross-Attn + `Wukong (FMB/LCB)` + линейный dense-skip в `f_rel` + `fresh_lf` (`45`) + `w2_overlay` (`32`) + `QK-Norm + log(M)` в `SetRank` (6L). Лосс: `0.5*ListSoftmax(ls=0.05) + 0.5*constKD(f_rel, teacher_r1) + 0.15*RankDistil-Top30` (2-й сид: `XE_NDCG + 0.5*constKD`). Узкий `soup_tail2/3` + `EMA 0.9998`, `TTA K=1`. | `4× RTX PRO 6000 Blackwell` (`$10.76/ч`) или `4× B200` |
| **`T-C v2` + `T-C v2 abl`** (`HSTU + DCNv2 + SetRank v2`) | `strict=True` `pretrained_hist_hstu.pt` (`lr_mult = 0.25`); явные 128d косинусы истории + `cosine_bias` в Cross-Attn + линейный dense-skip + `fresh_lf` (`45`) + `w2_overlay` (`32`) + **`QK-Norm + log(M)`** в `SetRankLayer` (лечение просадки `M > 150`). Лосс: длина-адаптивный `tau(M)` в `0.5*(ApproxNDCG + 0.2*ListSoftmax) + 0.5*constKD(f_rel, teacher_r1) + 0.15*RankDistil-Top30`, `3` эпохи + `soup_tail2`, `TTA K=1`. Отдельный прогон **`T-C v2 abl`** — строго без сырых train-счётчиков популярности/объёма для защиты `W4` и `test` (`39.26%` холодных). | `4× RTX PRO 6000 Blackwell` (`$10.76/ч`) |
| **`T-D v2` + `CB abl`** (`Full-Train GBDT v2`) | Единая матрица `246.7M` строк `float32` (`T-D` без мёртвых `hist_exact_item_*` + `fresh_lf` + `w2_overlay` + `Fresh-GNN`), строго с `D-Init` и **без `cswt`**. Состав: `XGBoost CUDA` (`rank:ndcg`), `LightGBM` (`lambdarank` + `rank_xendcg`), `CatBoost GPU` (`YetiRank` полный + **`YetiRank abl`** без `Group C` и сырых `24h/72h` счётчиков). | `1–2× RTX PRO 6000 Blackwell` / high-RAM (`377–754 ГБ` RAM) |

---

### 1.4. Фаза 2.3 (Очередь 3) — Second-Stage Top-30 Reranker ($w(x)$), Контекстный MoE, MMR и прокси-тест Transductive KD

- **Профиль RunPod (`EU-RO-1`):** `1× RTX PRO 6000 Blackwell` (`96 ГБ` VRAM, `180 ГБ` RAM, `28 vCPU`, `$2.69/ч`).
- **Компоненты:**
  1. **Second-Stage Top-30 Reranker:** отбирает `top-30` кандидатов базового ансамбля L1 (`M_rerank = min(M, 30)` — снимает проблему длинных лент `M > 150`), строит точные попарные признаки $30 \times 30$ и обучает `SetRank-30` + `GBDT-30` на богатых лентах `train` (с `D-Init`) в **парной абляции с Importance Weighting $w(x) \in [0.25, 4.0]$** (`ESS >= 80%`, логистический классификатор `train` vs `val ∪ test` на `(log1p_M, log1p_H, is_anon_user, mean/std f1..f5, cold_share)`). Граница `30/31` сшивается строго монотонно ($\min(\text{top-30}) > \max(\text{rank } 31..M)$).
  2. **Контекстный MoE-стекинг + лёгкий `SetRank-Meta` + `MMR` (`--no-rank-gauss`):** строго на `per_feed_zscore` и `per_feed_iqr`, с дедупликацией близнецов (`corr > 0.9995`) и признаками режима (`item_is_cold`, `fresh_has_*`, `f4`, `feed_cold_share`, `log1p_M`, `log1p_H`, `is_anon_user`, межсемейный `std`). Проверка на 5 user-фолдах `D36`: линейный `z/iqr`-пул vs `Regime-Gated MoE` vs `SetRank-Meta (d=64, skip)` + мягкий штраф `MMR` за клоны `cos > 0.96` в `top-10`. **Правило приёмки:** победа **`>= 4/5` фолдов `D36`** и $\Delta \text{W4\_clean} \ge -0.5\,\text{SE}$.
  3. **Безметочный прокси-тест трансдуктивной дистилляции:** Soft Pseudo-Labeling на раннем `val` **без открытия его меток** (`T = 1.0..1.5`, фильтрация по энтропии ансамбля) и оценка через `eval_ndcg.py` для допуска этого шага на `test` в Волне 3.

---

## 2. Волна 3: `LP-FT + L2-SP`, однократное открытие позднего `val` и финальный сабмит

- **Профиль RunPod (`EU-RO-1`):** `1–4× RTX PRO 6000 Blackwell` (`$2.69–$10.76/ч`).
- **Последовательность шагов:**
  1. **Отладка 5-fold `LP-FT + L2-SP` строго на ранних `7 543` лентах `val`:**
     - Лосс `ListSoftmax` (`lr = 3e-5..5e-5`), привязка `L2-SP` ($\beta = 0.05$) к $\theta_{\text{pre}}$, `EMA = 0.99`, парная проверка $w(x)$ под `test`, хеширование `user_id == 0` по `feed_id`.
     - Хранение **чистой ветки `train-only`** и **чистой ветки `LP-FT` ($\gamma = 1.0$)** без двойного смешивания `WiSE-FT`; подбор веса смешивания строго по **`W4_clean`** и `5/5 D36` (защита от межфолдовой утечки товаров внутри `val`).
     - Фиксация SHA-256 хешей кода и полная заморозка гиперпараметров рецепта.
  2. **Однократное разблокирование поздних `6 880` лент `val` (24–25.09 МСК):**
     - Честный out-of-time суд всех замороженных кандидатов Волны 2 и рецепта `LP-FT` на независимых `6 880` лентах (никакой подгонки параметров после открытия!).
  3. **Финальное обучение и сборка сабмита:**
     - Финальный 5-fold `LP-FT + L2-SP` и `MoE` на всех **`14 423`** рандомизированных лентах `val`.
     - При `PASS` прокси-теста Волны 2 — 1 раунд мягкой трансдуктивной дистилляции на `test`.
     - Финальный инференс (`soup_tail2` + `MoE` + `Top-30 Reranker` + `MMR`), проверка `0 NaN/Inf`, разрешение возможных `float32`-коллизий (`count_float32_ties == 0`), строгий `join` по `(feed_id, item_id)` к `sample_submission.parquet` (`2 904 806` строк) и сохранение итогового паркета на том `avito-cup` (`<volume-id>`) и локально.

---

## 3. Сквозные правила, архитектурные акценты и чёрный список (`$0` бюджета)

### 3.1. Архитектурные и схемные инварианты
- **Разделение мишеней в Dual-Tower KD:** жёсткие клики `train` обучают сумму `logits = f_rel + g_pos`, тогда как `Super-Teacher R1` инферится с отключённой позиционной головой (`use_pos_tower = False`) и дистиллируется напрямую в чистую релевантность `f_rel`.
- **Каузальность и данные:** сортировка по `feed_ts` (`t_source < t_feed`), хронология истории `old -> new` (`age_pos = 0` на `H - 1`, без несуществующего `history__timestamp`), запрет на признаки монотонности `item_id`/`user_id`/`feed_id` (возраст объявления — через `f4`, свежесть — через `f5`), строгая изоляция `user_id == 0` (`is_anon_user = 1`), маскирование локального `emb_idx == -1`.

### 3.2. Жёсткий чёрный список закрытых гипотез (не запускать в Волнах 2–3)
- `H1` (`Top-10 Hard-Negative |ΔNDCG@10|` поверх `ListSoftmax` в NN — в `T-B v2` строго `h1_weight = 0.0`).
- `Rank-Gauss` и `rank_pct` при пулинге и блендинге (`--no-rank-gauss`).
- `CatBoost StochasticRank` на CPU.
- Затухающий KD (`decaykd -> 0`) + `ObsDrop` (использовать только постоянный `constkd = 0.5`).
- Строгий `K-fold OOF` учитель нейросетей без KD.
- Прямое перевзвешивание `D-Weight` (`cswt`) на полном Level-1 GBDT и двухуровневый `AutoDebias`.
- `H2` обучаемый MLP-адаптер поверх 128d контентных эмбеддингов.
- `S1` пользовательский коридор истории `f1..f5`, `Block A` (KNN-доноры), `Block B / hist_age`, `S4` KMeans мульти-интереса и мёртвый внутриленточный `hist_exact_item_match`.

### 3.3. Эксплуатационный регламент RunPod (`EU-RO-1`)
- **Прогрев кэша на MooseFS:** перед стартом эпох обучения прогревать горячие `memmap` и фичи в page cache (`cat ... > /dev/null`) или копировать `memmap` на локальный NVMe `/tmp/memmap`, сохраняя все чекпойнты и финальные `.npy`/`.json` строго на Network Volume `/workspace/avito_v2/`.
- **Потоки на многоядерных CPU:** `NUMPY_MADVISE_HUGEPAGE=0`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=64` (критично для ускорения `QuantileDMatrix` в `XGBoost`).
- **Контроль бюджета:** compute-поды удаляются через `delete-pod` сразу после верификации файлов (`0 NaN/Inf`) на томе `<volume-id>`; сам том `<volume-id>` не удаляется.