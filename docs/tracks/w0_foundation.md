> Техническое задание трека, написанное до запуска. Фактические результаты — [`docs/experiments.md`](../experiments.md).

# Волна 0 — Фундамент (`w0_foundation`)

**Цель:** подготовить чистые, быстрые `memmap`-данные соревнования на сетевом диске и зафиксировать эталонный оценщик `src/eval_ndcg.py` для честной максимизации NDCG без искусственного потолка.

**Стратегия точности (Вариант А):**
- Тяжёлые эмбеддинги и массивы хранятся в `float16` / `int32` (без `u8`-квантования и без потери точности в скорах).
- Нейросети обучаются в `bfloat16`.
- Табличные признаки (`cand_f1_f5` и производные), логиты, TTA, мета-стекинг и метрики ведутся и сохраняются в `float32` (при необходимости с промежуточными расчётами в `float64`).

## 1. Выходные артефакты (`data/memmap/`)

Для каждого сплита (`train`, `val`, `test`) формируются выровненные массивы с единым `RowMap` (итоговый размер `data/memmap/` — **40 ГБ**):
- `feed_indptr.npy` (`int64`, длина `N_feeds + 1`) — границы лент.
- `feed_id.npy` (`int64`), `user_id.npy` (`int64`; внимание: `0` — анонимный пользователь, `3.93%–4.56%` лент), `feed_ts.npy` (`int64`, Unix timestamp, квантован по `128` сек).
- `user_emb_fp16.npy` (`float16`, shape `[N_feeds, 128]`) — L2-нормированный эмбеддинг пользователя.
- `cand_item_id.npy` (`int64`), `cand_cat_id.npy` (`int16`), `cand_f1_f5.npy` (`float32`, shape `[N_rows, 5]`), `cand_emb_idx.npy` (`int32`, индекс строки в `item_emb_fp16.npy` этого сплита; `-1` = нет вектора).
- `cand_pos.npy` (`int16`, только `train` — позиция показа для Dual-Tower Position Debiasing).
- `cand_target.npy` (`int8`, `train` и открытый `val_early`). **Внимание:** для поздних `6 880` лент `val` (`val_late_mask == True`) в открытом файле `val/cand_target_early_only.npy` метки **строго обнулены**. Оригинальные метки `val/cand_target_locked_full.npy` хранятся отдельно и не читаются до Волны 3.
- `hist_indptr.npy` (`int64`), `hist_item_id.npy` (`int64`), `hist_event_type.npy` (`int8`), `hist_source.npy` (`int8`), `hist_cat_id.npy` (`int16`), `hist_emb_idx.npy` (`int32`, `-1` = нет вектора). *(Колонки `history__timestamp` в сырых данных нет; события истории упорядочены от новых к старым `0..H-1`.)*
- `item_emb_fp16.npy` (`float16`, shape `[V_split_emb, 128]`) — по-сплитовые L2-нормированные контентные векторы (индексировать **строго** через `cand_emb_idx` / `hist_emb_idx`, не по `item_id`!) + `item_emb_valid.npy` (`bool`).
- `val_meta.npz` — предвычисленные маски для `eval_ndcg.py`:
  - `early_mask` (`bool`, ровно `7 543` лент, 22–23.09 МСК, `ts <= 1790110848`);
  - `late_mask` (`bool`, ровно `6 880` лент, 24–25.09 МСК, `ts >= 1790197248`);
  - `is_w4` (`bool`, `cold_share >= 0.50` по `train`, `527` ранних лент), `is_w4_clean` (`bool`, `is_w4 & user_cold`, `416` ранних лент), `feed_len` (`int32`), `hist_len` (`int32`), `cold_share` / `cold_share_all` (`float32`), `user_cold` (`bool`, включая `user_id == 0`), `d36_fold` (`int8`, `0..4` по `user_id`, для `user_id == 0` — по `feed_id`).
- `rowmap_sha256.json` — контрольные суммы `feed_id`, `cand_item_id` и `feed_indptr` для всех сплитов + проверка 1-в-1 ключей `test` с `sample_submission.parquet` (`exact_order_match = false` → сабмит всегда выравнивать `join` по `(feed_id, item_id)`).

## 2. Критерии готовности Волны 0 (`PASS W0`)

- [x] `python3 -m unittest src/test_eval_ndcg.py -v` $\to$ `OK`.
- [x] Юнит-тест каузальности: $\max(t_{\text{train}}) < \min(t_{\text{val\_early}}) < \min(t_{\text{val\_late}}) < \min(t_{\text{test}})$.
- [x] Юнит-тест замка: `val/cand_target_early_only.npy[late_rows].sum() == 0`.
- [x] 0 `NaN/Inf` в `cand_f1_f5.npy` (`float32`), `user_emb_fp16.npy` и `item_emb_fp16.npy` (`float16`).
- [x] `data/memmap/` (`40 ГБ`) готов к read-only монтированию параллельными треками Волны 1.