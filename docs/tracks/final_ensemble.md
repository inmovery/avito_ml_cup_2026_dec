> Техническое задание трека, написанное до запуска. Фактические результаты — [`docs/experiments.md`](../experiments.md).

# Финальный ансамбль (src/final)

Цель — лучший Private: смешать семейства моделей так, чтобы каждое решение было проверено на
отложенных лентах, и записать сабмит без ничьих. Метрика: среднее по лентам NDCG по всему списку,
бинарные клики, пессимистичные ничьи (при равных score отрицательные стоят выше), лента без
положительных = 1.

## Файлы

| Файл | Что делает |
|---|---|
| `src/final/common.py` | раскладка лент, z внутри ленты (float32-кернел numba старого пакета, побитово), официальный NDCG (numba / numpy), парная статистика и z′, фолды по пользователю, признаки режима ленты |
| `src/final/members.py` | загрузка участников, перевод пакет → v2, пулы семейств, отчёт по val |
| `src/final/blend.py` | сетка весов на симплексе + честная валидация (halves, cv5), решение о принятии |
| `src/final/branches.py` | ветки проверки: stacker, gate, mmr, rerank; выбор финального test-скора |
| `src/final/write_submission.py` | разрыв ничьих, join к `sample_submission.parquet`, запись parquet, гейт |
| `src/final/synthetic.py` | синтетический мини-набор в формате v2 (тесты, сухой прогон) |
| `src/final/final_ensemble.example.toml` | пример конфигурации |
| `src/final/tests/test_final.py` | pytest |

## Входы

Все предсказания — float32 `.npy`, по одному числу на строку.

* **Порядок v2** — порядок memmap `data/memmap/{val,test}/` (`feed_indptr.npy`, `feed_id.npy`,
  `cand_item_id.npy`). Val: 1 389 971 строк / 14 423 ленты; test: 2 904 806 / 28 595.
* **Порядок пакета** — плоский порядок старого пакета. Перевод: `pkg2v2_{val,test}.npy` (int64, для
  каждой строки пакета её строка v2): `x_v2 = np.empty_like(x_pkg); x_v2[pkg2v2] = x_pkg`.
  Код проверяет, что это перестановка и что ленты пакета лежат подряд, и выводит из неё раскладку
  лент пакета.
* Метки val: `data/memmap/val/cand_target_locked_full.npy`; половины: `data/memmap/val_meta.npz`
  (`early_mask`); пользователи: `data/memmap/val/user_id.npy`.
* Для mmr/rerank: `cand_emb_idx.npy` + `item_emb_fp16.npy` в каждом сплите (128-d fp16, −1 = нет
  эмбеддинга). Если их нет, эти две ветки пропускаются.
* Для признаков режима: `hist_indptr.npy`, `user_id.npy`, `cand_f1_f5.npy` (если файла нет, признак = 0).

## Семейства (members.py)

1. **`oldrecipe`** — точная копия пула старого пакета (`avito_ranker/ensemble/build.py`, рецепт
   `configs/ensembles/fd16p20_m04_02.toml`):

   ```text
   z(x)      = (x - mean ленты) / (std ленты + 1e-9)          float32, кернел numba пакета
   pool_b(S) = mean_m z(m, ветка b)                            b = fine-tuned, train-only; порядок участников из TOML
   w         = 0.4 на лентах < 50 кандидатов, иначе 0.2        float32 на строку
   B_b       = (1 - w) z(pool_b(full_view)) + w z(pool_b(popularity_light))
   final     = 0.5 z(B_ft) + 0.5 z(B_to)
   ```

   Считается в порядке строк пакета на раскладке лент пакета (поэтому совпадает побитово: проверено
   против функций `avito_ranker.ensemble` на синтетике — ft, to и final идентичны), затем
   переводится в v2. Сверка с сохранёнными пулами: `[oldrecipe.check_pools]`.
   Имена файлов как в пакете: `nn_<m>_<tag>_val_oof.npy`, `nn_<m>_<tag>_test.npy`,
   `nn_<m>_trainonly_{val,test}.npy` (шаблоны меняются в `[oldrecipe.patterns]`).
2. **`old_<группа>`** — группы `[oldrecipe.groups.*]` (v2+ студенты, студенты gen-2): mean z в
   каждой ветке, затем 0.5 z(ft) + 0.5 z(to); у группы может быть свой `dir`, `finetune_tag`,
   `branches = ["train_only"]`. Если группу надо влить в full-view пул базы — внести её имя в
   `fold_into_full_view`.
3. **`[families.<имя>]`** — T-C v2, T-B v2 (по файлу на сид), T-D v2 (xgb, cat, lgb): mean z по файлам;
   `order = "v2"` (по умолчанию) или `"package"`.

Выход: `<out_dir>/pools/<family>_{val,test}.npy` (+ `oldrecipe_ft/_to` для диагностики) и
`reports/pools_val.json` с NDCG каждого пула (все/ранние/поздние, Δ к базе).

## Подбор весов (blend.py)

`score = w_base·z(base) + Σ w_f·z(f)`, `w_f` из сетки `[0, .05, .1, .2, .3, .5]`, `Σ w_f ≤ max_other`
(0.7), `w_base = 1 − Σ w_f`. NDCG каждой ленты для каждой точки считается один раз; протоколы —
это выбор argmax на одних лентах и чтение на других:

* **halves**: выбор на ранних → чтение на поздних и наоборот;
* **cv5 по пользователю**: группы = user_id, user 0 → каждая лента своя группа; группы распределяются
  по фолдам жадно с балансом по числу лент; выбор на 4 фолдах, чтение на 5-м → OOF-вектор;
* **full**: argmax на всём val — веса для test (его in-sample Δ оптимистичен и для решения не используется).

Всё — парный Δ по лентам против базы `oldrecipe`, SE, `z = Δ/SE`, `z′ = Δ/√(SE² + 0.00096²)`
(0.00096 — модельный шум нашего стенда). Печатаются веса, выбранные в каждой половине и каждом
фолде (стабильность весов видна сразу).

**Правило принятия смеси**: held-out Δ > 0 в обоих направлениях halves **и** OOF Δ(cv5) > 0
(и `z′(cv5) ≥ [blend].min_zprime`, по умолчанию 0; строгий вариант — 1.0). Иначе финальный пул =
база. `force_weights` — ручное переопределение после чтения отчёта.

Выход `<out_dir>/blend/`: `blend_{val,test}.npy` (принятый пул), `blend_val_halves.npy` и
`blend_val_cv.npy` (честные val-скоры пула: веса для каждой ленты выбраны без неё — с ними
сравниваются ветки), `folds_val.npy`, `weights.json`, `report.json`.

Число точек: 3 прочих семейства — 154, 4 — 623, 5 — 2 243, 6 — 7 340.

## Ветки проверки (branches.py)

Каждая ветка обучается и читается по тем же протоколам и сравнивается с **тем же честным пулом**:
в halves вход — `blend_val_halves`, модель обучена на одной половине и предсказывает другую; в
cv5 вход — `blend_val_cv`, те же фолды по пользователю; test = среднее моделей пяти фолдов
(среднее z внутри ленты; для rerank — среднее сырых скоров топ-30 и одна сшивка).

* **stacker** — LightGBM lambdarank по строкам; признаки: z каждого семейства, z пула, log M, log H,
  is_anon, средние по ленте f4 и f5. `[branches.stacker]`: `rounds`, `params` (по умолчанию
  lr 0.05, 31 лист, min_data_in_leaf 200, truncation 60).
* **gate** (MoE-lite) — `s = Σ_k g_k(лента)·z_k`, `g = softmax(W·r̂ + b)` по стандартизованным
  признакам режима; L-BFGS на listwise softmax-CE по положительным (лента без положительных не
  участвует), L2 на W; старт — веса принятой смеси. Градиент проверен конечными разностями.
* **mmr** — в топ-10 пула строка получает штраф `λ·maxcos`, где maxcos — максимальный косинус к
  выше стоящим из топ-10, если он > 0.96; λ из `[0, .1, .25, .5, 1, 2]` выбирается на обучающих
  лентах (при равенстве — меньшая).
* **rerank** — LightGBM lambdarank только по топ-30 пула; признаки: z пула, z семейств, ранг, log M,
  max/mean cos к другим из топ-30, max cos к выше стоящим. Сшивка строго монотонна: строки вне
  топа сохраняют скор пула, строки топа получают `max(остальных) + 1 + позиция` по (новый скор,
  скор пула) → `min(топ-30) > max(остальных)`, внутри топа ничьих нет.

**Правило принятия ветки**: Δ > 0 к пулу на **обеих** половинах (halves) **и** OOF Δ(cv5) > 0
(и `z′ ≥ [branches].min_zprime`). Отчёт печатает также cv5 отдельно на ранних/поздних лентах.
Из принятых веток автоматически берётся та, у которой больше OOF Δ(cv5); если не принята ни одна —
пул. Результат: `<out_dir>/selected_test.npy` и `selected.json`. Ветки не комбинируются друг с
другом. Помните: в старом проекте подогнанные комбайнеры проигрывали на лидерборде (stacker
+0.00056 на val → −0.00035 на public), поэтому ветку с z′ < 1 разумно принимать только осознанно —
`min_zprime = 1.0` делает это правилом.

## Сабмит (write_submission.py)

`write`: test-скоры в порядке v2 → разрыв float32-ничьих внутри ленты: сортировка по (score,
фиксированный случайный ключ seed 0), затем каждое следующее значение в ленте поднимается минимум
до `nextafter` предыдущего — порядок различающихся значений не меняется (проверяется), ничьих 0 →
join к `sample_submission.parquet` по (feed_id, item_id) с сохранением порядка строк sample →
проверки (конечность, 2 904 806 строк, нет дублей, ключи совпадают) → parquet
(feed_id int32, item_id int32, score float32, zstd). `--mode rank` пишет ранг внутри ленты
(0 = худший), как старый пакет.

`gate`: число строк, лент, NaN/inf, дубли ключей, ничьи внутри лент, типы колонок; с `--ref` —
Pearson по строкам, средний Spearman внутри ленты и доля лент с тем же топ-1. Код возврата 1 при
любой ошибке.

## NDCG

`common.ndcg_per_feed` реализует официальный расчёт: позиции с 1, `1/log2(i+1)`, при равных score
отрицательные выше положительных, лента без положительных = 1, IDCG по всему списку
(`idcg_cap=30` — если строку «IDCG@30» из task.md понимать буквально; при ≤ 30 положительных в
ленте разницы нет). `src/eval_ndcg.py` разрывает ничьи по item_id, поэтому совпадает с официальным
только при 0 ничьих (это проверяет тест); на скорах с ничьими официальный (пессимистичный) всегда ≤.

## Запуск

Из корня `avito_v2` (Python ≥ 3.11; numpy, numba, lightgbm, scipy, pyarrow):

```bash
cp src/final/final_ensemble.example.toml src/final/final_ensemble.toml   # вписать пути
python -m src.final.members  --config src/final/final_ensemble.toml      # [--allow-missing] [--splits val,test]
python -m src.final.blend    --config src/final/final_ensemble.toml
python -m src.final.branches --config src/final/final_ensemble.toml      # [--only stacker,gate,mmr,rerank]
python -m src.final.write_submission write --scores data/final/selected_test.npy \
    --memmap data/memmap --sample sample_submission.parquet \
    --out submissions/final_selected.parquet --ref submissions/<прежний_лучший>.parquet
python -m src.final.write_submission gate --sub submissions/final_selected.parquet --ref submissions/<прежний>.parquet
```

Пул без веток: `--scores data/final/blend/blend_test.npy`. Конкретная ветка:
`--scores data/final/branches/<имя>_test.npy`.

`--allow-missing` пропускает семейства с недостающими файлами (прогон на частичных данных);
blend берёт только семейства, у которых есть и val, и test пул, либо список `[blend].families`.

Сухой прогон на синтетике и тесты:

```bash
python -m src.final.synthetic --out /tmp/syn && python -m src.final.members --config /tmp/syn/config.toml
python -m src.final.blend --config /tmp/syn/config.toml && python -m src.final.branches --config /tmp/syn/config.toml
python -m pytest src/final/tests -q
```

## Время и память (CPU)

На синтетике полного размера (14 423 / 28 595 лент, ~1.0 M / 2.0 M строк, 4 семейства, 8 ядер):
members 4 с, blend 3 с (154 точки, ~13 мс на точку), branches 91 с (stacker 47 с, gate 24 с,
rerank 17 с, mmr 1 с), write+gate 5 с. На реальных данных (1.39 M / 2.9 M строк, 48 ядер)
ожидается: members 1–3 мин (чтение ~100 файлов), blend 1–3 мин при 5–6 прочих семействах,
branches 3–6 мин, запись 10–20 с; пик памяти < 10 ГБ (самое большое — стек z-оценок участников
одного пула на test: 16 × 2.9 M × 4 Б ≈ 190 МБ, и тензор косинусов топ-30 по чанкам 4096 лент).
