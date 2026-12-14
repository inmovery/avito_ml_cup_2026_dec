# Пересборка `prandom` и `a3` старого проекта (avito_cup_new) на свежих данных

Дата: 2026-12-08. Машина: Runcrate `avito-old` (A10, 30 CPU, 200 ГБ RAM), раскладка в кэш стенда на A100.
Старые скрипты не правились: каталог `avito_cup_new/code` скопирован на машину как есть (`/root/old/code`),
пути `/workspace/...` выполнены каталогами на той же машине.

## Что запускалось

| Шаг | Команда (на `avito-old`, `PREP_DIR=/root/prep`, `DATA_DIR=/workspace/data/competition`) | Время |
|---|---|---|
| Данные | `tar` с A100 (`nice/ionice`): `raw/competition/{train,val,test}` + v2-memmap `feed_id/feed_indptr/cand_item_id/feed_ts/user_id`, `sample.npz`, `old_idx_train.npy` | ≈ 1 мин |
| prep | `prep.py --split {val,test,train} --data /workspace/data/competition --out /root/prep --workers 28` | 25 с |
| Порядок | `check_order.py`: `feed_id`, `n_cand` и `c_item_id` prep == v2-memmap во всех сплитах → `ORDER_OK` | — |
| Узлы f4 | `post_time.py fit --prep /root/prep --out /workspace/feat9/f4_age_knots.npy` | 18 с |
| prandom | `random_order.py build --threads 30 --prep /root/prep` | 1271 с |
| Диагностика | `random_order.py diagnose --threads 30 --prep /root/prep` | 295 с |
| A3 | `pop_causal.py build --views a3,a3_w2 --knots /workspace/feat9/f4_age_knots.npy --prep /root/prep --out /workspace/feat9/full --raw-dir /root/pop_raw9/full --canonical /root/no_canonical --audit` (как задача `s9_a3_full` в `stage9_flow.py`) | 797 с (вместе с аудитом) |
| Экспорт | `export_a3.py`: преобразование `to_block_a3` (log1p, кроме `A3_NO_LOG`) в float32, train обрезан до строк `old_idx_train.npy` | 12 с |
| Раскладка | на A100: `nice -n 19 python3 /data/old/stage_old_groups.py` (семантика `put`) | ≈ 1 мин |

prandom и A3 шли параллельно. Окружение: Python 3.10, numpy 1.26.4, scipy 1.14.1, numba 0.68.1,
lightgbm 4.7.0, polars 2.0.0.

## Результаты

### prandom
- `/data/old/feat/train_prandom.npy` (float32, 3 151 208 лент, порядок v2-train),
  `train_prandom.json` (`feed_id_sha256 = a11426d8…` — совпадает с RowMap avito_v2 из `w0_forensics_log`),
  `train_prandom_diag.json` (полный `b1_report`).
- Сверка с эталоном B1 из шапки `random_order.py` — `check_b2` пуст (все статистики в пределах 10 %):

| Статистика | Сейчас | Эталон B1 |
|---|---|---|
| p > 0,5 | 188 721 | 187 951 (+0,4 %) |
| p > 0,9 | 109 677 | 102 834 (+6,7 %) |
| n_P (p < 0,05) | 1 170 316 | 1 156 230 (+1,2 %) |
| mean_rho | 0,2075 | 0,195 (+6,4 %) |
| rank0_R / rank0_P | 0,0236 / 0,0913 | 0,02512 / 0,09149 |
| pi по бинам | .1195 .1253 .1306 .1338 .1220 .1852 | .1191 .1261 .1319 .1351 .1226 .1856 |
| gap_rand | .0148 .0188 .0209 .0228 .0242 .0244 | .0142 .0185 .0206 .0228 .0241 .0243 |
| gap_prod | .0863 .0818 .0788 .0761 .0795 .0560 | .0870 .0824 .0794 .0767 .0799 .0562 |

  Фолды согласованы (`fold_ok = True`, разброс pi 0,0023). Расхождение (≈ +6 % в rho и p > 0,9) — вероятно,
  от других версий LightGBM/polars: детерминизм LightGBM гарантирован только при той же версии.

### Группа `old_prandom` (в `/data/sig_old_stage/`, не в `/data/sig/`)
- `{train,hold,val,test}__old_prandom.npy` (float32 [N,1]), `names__old_prandom.json = ["dom:p_random"]`.
- train/hold: prandom ленты строки (ленты < 50 кандидатов = 0, как пишет `trainer_p`); val/test = 1,0. NaN нет.
- **Часть hold:** из 25 000 лент `sample.npz['hold']` prandom ≥ 0,9 у **867**, ≥ 0,5 у **1 480** (среднее 0,123,
  как у части rank: 5 150 / 9 034 из 150 000). Текущий hold — это по сути случайные ленты, а не «случайно
  упорядоченные» (видимо, `prepare` шёл без файла PRANDOM).

### Группа `old_a3` (в `/data/sig_old_stage/`)
- `{train,hold,val,test,val_stale}__old_a3.npy` (float32 [N,22]), `names__old_a3.json`:
  `a3:a3d_luo_{all,et1,et2,et3,et4}`, `a3:a3d_cv_invd20`, `a3:a3d_cv_pop`, `a3:a3d_cv_norm`, `a3:a3d_cvclk_invd20`,
  `a3:a3d_xp_c50`, `a3:a3f_luo_{all,et1,et2,et3,et4}`, `a3:a3f_cv_invd20`, `a3:a3f_cv_pop`, `a3:a3f_cv_norm`,
  `a3:a3_age_d`, `a3:a3_depth_d`, `a3:a3_has_src`, `a3:a3_expo` (те же имена, что в старом x9).
- `val_stale` = вид `a3_w2` (val со срезом 15.09, slot 9) — тот, которым `w2_x9` отличался от `val_x9`.
- Каузальность — как в старом проекте (`pop_causal.py`, вид full): плотный слой — снимки train до полуночного
  среза, у train-лент половине лент лаг из закона лагов теста, свой пользователь исключён; свежий слой — пул
  `[c, t)`; val/test срез 20.09. Встроенный аудит (по 2000 строк в 5 группах): **0 расхождений, 0 нарушений**.
- Строк: train 11 649 831, hold 1 945 571, val 1 389 971, test 2 904 806, val_stale 1 389 971; NaN нет.
- Пул свежего слоя k = 83 (история: k 37 → phi 0,0445 при phi* 0,0203 → k 83 → phi 0,0205), пул val/test
  43 052 ленты (= все val+test + 34 ленты train 20.09, как в решении 17).
- **Выравнивание:** на val `a3:a3d_xp_c50` против `log1p(min(показы item в v2-train до 20.09, 50))`,
  посчитанного заново из v2-memmap: corr = 1,0000, точное совпадение у 100 % строк; на val_stale (срез 15.09) так же
  1,0000 / 100 %. На train/hold: `xp` нигде не выше той же величины, посчитанной до дня самой ленты
  (0 строк выше границы; совпадение у 71 % строк — это строки без лага; corr 0,82).

## Отклонения от старого конвейера
1. Старых артефактов нет: узлы f4 (`f4_age_knots.npy`) переобучены той же процедурой `post_time.py fit`; Canonical
   RowMap не нужен — блоки пишутся в порядке prep (он равен порядку v2, проверено), `--canonical` указывает
   на несуществующий каталог.
2. Parity gate A3 не пройден: worst = **0,1464** — ровно то же значение, что в старом Этапе 9
   (`progress.md`, 12:23: «0,1464 (full)»; там это принято как отклонение). Это сильный признак
   воспроизведения бит-в-бит.
3. Значения хранятся в float32 после log1p (в x9 был float16).
4. `inputs_parity` (сверка с пакетом команды 0.395) и сравнение с A1 не выполнялись — их файлов нет (так же
   пропускалось и в старом коде при их отсутствии).
5. LightGBM: параметры рецепта (`num_threads=40`, `deterministic=True`) на 30 ядрах; версии библиотек другие →
   prandom близок к эталону, но не бит-в-бит (см. таблицу).

## Где что лежит
- A100: `/data/old/feat/train_prandom{.npy,.json,_diag.json}`; `/data/sig_old_stage/*__old_{prandom,a3}.npy`,
  `names__old_{prandom,a3}.json`, `old_groups_report.json`; входы раскладки `/data/old/stage/`, метаданные A3
  (`k.json`, `gate.json`, `audit.json`, узлы) — `/data/old/a3_meta/`, логи — `/data/old/logs_avito_old/logs/`,
  скрипт раскладки — `/data/old/stage_old_groups.py`.
- `avito-old`: сырые столбцы A3 `/root/pop_raw9/full/{a3,a3_w2}/{train,val,test}/` (с `_imp`), prep `/root/prep`,
  прокси prandom `/workspace/feat/prandom/`, скрипты `/root/old/{run_old.sh,check_order.py,export_a3.py}`.
