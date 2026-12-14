# Воспроизведение

## Без данных соревнования

Проверено на Windows 10, Python 3.12, без GPU.

```bash
pip install -r requirements.txt
python -m pytest src -q                       # 63 теста, около 1.5 минуты
python scripts/collect_sigsearch_results.py   # таблицы и графики из логов
```

Сборка ансамбля на синтетике занимает около 15 секунд:

```bash
python -m src.final.synthetic --out tmp_synthetic
python -m src.final.members  --config tmp_synthetic/config.toml
python -m src.final.blend    --config tmp_synthetic/config.toml
python -m src.final.branches --config tmp_synthetic/config.toml
```

Если Python пишет `Failed to import encodings`, проверьте, не задана ли переменная `PYTHONHOME` от другой версии.

## Данные

| Файл | Размер |
|---|---:|
| [competition.zip](https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip): train, val, test, эмбеддинги | 19.2 ГБ |
| [sample_submission.parquet](https://storage.yandexcloud.net/avitotech-mlcup-2026/sample_submission.parquet): шаблон сабмита | 17 МБ |
| [baseline.zip](https://storage.yandexcloud.net/avitotech-mlcup-2026/baseline.zip): бейзлайны организаторов | 37 КБ |

Условия использования данных определяют организаторы. Архив распакуйте в `data/raw/`, чтобы получился каталог `data/raw/competition/{train,val,test}`, а шаблон положите в корень репозитория.

## Железо

Ниже узлы, на которых шли расчёты. Это не минимальные требования.

| Шаг | Узел | Время |
|---|---|---|
| T-B, 3 эпохи | состав узла не записан | 42 минуты |
| T-C, 2 эпохи | 4× GPU | 28 минут |
| T-D, XGBoost на 246.7 млн строк | 8× A100 80 ГБ | 1 час |
| стенд: сборка признаков | 1× A100 | 52 минуты |
| стенд: один набор, 3 сида | 1× A10 | 12–17 минут |

Подготовленные массивы занимают 40 ГБ, матрица признаков T-D ещё около 90 ГБ. Обучение LightGBM на всём train занимало около 132 ГБ оперативной памяти.

## Шаги

Команды запускаются из корня репозитория.

```bash
# 0. Подготовка и разведка
python -m src.data_prep --raw-dir data/raw/competition --out-dir data/memmap
python -m src.data_forensics --memmap-dir data/memmap

# 1. Признаки свежести и кодировщики истории
python -m src.tA_fresh_lf.build_fresh_lf --data-dir data/memmap --out-dir data/tA --device cuda
python -m src.tE_pretrain.train_pretrain --arch both --data-dir data/memmap --out-dir data/tE

# 2. Модели волны 1
python -m src.tB_e2e_trans.train --data-dir data/memmap --out-dir data/tB --epochs 3
python -m src.tC_hstu_ranker.train --memmap-dir data/memmap --out-dir data/tC --epochs 2
python -m src.tD_gbdt_full.train_gbdt --memmap-dir data/memmap --out-dir data/tD

# 3. Стенд сигналов
python -m src.sigsearch.build
python -m src.sigsearch.search --seeds 3 --rounds 400 --eta 0.08 --tag run1
```

Команды показывают порядок и основные флаги. T-B и T-C на нескольких GPU запускались через `torchrun`. Точные параметры прошлых запусков записаны в [журналах](README.md#журналы), остальные флаги выводит `--help`. Подготовка, признаки T-A, кодировщик и стенд одной командой: [`scripts/runcrate_pipeline.sh`](../scripts/runcrate_pipeline.sh); пути в нём рассчитаны на узел с каталогом `/data`.

Подробнее о стенде и о том, как добавить свой набор: [src/sigsearch/README.md](../src/sigsearch/README.md).

## Чего не хватает для части прогонов

- Наборам `old_*` и моделям по открытому рецепту нужны артефакты пакета [avito-personal-ranking-2026](https://github.com/hivaze/avito-personal-ranking-2026): входы, `prandom`, учителя. Как их собрать, описано в его документации.
- **Порядок лент в пакете другой.** Перед объединением постройте соответствие по `feed_id` и позиции кандидата и проверьте `item_id`. Совпадения числа строк недостаточно.
- В `configs/oldrecipe/` и в примере конфигурации ансамбля стоят пути узла (`/root/w/...`), их нужно заменить.
- XGBoost на GPU с `rank:ndcg` от запуска к запуску совпадает не полностью. Сравнивайте Δ, а не абсолютные значения.

## Сабмит

```bash
python -m src.final.write_submission write --scores data/final/selected_test.npy \
    --memmap data/memmap --sample sample_submission.parquet --out submissions/final.parquet
```

Команда разводит совпадающие оценки, сверяет пары `(feed_id, item_id)` с шаблоном и проверяет число строк.
