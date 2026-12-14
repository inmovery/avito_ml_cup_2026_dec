> **Архив.** Рабочий план из хода проекта, оставлен как был: часть утверждений и сроков устарела, не всё запланированное выполнено. Что получилось на самом деле — [`docs/experiments.md`](../experiments.md) и [`docs/results.md`](../results.md).

# Инфраструктура и профили подов для `avito_v2` (RunPod · `EU-RO-1`)

- **Последнее обновление:** `2026-12-02` (полный переход с Runcrate на **RunPod Secure Cloud** с постоянным хранилищем в дата-центре **`EU-RO-1`**).

---

## 1. Постоянное хранилище (RunPod Network Volume)

- **Том:** `avito-cup` (`id: <volume-id>`)
- **Дата-центр:** `EU-RO-1` (Румыния, Secure Cloud, тип `STANDARD`, объём `1 500 ГБ`)
- **Монтирование в поды Волн 2–3:**
  ```json
  "dataCenterIds": ["EU-RO-1"],
  "cloud": "SECURE",
  "mounts": {
    "network": [
      { "volumeId": "<volume-id>", "path": "/workspace" }
    ]
  }
  ```
- **Структура на томе (`/workspace/avito_v2/`):**
  - `/workspace/avito_v2/data/memmap/{train,val,test}/` — `40 ГБ` (Вариант А: `fp16` эмбеддинги, `fp32` `cand_f1_f5`, `val_meta.npz`, замок `cand_target_early_only.npy`)
  - `/workspace/avito_v2/data/raw/competition` $\to$ `../../../data/competition` — симлинк на сырые parquet-файлы и `sample_submission.parquet` (`16.8 МБ`)
  - `/workspace/avito_v2/data/tA/` — `44.4 ГБ` (`fresh_lf_{train,val,test}.npy`, `45` фич `float32`)
  - `/workspace/avito_v2/data/tB/` — `3.0 ГБ` (`8` чекпойнтов `97.86M` + `val/test_pred_s951.npy`)
  - `/workspace/avito_v2/data/tC/` — `1.9 ГБ` (`8` чекпойнтов `59.94M` + `val/test_pred_s951.npy`)
  - `/workspace/avito_v2/data/tD/` — `88 МБ` (`cb_s951.cbm`, `lgb_s951.txt`, `xgb_s951.ubj`, `exposure_model.npz`, `val/test_pred_*`)
  - `/workspace/avito_v2/data/tE/` — `119 МБ` (`pretrained_hist_hstu.pt`, `pretrained_hist_transformer.pt`)
  - `/workspace/avito_v2/data/w2/` — целевой каталог артефактов Волны 2

---

## 2. Рекомендуемые профили подов в `EU-RO-1` (нулевое время копирования данных)

Поскольку том `<volume-id>` привязан к `EU-RO-1`, размещение подов в `EU-RO-1` даёт **мгновенный доступ ко всем `125+ ГБ` данных без сетевой перекачки**:

| Задача Волн 2–3 | Профиль в `EU-RO-1` (Secure Cloud) | VRAM / vCPU / RAM | Тариф (`list-gpu-types` / `list-cpu-types`) | Рекомендуемый образ (`minCudaVersion`) |
|---|---|---|---|---|
| **Пре-флайт тесты (`10/10`) и 1-batch smoke-check** | `1× NVIDIA RTX PRO 4500 Blackwell` или `1× RTX A4500` | `20–32 ГБ` VRAM, `12 vCPU`, `62 ГБ` RAM | `\$0.25–\$0.72/ч` | `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (`12.8`) |
| **Очередь 1 (`W2 Overlay` + `Teacher R1` + `Fresh-GNN`)** | `4× NVIDIA RTX PRO 6000 Blackwell Server Edition` | **`384 ГБ` VRAM** (`4×96`), **`112 vCPU`**, **`754 ГБ` RAM** | **`\$10.76/ч`** (`4 × \$2.69`) | `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (`12.8`) |
| **Очередь 2 (`T-B v2`, `T-C v2` + `abl`)** | `4× NVIDIA RTX PRO 6000 Blackwell Server Edition` (или `1–4× NVIDIA B200`) | `384 ГБ` VRAM, `112 vCPU`, `754 ГБ` RAM | `\$10.76/ч` (`B200`: `\$8.99/GPU/ч`) | `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (`12.8`) |
| **Очередь 2 (`T-D v2` Full-Train GBDT `246.7M × 162`)** | `2–4× NVIDIA RTX PRO 6000 Blackwell Server Edition` | `192–384 ГБ` VRAM, `56–112 vCPU`, **`377–754 ГБ` RAM** | `\$5.38–\$10.76/ч` | `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (`12.8`) |
| **Очередь 3 (`Top-30 Reranker`, `MoE`, `LP-FT` Волны 3)** | `1× NVIDIA RTX PRO 6000 Blackwell Server Edition` (или `1× A100 80GB PCIe`) | `80–96 ГБ` VRAM, `14–28 vCPU`, `92–180 ГБ` RAM | `\$2.09–\$2.69/ч` | `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (`12.8`) |

> **Запасной межрегиональный маршрут (если в `EU-RO-1` временно разобраны крупные карты):** `8× H100 80GB HBM3` (`CA-MTL-1`, `\$35.12/ч`), `8× A100-SXM4-80GB` (`US-MD-1`, `\$17.52/ч`), `8× RTX PRO 6000 Blackwell` (`US-NC-2`, `1509 ГБ` RAM, `\$21.52/ч`).

---

## 3. Обязательные эксплуатационные правила на RunPod

1. **Прогрев RAM-кэша перед DDP / GBDT на MooseFS:**
   Том `<volume-id>` работает поверх сетевой ФС MooseFS. Чтобы `DataLoader` со случайным доступом к `memmap` не упирался в сетевой RTT мелких страниц, на нодах с `377–754 ГБ` RAM перед обучением выполняем последовательный прогрев в page cache (`cat /workspace/avito_v2/data/memmap/train/*.npy /workspace/avito_v2/data/tA/fresh_lf_train.npy > /dev/null`) либо копирование `memmap` на локальный NVMe `/tmp/memmap` (`disk: 150`). Все чекпойнты и итоговые `.npy`/`.json` пишутся **строго на `/workspace/avito_v2/`** (Network Volume), так как контейнерный диск удаляется при `stop`/`terminate`.
2. **Переменные окружения для многоядерных узлов (`56–112+ vCPU`):**
   ```bash
   export NUMPY_MADVISE_HUGEPAGE=0
   export OPENBLAS_NUM_THREADS=1
   export MKL_NUM_THREADS=1
   export OMP_NUM_THREADS=64
   export PYTHONUNBUFFERED=1
   ```
   *(Не ставить `OMP_NUM_THREADS=1` при построении `QuantileDMatrix` в `XGBoost` — `OMP_NUM_THREADS=64` ускоряет квантилизацию в `45×`.)*
3. **Контроль расходов:** вычислительные GPU-поды удаляются через `delete-pod` сразу после верификации сохранённых артефактов (`0 NaN/Inf`) на томе `<volume-id>`; сам том `<volume-id>` никогда не удаляется.
