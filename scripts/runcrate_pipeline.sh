#!/usr/bin/env bash
# Полная сборка avito_v2 с нуля и проверка всех наборов признаков.
# Запуск: nohup bash scripts/runcrate_pipeline.sh > /data/pipeline.log 2>&1 &
set -euo pipefail
export AVITO_ROOT=/data/avito_v2/data NUMPY_MADVISE_HUGEPAGE=0 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=/data/avito_v2
mkdir -p $R/data/raw /data/dl
cd $R
ts() { date -u +%H:%M:%S; }
PIP="python3 -m pip install -q $(python3 -m pip install --help | grep -q break-system-packages && echo --break-system-packages || true)"

echo "[$(ts)] pip"
$PIP numpy polars pyarrow numba xgboost lightgbm threadpoolctl scipy scikit-learn
python3 -c "import torch" 2>/dev/null || $PIP torch
python3 -c "import torch; print('torch', torch.__version__, torch.cuda.is_available())"

if [ ! -f /data/dl/competition.zip.ok ]; then
  echo "[$(ts)] download"
  until curl -sSfL --retry 20 --retry-delay 5 -C - -o /data/dl/competition.zip https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip; do echo "[$(ts)] download retry"; sleep 5; done
  touch /data/dl/competition.zip.ok
fi
if [ ! -d $R/data/raw/competition/train ]; then
  echo "[$(ts)] unzip"
  cd $R/data/raw && python3 -c "import zipfile; zipfile.ZipFile('/data/dl/competition.zip').extractall('.')" && cd $R
  [ -d $R/data/raw/competition ] || { d=$(ls -d $R/data/raw/*/ | head -1); mv "$d" $R/data/raw/competition; }
fi
if [ ! -f $R/data/memmap/rowmap_sha256.json ]; then
  echo "[$(ts)] data_prep"
  python3 -m src.data_prep --raw-dir data/raw/competition --out-dir data/memmap
fi
echo "[$(ts)] memmap ready"

# параллельно: признаки трека A (GPU SVD + CPU) и предобучение кодировщика (GPU)
(
  if [ ! -f $R/data/tA/fresh_lf_test.npy ]; then
    echo "[$(ts)] fresh_lf start"
    python3 -m src.tA_fresh_lf.build_fresh_lf --data-dir data/memmap --out-dir data/tA --log-path data/tA_log.md --device cuda --skip-eval > /data/fresh_lf.log 2>&1
  fi
  echo "[$(ts)] fresh_lf ready"
) &
P1=$!
(
  if [ ! -f $R/data/tE_early/pretrained_hist_hstu_full.pt ]; then
    echo "[$(ts)] encoder pretrain start (train days 6-13 only)"
    python3 -m src.sigsearch.subsplit --out train_early > /data/encoder.log 2>&1
    python3 -m src.tE_pretrain.train_pretrain --arch hstu --data-dir data/memmap --out-dir data/tE_early        --log-path data/tE_early_log.md --train-splits train_early --epochs 2 --batch-size 256 --no-eval --num-workers 10 >> /data/encoder.log 2>&1
  fi
  echo "[$(ts)] encoder ready"
) &
P2=$!
wait $P1; wait $P2
[ -f $R/data/tA/fresh_lf_test.npy ] || { echo "fresh_lf FAILED"; exit 1; }

echo "[$(ts)] sigsearch build"
SIG_CACHE=/data/sig SIG_SHARED=/data/sig_shared python3 -m src.sigsearch.build
echo "[$(ts)] consistency"
SIG_CACHE=/data/sig python3 -m src.sigsearch.consistency || echo "consistency failed"
echo "[$(ts)] sigsearch search"
SIG_CACHE=/data/sig python3 -m src.sigsearch.search --seeds 3 --rounds 400 --eta 0.08 --tag scratch1
echo "[$(ts)] PIPELINE DONE"
