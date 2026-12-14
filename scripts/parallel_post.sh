#!/bin/bash
# Хвост пайплайна с параллельным скринингом: 2 процесса на этой машине + воркеры из /data/workers.txt (IP по строке).
export AVITO_ROOT=/data/avito_v2/data NUMPY_MADVISE_HUGEPAGE=0 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /data/avito_v2
ts() { date -u +%H:%M:%S; }
SS="ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30"
ARGS="--seeds 3 --rounds 400 --eta 0.08"
G1="new_local18,re_encoder,re_covis,re_luo,re_posclone,placebo_noise"
G2="re_srctype,re_comp,re_all,everything,variant_nopop"
G3="new_itemlag,new_cluster,new_userprev,new_freshpool,new_domain"
G4="abl_no_fresh,abl_no_C,abl_no_B,recipe_no_debias,recipe_pos_feature"

until [ -f data/tA/fresh_lf_test.npy ] && ! pgrep -f build_fresh_lf >/dev/null; do sleep 30; done
echo "[$(ts)] fresh_lf ready"
if [ ! -f /data/sig/build.ok ]; then
  echo "[$(ts)] sigsearch build"
  SIG_CACHE=/data/sig SIG_SHARED=/data/sig_shared python3 -m src.sigsearch.build > /data/build.log 2>&1 || { echo "BUILD FAILED"; tail -20 /data/build.log; exit 1; }
  touch /data/sig/build.ok
fi
echo "[$(ts)] build ready"
(SIG_CACHE=/data/sig python3 -m src.sigsearch.consistency > /data/consistency.log 2>&1; echo "[$(ts)] consistency done") &

# воркеры: копия кэша, кода и val_meta
until [ -s /data/workers.txt ]; do sleep 20; done
i=0
for W in $(cat /data/workers.txt); do
  i=$((i+1))
  G=$([ $i -eq 1 ] && echo $G3 || echo $G4)
  (
    $SS root@$W "mkdir -p /data/avito_v2/data/memmap /data/sig" &&
    tar -C /data/avito_v2 --exclude=__pycache__ -cf - src | $SS root@$W "tar -C /data/avito_v2 -xf -" &&
    scp -q -o StrictHostKeyChecking=accept-new data/memmap/val_meta.npz root@$W:/data/avito_v2/data/memmap/ &&
    tar -C /data/sig --exclude=res -cf - . | $SS root@$W "tar -C /data/sig -xf -" &&
    $SS root@$W "python3 -m pip install -q \$(python3 -m pip install --help | grep -q break-system && echo --break-system-packages) 'numpy<2' xgboost numba pyarrow lightgbm >/dev/null 2>&1; cd /data/avito_v2 && AVITO_ROOT=/data/avito_v2/data SIG_CACHE=/data/sig python3 -m src.sigsearch.search $ARGS --screen-only --arms $G --tag w$i > /data/search_w$i.log 2>&1" ;
    scp -q -o StrictHostKeyChecking=accept-new "root@$W:/data/sig/res/*.npz" /data/sig/res/ ;
    scp -q "root@$W:/data/search_w$i.log" /data/ ;
    echo "[$(ts)] worker $W ($G) done"
  ) &
done
echo "[$(ts)] screening started on workers"
SIG_CACHE=/data/sig python3 -m src.sigsearch.search $ARGS --screen-only --arms $G1 --tag p1 > /data/search_p1.log 2>&1 &
sleep 120
SIG_CACHE=/data/sig python3 -m src.sigsearch.search $ARGS --screen-only --arms $G2 --tag p2 > /data/search_p2.log 2>&1 &
wait
echo "[$(ts)] all screening done; final greedy"
SIG_CACHE=/data/sig python3 -m src.sigsearch.search $ARGS --tag scratch1 > /data/search_final.log 2>&1 || { echo "SEARCH FAILED"; tail -20 /data/search_final.log; exit 1; }
echo "[$(ts)] PIPELINE DONE"
