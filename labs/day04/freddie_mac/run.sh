#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
source .venv/bin/activate
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
mkdir -p runs
python -u -m src all --pilot --model xgb --device cpu "$@" >runs/pilot.log 2>&1
echo "pilot completed"
python -u -m src all --model xgb --device cpu "$@" >runs/xgb.log 2>&1 &
tree_job=$!
python -u -m src all --model lstm "$@" >runs/lstm.log 2>&1 &
lstm_job=$!
echo "xgb $tree_job lstm $lstm_job"
status=0
wait "$tree_job" || status=1
wait "$lstm_job" || status=1
echo "exit $status"
exit "$status"
