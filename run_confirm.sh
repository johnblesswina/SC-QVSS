#!/bin/sh
# Confirmation test: the ultrasound tests on 200 patients not used elsewhere. Run after run_all.sh.
set -e
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1; PY=${PYTHON:-python3}
mkdir -p results_confirm; cp results/device_noise.json results_confirm/
for s in tumour_exp tumour_pershare qkd_compare semantic final_exp visuals; do
  RESULTS_DIR=results_confirm TEST_START=300 $PY src/$s.py
done
$PY src/confirm.py
