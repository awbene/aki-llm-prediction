#!/bin/bash
# Usage: ./run_sim_scaling_v5_rep.sh <rep>   (e.g. 2, then 3)
# Generates the 9 v5 cells for this replicate, then trains Qwen2.5 on each.
set -e
REP=${1:?usage: $0 <rep>}
cd /path/to/project
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYTHON=python

echo "=== SIM-SCALING V5 REP=$REP PIPELINE START $(date) ==="
echo "=== data generation rep=$REP start $(date) ==="
$PYTHON simulate_scaling_data_v5.py --rep $REP
echo "=== data generation rep=$REP done $(date) ==="

for size in 100000 200000 400000; do
  for prev in 5 10 20; do
    if [ -f "sim_scaling_v5_result_n${size}_p${prev}_rep${REP}.json" ]; then
      echo "=== n=$size p=$prev rep=$REP already done, skipping ==="; continue
    fi
    echo "=== n=$size p=$prev rep=$REP start $(date) ==="
    $PYTHON train_aki_sim_scaling_v5.py --size $size --prevalence $prev --rep $REP
    echo "=== n=$size p=$prev rep=$REP done $(date) ==="
  done
done

echo "=== SIM-SCALING V5 REP=$REP PIPELINE ALL DONE $(date) ==="
