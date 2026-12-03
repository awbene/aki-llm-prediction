#!/bin/bash
# Second queue (after run_lm.sh): training-set P(yes) for Cohort A and the 10,000 sample, zero-shot probe.
cd /path/to/project
PY=python
R=lm/out; RA=validation_extra/reeval
step() { echo "[$(date '+%F %T')] $*"; }
infer() { [ -f "$4" ] && { step "skip $4"; return; }
  step "infer $1 on $3"; $PY aki_validation_extra.py infer --adapter $1 --base $2 --data $3 --out $4 --batch-size ${5:-32} 2>&1 | grep -a "RESULT\|Error" || step "FAILED $4"; }
while pgrep -f run_lm.sh > /dev/null; do sleep 60; done
for a in tinyllama:1 tinyllama:5 qwen:5 smollm2:5; do m=${a%%:*}; o=${a##*:}
  infer aki_cohortA_en_struct_${m}_os${o} $m validation_extra/val_A_en_struct_train.json $RA/A_en_struct_${m}_os${o}_train.json 4; done
for m in qwen tinyllama smollm2; do infer aki_lm_s10k_$m $m lm/s10k_train.json $R/s10k_${m}_train.json; done
infer none qwen lm/s10k_eval.json $R/zeroshot_real.json
infer none qwen lm/zeroshot_synthetic_v5.json $R/zeroshot_synthetic.json
step "ALL DONE"
