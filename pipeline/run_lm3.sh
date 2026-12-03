#!/bin/bash
# Third queue (after run_lm2.sh): TinyLlama BOS check. Training tokenized prompts without special tokens; inference
# added BOS (TinyLlama only). Re-run TinyLlama inference without BOS on the 10,000 sample, the full cohort and Cohort A.
cd /path/to/project
PY=python
step() { echo "[$(date '+%F %T')] $*"; }
while pgrep -f "run_lm.sh|run_lm2.sh" > /dev/null; do sleep 60; done
nb() { [ -f "$3" ] && { step "skip $3"; return; }
  step "infer (no BOS) $1 on $2"; $PY aki_validation_extra.py infer --adapter $1 --base tinyllama --data $2 --out $3 \
    --batch-size ${4:-32} --no-special-tokens 2>&1 | grep -a "RESULT\|Error" || step "FAILED $3"; }
nb aki_lm_s10k_tinyllama lm/s10k_eval.json lm/out/s10k_tinyllama_nobos.json
nb aki_lm_full_tinyllama lm/full_eval.json lm/out/full_tinyllama_nobos.json
nb aki_cohortA_en_struct_tinyllama_os5 validation_extra/val_A_en_struct_eval.json validation_extra/reeval/A_en_struct_tinyllama_os5_nobos.json 4
step "ALL DONE"
