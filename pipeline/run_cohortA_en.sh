#!/bin/bash
# Cohort A, English TabLLM-style input: structured only (main) and admission note + structured (exploratory).
# LoRA training (final adapter, no checkpoint selection) + greedy inference with P(yes) (Cohort B question template).
cd /path/to/project
PY=python
R=validation_extra/reeval
export PYTORCH_ALLOC_CONF=expandable_segments:True
step() { echo "[$(date '+%F %T')] $*"; }
$PY build_cohortA_text_en.py
for inp in struct note; do
for a in tinyllama:1 tinyllama:5 qwen:5 smollm2:5; do
  m=${a%%:*}; o=${a##*:}; d=aki_cohortA_en_${inp}_${m}_os${o}
  [ -f $d/adapter_model.safetensors ] || { step "train $d"; $PY train_aki_cohortA_en.py --input $inp --model $m --oversample $o $( [ "$inp$m" = noteqwen ] && echo "--micro-batch 1" ) > logs_$d.txt 2>&1 || step "FAILED train $d"; }
  [ -f $R/A_en_${inp}_${m}_os${o}.json ] || { step "infer $d"; $PY aki_validation_extra.py infer --adapter $d --base $m --template default \
      --data validation_extra/val_A_en_${inp}_eval.json --out $R/A_en_${inp}_${m}_os${o}.json --batch-size 4 2>&1 | grep -a "RESULT\|Error" || step "FAILED infer $d"; }
done; done
step "ALL DONE"
