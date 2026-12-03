#!/bin/bash
# Revised Cohort B (24-h landmark, one stay per patient): LoRA training (final adapter, no checkpoint selection) and
# greedy inference with P(yes). Finished outputs are skipped on restart. One GPU job at a time.
cd /path/to/project
PY=python
D=lm; R=lm/out; mkdir -p $R
export PYTORCH_ALLOC_CONF=expandable_segments:True
step() { echo "[$(date '+%F %T')] $*"; }
train() {  # base data out seed
  [ -f "$3/adapter_model.safetensors" ] && { step "skip train $3"; return; }
  step "train $3"; $PY aki_validation_extra.py train --base $1 --data $2 --out $3 --seed $4 > logs_$(basename $3).txt 2>&1 || step "FAILED train $3"; }
infer() {  # adapter base data out
  [ -f "$4" ] && { step "skip $4"; return; }
  step "infer $1 on $3"; $PY aki_validation_extra.py infer --adapter $1 --base $2 --data $3 --out $4 --batch-size 32 2>&1 | grep -a "RESULT\|Error" || step "FAILED infer $4"; }
step "start"
# 1. main comparison: full cohort, three models (seed 42); evaluation and training predictions (calibration)
for m in qwen tinyllama smollm2; do
  train $m $D/full_train.json aki_lm_full_$m 42
  infer aki_lm_full_$m $m $D/full_eval.json $R/full_$m.json
done
# 2. 10,000-patient sample
for m in qwen tinyllama smollm2; do
  train $m $D/s10k_train.json aki_lm_s10k_$m 42
  infer aki_lm_s10k_$m $m $D/s10k_eval.json $R/s10k_$m.json
done
# 3. training-set P(yes) of the full-cohort models (recalibration and thresholds from training data)
for m in qwen tinyllama smollm2; do infer aki_lm_full_$m $m $D/full_train.json $R/full_${m}_train.json; done
# 4. prevalence enrichment and leave-one-site-out (Qwen2.5)
train qwen $D/E2_train_enriched20.json aki_lm_E2_qwen 42
infer aki_lm_E2_qwen qwen $D/full_eval.json $R/E2_qwen.json
for s in mimic eicu; do
  train qwen $D/E3_train_$s.json aki_lm_E3_${s}_qwen 42
  for t in mimic eicu; do infer aki_lm_E3_${s}_qwen qwen $D/E3_test_$t.json $R/E3_${s}_on_$t.json; done
done
# 5. simulation-trained adapters (version 5, replicate 1) on the real evaluation set
for n in 100000 200000 400000; do for p in 5 10 20; do
  infer aki_sim_v5_qwen_n${n}_p${p}_rep1 qwen $D/full_eval.json $R/E1_n${n}_p${p}.json
done; done
# 6. seed variation: Qwen2.5 full cohort, seeds 43 and 44
for sd in 43 44; do
  train qwen $D/full_train.json aki_lm_full_qwen_seed$sd $sd
  infer aki_lm_full_qwen_seed$sd qwen $D/full_eval.json $R/full_qwen_seed$sd.json
done
step "ALL DONE"
