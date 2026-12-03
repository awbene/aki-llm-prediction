#!/bin/bash
# Simulation version 6 (parameters from the revised Cohort B): 3 sizes x 3 prevalences x 3 replicates.
# Qwen2.5-1.5B trained and evaluated with the same pipeline as Cohort B (aki_validation_extra.py: final adapter after
# three epochs, greedy decoding, P(yes)). Order: replicate 1 (small cells first) -> synthetic-to-real transfer (E1) ->
# replicates 2 and 3. Finished outputs are skipped on restart.
cd /path/to/project
PY=/path/to/project/miniconda3/envs/rtf/bin/python
D=sim_scaling_v6; O=sim_v6_out; mkdir -p $O
export PYTORCH_ALLOC_CONF=expandable_segments:True
step() { echo "[$(date '+%F %T')] $*"; }
run_rep() {
  rep=$1
  [ -f $D/eval_n400000_p20_rep${rep}.json ] || { step "generate data rep $rep"; $PY simulate_scaling_data_v6.py --rep $rep; }
  for n in 100000 200000 400000; do for p in 5 10 20; do
    tag=n${n}_p${p}_rep${rep}; ad=aki_sim_v6_qwen_$tag
    if [ ! -f $ad/adapter_model.safetensors ]; then
      step "train $tag"
      $PY aki_validation_extra.py train --base qwen --data $D/train_$tag.json --out $ad --seed 42 > logs_$ad.txt 2>&1 \
        || step "FAILED train $tag"
    fi
    [ -f $O/$tag.json ] || { step "infer $tag"; $PY aki_validation_extra.py infer --adapter $ad --base qwen \
        --data $D/eval_$tag.json --out $O/$tag.json --batch-size 32 2>&1 | grep -a "RESULT\|Error" || step "FAILED infer $tag"; }
  done; done
}
step "start"
run_rep 1
for n in 100000 200000 400000; do for p in 5 10 20; do
  f=lm/out/E1v6_n${n}_p${p}.json
  [ -f $f ] || { step "E1 n=$n p=$p"; $PY aki_validation_extra.py infer --adapter aki_sim_v6_qwen_n${n}_p${p}_rep1 \
      --base qwen --data lm/full_eval.json --out $f --batch-size 32 2>&1 | grep -a "RESULT\|Error" || step "FAILED E1 $f"; }
done; done
run_rep 2
run_rep 3
step "ALL DONE"
