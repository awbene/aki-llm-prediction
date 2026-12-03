#!/bin/bash
# Zero-shot probe on 2,000 synthetic cases of simulation version 6 (untuned Qwen2.5 base model).
cd /path/to/project
PY=/path/to/project/miniconda3/envs/rtf/bin/python
$PY make_zeroshot_synthetic.py
$PY aki_validation_extra.py infer --adapter none --base qwen --data lm/zeroshot_synthetic_v6.json \
    --out lm/out/zeroshot_synthetic_v6.json --batch-size 32 2>&1 | grep -a "RESULT\|Error"
