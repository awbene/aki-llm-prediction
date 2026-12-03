"""
Zero-shot probe, synthetic part: 2,000 cases drawn at random (seed 42) from the evaluation set of simulation version 6
(n=100,000, 5% prevalence, replicate 1). The real part uses the evaluation set of the 10,000-patient sample
(lm/s10k_eval.json, 2,000 patients). Both are passed to aki_validation_extra.py infer --adapter none (run_zeroshot_v6.sh; version 5 originally via run_lm2.sh).
"""
import json
import random

src = json.load(open("/path/to/project/sim_scaling_v6/eval_n100000_p5_rep1.json"))
sample = random.Random(42).sample(src, 2000)
json.dump(sample, open("/path/to/project/lm/zeroshot_synthetic_v6.json", "w"))
print(f"{len(sample)} cases, AKI {sum(r['label'] == 'yes' for r in sample)}")
