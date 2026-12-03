"""
Additional validation analyses for the local-LLM AKI manuscript (Qwen2.5-1.5B, LoRA).

  prepare   build the training/test JSON files for the new experiments from the existing reprodICU split
  infer     batched greedy inference of a LoRA adapter on a JSON test file; stores per-patient
            generated answer and P(yes) from the first generated token (yes vs no logits)
  train     LoRA fine-tuning with the hyperparameters of train_aki_reprodicu_full.py, but without
            checkpoint selection on the evaluation set (the final adapter after 3 epochs is used);
            --base selects the model, --seed the random seed (LoRA initialisation and data order)

Experiments
  E0  reproduction: full-cohort adapter (aki_reprodicu_full_qwen) on the full evaluation set, with
      per-patient output (needed for per-database results; check against the stored counts)
  E1  simulation -> real: version 5 adapters (replicate 1; 5%, 10%, 20% prevalence; n = 100k/200k/400k)
      on the real Cohort B evaluation set (27,389 stays, 5.0% AKI)
  E2  prevalence enrichment in real data: Cohort B training set with all AKI events and a random
      subsample of non-events so that AKI = 20%; evaluated on the unchanged evaluation set
  E3  leave-one-site-out: MIMIC (III + IV; one hospital) -> eICU-CRD (208 hospitals) and vice versa;
      training on the training-split stays of the source, testing on the evaluation-split stays of the target

Usage
  python aki_validation_extra.py prepare
  python aki_validation_extra.py infer --adapter aki_reprodicu_full_qwen --data reprodicu_full_eval.json --out val_E0_full.json
  python aki_validation_extra.py train --data val_E2_train_enriched20.json --out aki_val_E2_enriched20_qwen
"""
import argparse
import json
import random
import time
from pathlib import Path

HOME = Path("/path/to/project")
VAL = HOME / "validation_extra"
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MODELS = {"qwen": "Qwen/Qwen2.5-1.5B-Instruct", "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
          "smollm2": "HuggingFaceTB/SmolLM2-1.7B-Instruct"}
COHORT_A_TEMPLATE = "Predict AKI: yes/no\n\n{text}\n\nAnswer: "      # train_aki_cohortA_v2.py
MAX_LEN = 512
IGNORE_INDEX = -100
PROMPT_TEMPLATE = (
    "{text}\n\nDoes this patient develop acute kidney injury during this "
    "hospitalization? Yes or no?\nAnswer: "
)
SEED = 42


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------
def prepare():
    import pandas as pd
    VAL.mkdir(exist_ok=True)
    tr = json.load(open(HOME / "reprodicu_full_train.json"))
    ev = json.load(open(HOME / "reprodicu_full_eval.json"))
    trs = pd.read_csv(HOME / "reprodicu_full_train_structured.csv")
    evs = pd.read_csv(HOME / "reprodicu_full_eval_structured.csv")
    assert len(tr) == len(trs) and len(ev) == len(evs)
    for rows, s in ((tr, trs), (ev, evs)):          # row order of text and structured files must match
        assert all((r["label"] == "yes") == (a == 1) for r, a in zip(rows, s.aki))

    def dump(rows, name):
        if (VAL / name).exists():
            print("exists:", name); return
        json.dump(rows, open(VAL / name, "w"), ensure_ascii=False)
        n_yes = sum(r["label"] == "yes" for r in rows)
        print(f"{name}: n={len(rows)}, AKI={n_yes} ({n_yes / len(rows):.1%})")

    # E2: all training AKI events + random non-events so that prevalence = 20%
    rng = random.Random(SEED)
    yes = [r for r in tr if r["label"] == "yes"]
    no = [r for r in tr if r["label"] == "no"]
    keep_no = rng.sample(no, 4 * len(yes))
    e2 = yes + keep_no
    rng.shuffle(e2)
    dump(e2, "val_E2_train_enriched20.json")

    # E3: sites. MIMIC-III and MIMIC-IV come from the same hospital -> one site
    site_tr = trs["Source Dataset"].map(lambda s: "eicu" if s == "eICU-CRD" else "mimic")
    site_ev = evs["Source Dataset"].map(lambda s: "eicu" if s == "eICU-CRD" else "mimic")
    for site in ("mimic", "eicu"):
        dump([r for r, s in zip(tr, site_tr) if s == site], f"val_E3_train_{site}.json")
        dump([r for r, s in zip(ev, site_ev) if s == site], f"val_E3_test_{site}.json")
    # Cohort A evaluation set: identical construction and split as train_aki_cohortA_v2.py
    from sklearn.model_selection import train_test_split
    df = pd.read_excel(HOME / "AKI_RTS_Prediktion_Data_300_textfixed.xlsx")
    rows_a = [{"text": str(r["Text"]), "label": "yes" if float(r["AKI_KDIGO"]) > 0 else "no", "id": str(r["id"])}
              for _, r in df.iterrows() if not pd.isna(r["Text"]) and not pd.isna(r["AKI_KDIGO"])]
    _, ev_a = train_test_split(rows_a, test_size=0.2, stratify=[r["label"] for r in rows_a], random_state=42)
    stored = json.load(open(HOME / "cohortA_v2_result_qwen_os5.json"))["predictions"]
    assert [r["id"] for r in ev_a] == [p["id"] for p in stored], "Cohort A evaluation set differs from the original"
    dump(ev_a, "val_A_eval.json")
    # site label of every evaluation row (for per-database results of E0/E1/E2)
    json.dump(list(evs["Source Dataset"]), open(VAL / "eval_source_dataset.json", "w"))


# ---------------------------------------------------------------------------
# infer
# ---------------------------------------------------------------------------
def infer(adapter, data, out, batch_size, base_key="qwen", template="default", special_tokens=True):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = json.load(open(data))
    prompt_t = COHORT_A_TEMPLATE if template == "cohortA" else PROMPT_TEMPLATE
    # tokenizer saved with the adapter, as in the original evaluation code
    tok = AutoTokenizer.from_pretrained(str(adapter) if (Path(adapter) / "tokenizer_config.json").exists()
                                        else MODELS[base_key])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"                          # left padding for batched generation
    base = AutoModelForCausalLM.from_pretrained(MODELS[base_key], dtype=torch.float16, device_map="cuda:0")
    # adapter "none": untuned base model (zero-shot probe)
    model = base.eval() if str(adapter) == "none" else PeftModel.from_pretrained(base, str(adapter)).eval()
    yes_id = tok("yes", add_special_tokens=False)["input_ids"]
    no_id = tok("no", add_special_tokens=False)["input_ids"]
    yes_id, no_id = yes_id[0], no_id[0]               # first token of the trained answer
    assert yes_id != no_id

    preds, p_yes, t0 = [], [], time.time()
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        # add_special_tokens left at its default, as in the original evaluation code (adds BOS for TinyLlama);
        # --no-special-tokens tokenizes the prompt exactly as in training (check of the BOS mismatch)
        enc = tok([prompt_t.format(text=r["text"]) for r in batch], return_tensors="pt", padding=True,
                  add_special_tokens=special_tokens).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=3, do_sample=False, pad_token_id=tok.eos_token_id,
                               output_scores=True, return_dict_in_generate=True)
        first = g.scores[0].float()                    # logits of the first generated token
        p = torch.softmax(first[:, [yes_id, no_id]], dim=-1)[:, 0]
        texts = tok.batch_decode(g.sequences[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        preds += ["yes" if "yes" in t.lower() else "no" for t in texts]   # same rule as the original scripts
        p_yes += p.tolist()
        if (i // batch_size) % 50 == 0:
            done = i + len(batch)
            print(f"  {done}/{len(rows)}  {done / (time.time() - t0):.1f}/s", flush=True)

    labels = [r["label"] for r in rows]
    tp = sum(p == "yes" and l == "yes" for p, l in zip(preds, labels))
    fp = sum(p == "yes" and l == "no" for p, l in zip(preds, labels))
    fn = sum(p == "no" and l == "yes" for p, l in zip(preds, labels))
    tn = len(labels) - tp - fp - fn
    res = {"adapter": str(adapter), "data": str(data), "base": base_key, "template": template, "n": len(rows), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
           "seconds": round(time.time() - t0), "pred": preds, "p_yes": p_yes,
           "label": [int(l == "yes") for l in labels], "id": [r.get("id") for r in rows]}
    json.dump(res, open(out, "w"))
    print(f"RESULT {Path(adapter).name} on {Path(data).name}: tp={tp} fp={fp} fn={fn} tn={tn} "
          f"sens={tp / max(tp + fn, 1):.4f} ({res['seconds']} s)", flush=True)


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------
def train(data, out, base_key="qwen", seed=SEED):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    rows = json.load(open(data))
    n_yes = sum(r["label"] == "yes" for r in rows)
    print(f"Train {Path(data).name}: {len(rows)} (yes: {n_yes}, {n_yes / len(rows):.1%})", flush=True)
    tok = AutoTokenizer.from_pretrained(MODELS[base_key])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def tokenize_example(ex):                          # identical to train_aki_reprodicu_full.py
        prompt_ids = tok(PROMPT_TEMPLATE.format(text=ex["text"]), add_special_tokens=False)["input_ids"]
        answer_ids = tok(f"{ex['label']}{tok.eos_token}", add_special_tokens=False)["input_ids"]
        input_ids = prompt_ids + answer_ids
        labels = [IGNORE_INDEX] * len(prompt_ids) + answer_ids
        if len(input_ids) > MAX_LEN:
            input_ids, labels = input_ids[-MAX_LEN:], labels[-MAX_LEN:]
        return {"input_ids": input_ids, "labels": labels}

    ds = Dataset.from_list(rows).map(tokenize_example, remove_columns=["text", "label"])

    def collate(features):                             # prompt-masking collator, right padding
        m = max(len(f["input_ids"]) for f in features)
        pad = lambda x, v: x + [v] * (m - len(x))
        return {"input_ids": torch.tensor([pad(f["input_ids"], tok.pad_token_id) for f in features]),
                "attention_mask": torch.tensor([pad([1] * len(f["input_ids"]), 0) for f in features]),
                "labels": torch.tensor([pad(f["labels"], IGNORE_INDEX) for f in features])}

    base = AutoModelForCausalLM.from_pretrained(MODELS[base_key], dtype=torch.float16, device_map="cuda:0")
    base.config.pad_token_id = tok.pad_token_id
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"],
                                            lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    args = TrainingArguments(output_dir=str(out), per_device_train_batch_size=4, gradient_accumulation_steps=8,
                             num_train_epochs=3, learning_rate=2e-4, fp16=True, logging_steps=100,
                             eval_strategy="no", save_strategy="no", warmup_steps=50, seed=seed, data_seed=seed,
                             report_to=[])
    Trainer(model=model, args=args, train_dataset=ds, data_collator=collate, processing_class=tok).train()
    model.save_pretrained(str(out)); tok.save_pretrained(str(out))
    print(f"=== DONE training {out} ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "infer", "train"])
    ap.add_argument("--adapter"); ap.add_argument("--data"); ap.add_argument("--out")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--base", default="qwen", choices=list(MODELS))
    ap.add_argument("--template", default="default", choices=["default", "cohortA"])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-special-tokens", action="store_true")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare()
    elif a.cmd == "infer":
        infer(a.adapter, a.data, a.out, a.batch_size, a.base, a.template, not a.no_special_tokens)
    else:
        train(a.data, a.out, a.base, a.seed)
