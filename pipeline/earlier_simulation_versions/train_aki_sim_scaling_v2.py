"""
AKI-Vorhersage (Qwen2.5-1.5B, LoRA) auf den semi-synthetischen Skalierungs-
Datensaetzen (kalibriert auf die echte reprodICU-Kohorte).

Aufruf:
    python train_aki_sim_scaling.py --size 100000 --rep 1
"""
import argparse
import json

import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    TrainingArguments, Trainer,
)
from peft import LoraConfig, get_peft_model, PeftModel

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

parser = argparse.ArgumentParser()
parser.add_argument("--size", type=int, required=True)
parser.add_argument("--rep", type=int, required=True)
args = parser.parse_args()

TAG = f"n{args.size}_rep{args.rep}"
OUTPUT_DIR = f"./aki_sim_v2_qwen_{TAG}"
MAX_LEN = 512
IGNORE_INDEX = -100
PROMPT_TEMPLATE = (
    "{text}\n\nDoes this patient develop acute kidney injury during this "
    "hospitalization? Yes or no?\nAnswer: "
)

with open(f"/path/to/project/sim_scaling_v2/train_{TAG}.json") as f:
    train_rows = json.load(f)
with open(f"/path/to/project/sim_scaling_v2/eval_{TAG}.json") as f:
    eval_rows_keep = json.load(f)

n_yes = sum(r["label"] == "yes" for r in train_rows)
print(f"[{TAG}] Train: {len(train_rows)} (yes: {n_yes}, {n_yes/len(train_rows):.1%})  "
      f"Eval: {len(eval_rows_keep)}", flush=True)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


def tokenize_example(ex: dict) -> dict:
    prompt = PROMPT_TEMPLATE.format(text=ex["text"])
    answer = f"{ex['label']}{tokenizer.eos_token}"
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    input_ids = prompt_ids + answer_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + answer_ids
    if len(input_ids) > MAX_LEN:
        overflow = len(input_ids) - MAX_LEN
        input_ids = input_ids[overflow:]
        labels = labels[overflow:]
    return {"input_ids": input_ids, "labels": labels}


from datasets import Dataset

train_dataset = Dataset.from_list(train_rows).map(
    tokenize_example, remove_columns=["text", "label"]
)
eval_dataset = Dataset.from_list(eval_rows_keep).map(
    tokenize_example, remove_columns=["text", "label"]
)


class PromptMaskingCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list) -> dict:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            ids, lbl = f["input_ids"], f["labels"]
            pad_len = max_len - len(ids)
            input_ids.append(ids + [self.pad_token_id] * pad_len)
            attention_mask.append([1] * len(ids) + [0] * pad_len)
            labels.append(lbl + [IGNORE_INDEX] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attention_mask),
            "labels": torch.tensor(labels),
        }


data_collator = PromptMaskingCollator(pad_token_id=tokenizer.pad_token_id)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, dtype=torch.float16, device_map="cuda:0"
)
base_model.config.pad_token_id = tokenizer.pad_token_id

lora_config = LoraConfig(
    r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
)
model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()

# Keine Zwischen-Evaluationen waehrend des Trainings: bei den hier verwendeten
# grossen Eval-Sets (bis 80.000) kostet ein einzelner voller Eval-Durchlauf
# mehrere Minuten, und selbst bei nur 6 Durchlaeufen pro Lauf summiert sich das
# auf Stunden Overhead. Es wird ausschliesslich das Modell nach den vollen 3
# Epochen fuer die finale (generative) Auswertung verwendet.
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=100,
    eval_strategy="no",
    save_strategy="no",
    warmup_steps=20,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
    processing_class=tokenizer,
)

trainer.train()
trainer.save_model(OUTPUT_DIR)

del base_model, model
torch.cuda.empty_cache()

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, dtype=torch.float16, device_map="cuda:0"
)
model = PeftModel.from_pretrained(base_model, OUTPUT_DIR)
tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)


def predict_aki(text: str) -> str:
    prompt = PROMPT_TEMPLATE.format(text=text)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=3, pad_token_id=tokenizer.eos_token_id
        )
    ans = tokenizer.decode(
        out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
    ).lower()
    return "yes" if "yes" in ans else "no"


preds = []
for i, ex in enumerate(eval_rows_keep):
    preds.append(predict_aki(ex["text"]))
    if (i + 1) % 5000 == 0:
        print(f"  eval {i+1}/{len(eval_rows_keep)}", flush=True)
labels = [ex["label"] for ex in eval_rows_keep]

acc = sum(p == l for p, l in zip(preds, labels)) / len(preds)
majority_baseline = max(labels.count("yes"), labels.count("no")) / len(labels)
tp = sum(p == "yes" and l == "yes" for p, l in zip(preds, labels))
fp = sum(p == "yes" and l == "no" for p, l in zip(preds, labels))
fn = sum(p == "no" and l == "yes" for p, l in zip(preds, labels))
precision = tp / (tp + fp) if (tp + fp) else 0.0
recall = tp / (tp + fn) if (tp + fn) else 0.0
f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

print(f"\n=== RESULT [{TAG}] ===", flush=True)
print(f"Eval-Groesse: {len(preds)}")
print(f"Accuracy: {acc:.1%}  (Baseline 'immer Mehrheitsklasse': {majority_baseline:.1%})")
print(f"Precision (yes): {precision:.1%}  Recall (yes): {recall:.1%}  F1 (yes): {f1:.1%}")

with open(f"/path/to/project/sim_scaling_v2_result_{TAG}.json", "w") as f:
    json.dump({
        "size": args.size, "rep": args.rep, "accuracy": acc,
        "majority_baseline": majority_baseline, "precision": precision,
        "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn,
        "tn": len(preds) - tp - fp - fn,
    }, f, indent=2)
print(f"\n=== DONE [{TAG}] ===", flush=True)
