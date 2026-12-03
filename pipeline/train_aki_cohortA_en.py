"""
Cohort A with English input in the TabLLM style of Cohort B (build_cohortA_text_en.py -> cohortA_text_en.csv).
  --input struct  20 structured admission variables only (main analysis)
  --input note    free-text German admission note + the same English sentence (exploratory analysis)
Identical to train_aki_cohortA_v2.py except: (a) input text and question as in Cohort B, (b) MAX_LEN 768 so that
no admission note is truncated, (c) no checkpoint selection (load_best_model_at_end=False; final adapter after
three epochs), (d) output names aki_cohortA_en_{input}_* / cohortA_en_{input}_result_*.

Cohort A (single-centre hospital cohort), updated data set with 300 patients
(AKI_RTS_Prediktion_Data 5.xlsx). Identical method to train_aki_tinyllama.py /
train_aki_qwen.py / train_aki_smollm2.py, with two differences:
  1. Input text rebuilt so that ALL template values come from the patient's own row
     (in AKI_RTS_Prediktion_Data_200.xlsx the template values from weight onwards
     were taken from the next row; see build of AKI_RTS_Prediktion_Data_300_textfixed.xlsx).
  2. Model and oversampling factor are command-line options; results are saved as JSON.

Usage:
    python train_aki_cohortA_v2.py --model tinyllama --oversample 1
    python train_aki_cohortA_v2.py --model tinyllama --oversample 5
    python train_aki_cohortA_v2.py --model qwen      --oversample 5
    python train_aki_cohortA_v2.py --model smollm2   --oversample 5

Original notes (train_aki_tinyllama.py):
AKI-Vorhersage per LoRA-Finetuning von TinyLlama-1.1B, Causal-LM-Stil.

Gegenüber der Vorversion behoben:
  - Label wird jetzt tatsächlich in den Trainingstext geschrieben (vorher lernte
    das Modell nur, die Eingabe nachzuplappern, nie "yes"/"no").
  - Loss wird per Masking nur auf der Antwort berechnet, nicht auf dem Prompt.
  - .map()-Funktion iteriert korrekt über Beispiele (der alte `for ex in batch`-Code
    hätte bei batched=True über die Dict-Keys iteriert, nicht über Zeilen).
  - Stratifizierter Train/Eval-Split (bei nur ~10% positiven Fällen ist ein simpler
    80/20-Schnitt sonst ein Risiko für ein Eval-Set fast ohne "yes"-Fälle).
  - AKI_KDIGO ist numerisch (0.0/1.0) in dieser Datei, nicht "AKI" als Text.
  - Tokenizer wird über den Trainer mitgespeichert (processing_class=).
"""

import argparse
import json
import random

import pandas as pd
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    TrainingArguments, Trainer,
)
from peft import LoraConfig, get_peft_model, PeftModel

MODELS = {"tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "qwen": "Qwen/Qwen2.5-1.5B-Instruct",
          "smollm2": "HuggingFaceTB/SmolLM2-1.7B-Instruct"}
parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=MODELS, required=True)
parser.add_argument("--oversample", type=int, default=5)
parser.add_argument("--input", choices=["struct", "note"], required=True)
parser.add_argument("--micro-batch", type=int, default=2,
                    help="per-device batch; gradient accumulation is set so that the effective batch stays 16 "
                         "(1 for Qwen2.5 with the admission note: GPU memory)")
args = parser.parse_args()
DATA_PATH = "/path/to/project/AKI_RTS_Prediktion_Data_300_textfixed.xlsx"
TEXT_PATH = "/path/to/project/cohortA_text_en.csv"
TEXT_COL = f"text_{args.input}"
OUTPUT_DIR = f"./aki_cohortA_en_{args.input}_{args.model}_os{args.oversample}"
BASE_MODEL = MODELS[args.model]
MAX_LEN = 768
IGNORE_INDEX = -100  # PyTorch-Konvention: an diesen Positionen wird kein Loss berechnet

PROMPT_TEMPLATE = (                 # identical to Cohort B (train_aki_reprodicu_full.py)
    "{text}\n\nDoes this patient develop acute kidney injury during this "
    "hospitalization? Yes or no?\nAnswer: "
)

# ---------------------------------------------------------------------------
# 1. DATEN LADEN + LABEL NORMALISIEREN
# ---------------------------------------------------------------------------
df = pd.read_excel(DATA_PATH)
_txt = pd.read_csv(TEXT_PATH, dtype={"id": str}).set_index("id")[TEXT_COL]


def normalize_aki(x) -> str | None:
    """Deckt sowohl numerische Codierung (0/1, 0.0/1.0, KDIGO-Stadium) als auch
    Text ('ja'/'nein') ab. Gibt None zurueck, wenn der Wert nicht interpretierbar ist."""
    if pd.isna(x):
        return None
    try:
        return "yes" if float(x) > 0 else "no"
    except (TypeError, ValueError):
        s = str(x).strip().lower()
        if s in ("ja", "yes", "y", "true"):
            return "yes"
        if s in ("nein", "no", "n", "false"):
            return "no"
        return None


rows = []
for _, row in df.iterrows():
    label = normalize_aki(row["AKI_KDIGO"])
    text = _txt.get(str(row["id"])) if not pd.isna(row["Text"]) else None
    if pd.isna(text) or label is None:
        continue
    rows.append({"text": str(text), "label": label, "id": row["id"]})

n_yes = sum(r["label"] == "yes" for r in rows)
print(f"Gesamt nutzbare Zeilen: {len(rows)}  (davon 'yes': {n_yes}, "
      f"{n_yes / len(rows):.1%})")

# Stratifizierter Split: erhaelt das yes/no-Verhaeltnis in Train UND Eval,
# wichtig bei stark unbalancierten Klassen (~10% positiv hier).
train_rows, eval_rows_keep = train_test_split(
    rows, test_size=0.2, stratify=[r["label"] for r in rows], random_state=42,
)
print(f"Train: {len(train_rows)}, Eval: {len(eval_rows_keep)}")

# Oversampling der Minderheitsklasse ("yes") NUR im Trainingsset. Das Eval-Set
# bleibt unveraendert (sonst waeren die Metriken verzerrt/nicht mehr vergleichbar).
# Grund: bei ~10% Praevalenz und nur 33 Gradientenschritten total lernte das Modell
# zuvor die triviale "immer no"-Loesung (0% Recall auf "yes"). 5x-Duplikation der
# ~14 "yes"-Trainingsfaelle bringt das Verhaeltnis auf ~1:2 statt ~1:9.
OVERSAMPLE_FACTOR = args.oversample
yes_train = [r for r in train_rows if r["label"] == "yes"]
train_rows = train_rows + yes_train * (OVERSAMPLE_FACTOR - 1)
random.Random(42).shuffle(train_rows)
n_yes_train = sum(r["label"] == "yes" for r in train_rows)
print(f"Nach Oversampling: Train={len(train_rows)} (davon 'yes': {n_yes_train}, "
      f"{n_yes_train / len(train_rows):.1%})")

# ---------------------------------------------------------------------------
# 2. TOKENIZER
# ---------------------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token


def tokenize_example(ex: dict) -> dict:
    """Baut input_ids = prompt_tokens + answer_tokens, aber labels maskiert
    die prompt_tokens mit IGNORE_INDEX. So lernt das Modell nur, nach
    'Answer: ' das richtige 'yes'/'no' + EOS vorherzusagen."""
    prompt = PROMPT_TEMPLATE.format(text=ex["text"])
    answer = f"{ex['label']}{tokenizer.eos_token}"

    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]

    input_ids = prompt_ids + answer_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + answer_ids

    # Falls zu lang: von links kuerzen (Prompt-Anfang), Antwort bleibt immer erhalten.
    if len(input_ids) > MAX_LEN:
        overflow = len(input_ids) - MAX_LEN
        input_ids = input_ids[overflow:]
        labels = labels[overflow:]

    return {"input_ids": input_ids, "labels": labels}


# batched=False (Standard) -> tokenize_example bekommt ein einzelnes Beispiel-Dict,
# kein Dict-von-Listen. Das umgeht den frueheren `for ex in batch`-Bug komplett.
_strip = lambda rs: [{"text": r["text"], "label": r["label"]} for r in rs]
train_dataset = Dataset.from_list(_strip(train_rows)).map(
    tokenize_example, remove_columns=["text", "label"]
)
eval_dataset = Dataset.from_list(_strip(eval_rows_keep)).map(
    tokenize_example, remove_columns=["text", "label"]
)


class PromptMaskingCollator:
    """Padded input_ids mit pad_token_id, labels mit IGNORE_INDEX, und baut
    attention_mask aus der echten Sequenzlaenge (nicht aus einem Vergleich mit
    pad_token_id, da pad_token_id hier == eos_token_id ist und ein echtes EOS
    am Antwortende sonst faelschlich mitmaskiert wuerde)."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict:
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

# ---------------------------------------------------------------------------
# 3. MODELL + LoRA
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# 4. TRAINING
# ---------------------------------------------------------------------------
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=args.micro_batch,
    per_device_eval_batch_size=2,   # as in train_aki_qwen.py (avoids CUDA OOM with Qwen's large vocabulary)
    gradient_accumulation_steps=16 // args.micro_batch,
    num_train_epochs=3,
    learning_rate=3e-4,
    fp16=True,
    logging_steps=5,
    eval_strategy="steps",
    eval_steps=20,
    save_steps=40,
    load_best_model_at_end=False,   # final adapter after 3 epochs (no checkpoint selection on the evaluation set)
    warmup_steps=5,
    save_total_limit=2,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
    processing_class=tokenizer,  # sorgt dafuer, dass der Tokenizer mitgespeichert wird
)

trainer.train()
trainer.save_model(OUTPUT_DIR)

# ---------------------------------------------------------------------------
# 5. EVALUATION AUF DEM HELD-OUT SET
# ---------------------------------------------------------------------------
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


preds = [predict_aki(ex["text"]) for ex in eval_rows_keep]
labels = [ex["label"] for ex in eval_rows_keep]

acc = sum(p == l for p, l in zip(preds, labels)) / len(preds)
majority_baseline = max(labels.count("yes"), labels.count("no")) / len(labels)

tp = sum(p == "yes" and l == "yes" for p, l in zip(preds, labels))
fp = sum(p == "yes" and l == "no" for p, l in zip(preds, labels))
fn = sum(p == "no" and l == "yes" for p, l in zip(preds, labels))
precision = tp / (tp + fp) if (tp + fp) else 0.0
recall = tp / (tp + fn) if (tp + fn) else 0.0
f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

print(f"\nEval-Groesse: {len(preds)}")
print(f"Accuracy: {acc:.1%}  (Baseline 'immer Mehrheitsklasse': {majority_baseline:.1%})")
print(f"Precision (yes): {precision:.1%}  Recall (yes): {recall:.1%}  F1 (yes): {f1:.1%}")
print("Samples:", [f"{p}/{l}" for p, l in zip(preds[:8], labels[:8])])

ct = pd.crosstab(
    pd.Series(labels, name="Actual"), pd.Series(preds, name="Predicted"),
    dropna=False,
)
print("\nConfusion matrix:")
print(ct)

tn = sum(p == "no" and l == "no" for p, l in zip(preds, labels))
with open(f"/path/to/project/cohortA_en_{args.input}_result_{args.model}_os{args.oversample}.json", "w") as f:
    json.dump({"model": args.model, "oversample": args.oversample, "n_eval": len(preds),
               "accuracy": acc, "majority_baseline": majority_baseline, "precision": precision, "recall": recall,
               "f1": f1, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
               "predictions": [{"id": str(r["id"]), "label": l, "pred": p} for r, l, p in zip(eval_rows_keep, labels, preds)]},
              f, indent=2)
print("Saved", f"/path/to/project/cohortA_en_{args.input}_result_{args.model}_os{args.oversample}.json")
