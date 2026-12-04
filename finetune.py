import argparse
import json
import random

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from bowman_accuracy import bowman_accuracy, load_preds

MODEL = "Qwen/Qwen3-0.6B"
LABELS = ["entailment", "neutral", "contradiction"]  # SNLI label ids 0, 1, 2

parser = argparse.ArgumentParser()
parser.add_argument("--train_size", type=int, default=100_000)
parser.add_argument("--epochs", type=float, default=1)
parser.add_argument("--batch_size", type=int, default=32)
args = parser.parse_args()

# load SNLI dataset
snli = load_dataset("stanfordnlp/snli")
train = snli["train"].filter(lambda ex: ex["label"] != -1)    # -1 = annotators disagreed
dev = snli["validation"].filter(lambda ex: ex["label"] != -1)
test = snli["test"].filter(lambda ex: ex["label"] != -1)
train = train.shuffle(seed=0).select(range(min(args.train_size, len(train))))
print(f"train {len(train)}  dev {len(dev)}  test {len(test)}")

# load Qwen model
tokenizer = AutoTokenizer.from_pretrained(MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL,
    num_labels=3,
    id2label=dict(enumerate(LABELS)),
    label2id={l: i for i, l in enumerate(LABELS)},
    dtype=torch.float32,
    use_kernels=False,
)
# needed to find the last real token
model.config.pad_token_id = tokenizer.pad_token_id 

# tokenize the dataset for the model
def tokenize(batch):
    texts = [f"Premise: {p}\nHypothesis: {h}\nRelation:"
             for p, h in zip(batch["premise"], batch["hypothesis"])]
    enc = tokenizer(texts, truncation=True, max_length=128)
    enc["labels"] = batch["label"]
    return enc

cols = ["premise", "hypothesis", "label"]
train_tok = train.map(tokenize, batched=True, remove_columns=cols)
dev_tok = dev.map(tokenize, batched=True, remove_columns=cols)
test_tok = test.map(tokenize, batched=True, remove_columns=cols)

# apply LoRA (low rank adaptation)
lora = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    modules_to_save=["score"],  # train the new 3-label head fully
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()

# training the model
def compute_metrics(ev):
    logits, y = ev
    return {"accuracy": float((logits.argmax(-1) == y).mean())}

use_gpu = torch.cuda.is_available()
training_args = TrainingArguments(
    output_dir="out",
    num_train_epochs=args.epochs,
    learning_rate=2e-4,
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size * 2,
    warmup_steps=100,
    lr_scheduler_type="cosine",
    bf16=use_gpu and torch.cuda.is_bf16_supported(),
    fp16=use_gpu and not torch.cuda.is_bf16_supported(),
    logging_steps=50,
    eval_strategy="steps",
    eval_steps=500,
    save_strategy="no",
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tok,
    eval_dataset=dev_tok.select(range(min(1000, len(dev_tok)))),  # quick check during training
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
)
trainer.train()

# compare results with the real labels
results = {"model": MODEL, "method": "LoRA r=16", "train_examples": len(train),
           "gpu": torch.cuda.get_device_name(0) if use_gpu else "cpu"}

dev_out = trainer.predict(dev_tok)
dev_preds = dev_out.predictions.argmax(-1)
results["dev_accuracy"] = float((dev_preds == dev_out.label_ids).mean())

test_out = trainer.predict(test_tok)
results["test_accuracy"] = float((test_out.predictions.argmax(-1) == test_out.label_ids).mean())

# Per-class accuracy on dev (how often each true label is predicted correctly)
results["dev_per_class"] = {
    LABELS[c]: float((dev_preds[dev_out.label_ids == c] == c).mean()) for c in range(3)
}

# Same 300 examples as Task 7: rebuild the sample exactly like llm_nli_eval.py did
full_dev_labels = snli["validation"]["label"]
labeled_rows = [i for i, lab in enumerate(full_dev_labels) if lab != -1]
random.seed(0)
sample_rows = sorted(random.sample(labeled_rows, 300))

# dev_preds[k] is the prediction for original dev row labeled_rows[k]
pred_by_row = {row: int(p) for row, p in zip(labeled_rows, dev_preds)}
results["finetuned_same_300"] = float(np.mean(
    [pred_by_row[r] == full_dev_labels[r] for r in sample_rows]))

bowman = load_preds("6_snli_1.0_dev.csv")
results["bowman_full_dev"], _ = bowman_accuracy(bowman)
results["bowman_same_300"], _ = bowman_accuracy(bowman, sample_rows)  # should be 0.79, same as Task 7

with open("results.json", "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))
