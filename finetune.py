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

# laod Qwen model
tokenizer = AutoTokenizer.from_pretrained(MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL,
    num_labels=3,
    id2label=dict(enumerate(LABELS)),
    label2id={l: i for i, l in enumerate(LABELS)},
    dtype=torch.float32,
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
