# ==========================================
# train_lora.py — LoRA Fine-Tuning RoBERTa on TweetEval Sentiment
# ==========================================
from datasets import load_dataset
from transformers import RobertaTokenizerFast, RobertaForSequenceClassification, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import os

# -------------------------------
# 1. Load dataset and tokenizer
# -------------------------------
dataset = load_dataset("tweet_eval", "sentiment")
model_name = "cardiffnlp/twitter-roberta-base-sentiment"
tokenizer = RobertaTokenizerFast.from_pretrained(model_name)

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)

tokenized_datasets = dataset.map(tokenize, batched=True)

# -------------------------------
# 2. Define metrics
# -------------------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")
    return {"accuracy": acc, "f1_macro": f1}

# -------------------------------
# 3. Setup model + LoRA config
# -------------------------------
model = RobertaForSequenceClassification.from_pretrained(model_name, num_labels=3)

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["query", "value"],
    lora_dropout=0.05,
    bias="none",
    task_type="SEQ_CLS",
)
model = get_peft_model(model, lora_config)

training_args = TrainingArguments(
    output_dir="outputs/lora",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-4,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=2,
    weight_decay=0.01,
    logging_dir="logs/lora",
    logging_strategy="epoch",
    load_best_model_at_end=True,
    report_to="none",
)

# -------------------------------
# 4. Trainer setup
# -------------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# -------------------------------
# 5. Train & save
# -------------------------------
trainer.train()
trainer.save_model("outputs/lora")
trainer.evaluate()