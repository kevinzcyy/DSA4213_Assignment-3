# utils.py
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
from sklearn.metrics import accuracy_score, f1_score
import random
import torch

LABELS = {0: "negative", 1: "neutral", 2: "positive"}

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_tweeteval(task="sentiment"):
    """
    Loads cardiffnlp/tweet_eval task (sentiment).
    Returns a DatasetDict with train/validation/test splits.
    """
    dataset = load_dataset("cardiffnlp/tweet_eval", task)
    return dataset

def get_tokenizer(model_name="cardiffnlp/twitter-roberta-base-sentiment"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # The Cardiff models sometimes require special token handling; AutoTokenizer is fine here.
    return tokenizer

def tokenize_dataset(dataset, tokenizer, text_column="text", max_length=128):
    def _tokenize(batch):
        return tokenizer(batch[text_column], truncation=True, padding="max_length", max_length=max_length)
    tokenized = dataset.map(_tokenize, batched=True)
    return tokenized

def compute_metrics(pred):
    """
    pred: EvalPrediction with .predictions and .label_ids
    """
    labels = pred.label_ids
    preds = pred.predictions
    if preds.ndim == 2:
        preds = np.argmax(preds, axis=1)
    acc = accuracy_score(labels, preds)
    f1_macro = f1_score(labels, preds, average="macro")
    return {"accuracy": acc, "f1_macro": f1_macro}