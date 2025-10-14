# eval_compare.py — Full evaluation, CSV summary, bar chart, and training curves

import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments, DataCollatorWithPadding
from peft import PeftModel
from utils import load_tweeteval, tokenize_dataset, compute_metrics, set_seed

# -------------------------------
# 1. Settings
# -------------------------------
MODEL_DIRS = {
    "full": "outputs/full",
    "lora": "outputs/lora"
}

MAX_LENGTH = 128
BATCH_SIZE = 64
SEED = 42

OUTPUT_DIR = "outputs"
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

set_seed(SEED)

# -------------------------------
# 2. Load dataset and tokenizer
# -------------------------------
dataset = load_tweeteval("sentiment")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIRS["full"])
tokenized = tokenize_dataset(dataset, tokenizer, max_length=MAX_LENGTH)

# -------------------------------
# 3. Evaluation functions
# -------------------------------
def load_model(model_dir):
    try:
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    except Exception:
        print(f"Falling back to PeftModel.from_pretrained for {model_dir} ...")
        base_model_name = "cardiffnlp/twitter-roberta-base-sentiment"
        base = AutoModelForSequenceClassification.from_pretrained(base_model_name, num_labels=3)
        model = PeftModel.from_pretrained(base, model_dir)
    return model

def evaluate_model(model_type, model_dir):
    print(f"\nEvaluating {model_type.upper()} model ...")
    model = load_model(model_dir)
    data_collator = DataCollatorWithPadding(tokenizer)
    training_args = TrainingArguments(
        output_dir="tmp_eval",
        per_device_eval_batch_size=BATCH_SIZE,
        do_train=False,
        fp16=False,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        eval_dataset=tokenized["test"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    metrics = trainer.evaluate()
    return metrics

# -------------------------------
# 4. Evaluate both models
# -------------------------------
results = {}
for model_type, model_dir in MODEL_DIRS.items():
    results[model_type] = evaluate_model(model_type, model_dir)

# -------------------------------
# 5. Print side-by-side comparison
# -------------------------------
print("\n=== Test Metrics Comparison ===")
for metric in results["full"]:
    full_val = results["full"][metric]
    lora_val = results["lora"][metric]
    print(f"{metric}: Full = {full_val:.4f}, LoRA = {lora_val:.4f}")

# -------------------------------
# 6. Save summary CSV
# -------------------------------
summary = [
    {
        "Model": "Full Fine-Tuned RoBERTa",
        "Eval Loss": results["full"]["eval_loss"],
        "Accuracy": results["full"]["eval_accuracy"],
        "F1 Macro": results["full"]["eval_f1_macro"]
    },
    {
        "Model": "LoRA Fine-Tuned RoBERTa",
        "Eval Loss": results["lora"]["eval_loss"],
        "Accuracy": results["lora"]["eval_accuracy"],
        "F1 Macro": results["lora"]["eval_f1_macro"]
    }
]

os.makedirs(OUTPUT_DIR, exist_ok=True)
df = pd.DataFrame(summary)
csv_path = os.path.join(OUTPUT_DIR, "summary_results.csv")
df.to_csv(csv_path, index=False)
print(f"\n✅ Summary saved to {csv_path}")

# -------------------------------
# 7. Plot bar chart of final metrics
# -------------------------------
metrics_to_plot = ["Accuracy", "F1 Macro"]
x = df["Model"]
width = 0.25

fig, ax1 = plt.subplots(figsize=(9,5))

# Accuracy and F1 Macro
for i, metric in enumerate(metrics_to_plot):
    ax1.bar([p + i*width for p in range(len(x))], df[metric], width=width, label=metric)

# Annotate bars
for i, metric in enumerate(metrics_to_plot):
    for j, val in enumerate(df[metric]):
        ax1.text(j + i*width, val + 0.01, f"{val:.3f}", ha='center', va='bottom', fontsize=9)

ax1.set_xticks([p + width for p in range(len(x))])
ax1.set_xticklabels(x)
ax1.set_ylim(0, 1)
ax1.set_ylabel("Score (Accuracy / F1 Macro)")

# Eval Loss on secondary y-axis
ax2 = ax1.twinx()
ax2.bar([p + 2*width for p in range(len(x))], df["Eval Loss"], width=width, color='lightgray', label="Eval Loss")
for j, val in enumerate(df["Eval Loss"]):
    ax2.text(j + 2*width, val + 0.01, f"{val:.3f}", ha='center', va='bottom', fontsize=9)
ax2.set_ylabel("Eval Loss")

# Combine legends
handles1, labels1 = ax1.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(handles1 + handles2, labels1 + labels2, loc='upper right')

ax1.set_title("Full vs LoRA TweetEval Sentiment Performance")
plt.tight_layout()

bar_plot_path = os.path.join(PLOT_DIR, "comparison_plot.png")
plt.savefig(bar_plot_path)
print(f"\n✅ Bar plot saved to {bar_plot_path}")
plt.show()

# -------------------------------
# 8. Plot training curves from trainer_state.json
# -------------------------------
def load_trainer_state(model_dir):
    path = os.path.join(model_dir, "trainer_state.json")
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        state = json.load(f)
    return state.get("log_history", [])

def extract_metrics(log_history):
    steps, train_loss = [], []
    eval_steps, eval_loss, eval_acc, eval_f1 = [], [], [], []
    for entry in log_history:
        if "loss" in entry:
            steps.append(entry["step"])
            train_loss.append(entry["loss"])
        elif "eval_loss" in entry:
            eval_steps.append(entry["step"])
            eval_loss.append(entry["eval_loss"])
            eval_acc.append(entry.get("eval_accuracy", None))
            eval_f1.append(entry.get("eval_f1_macro", None))
    return steps, train_loss, eval_steps, eval_loss, eval_acc, eval_f1

def plot_training_curve(metric_name, full_data, lora_data, ylabel, filename, ylimit=None):
    plt.figure(figsize=(9,6))
    if full_data:
        steps, train_loss, eval_steps, eval_loss, eval_acc, eval_f1 = full_data
        if metric_name == "loss":
            plt.plot(steps, train_loss, label="Full - Train Loss", color="blue")
            if eval_loss:
                plt.plot(eval_steps, eval_loss, label="Full - Eval Loss", color="cyan", linestyle="--")
        elif metric_name == "accuracy" and any(eval_acc):
            plt.plot(eval_steps, eval_acc, label="Full - Eval Accuracy", color="blue", marker="o")
        elif metric_name == "f1" and any(eval_f1):
            plt.plot(eval_steps, eval_f1, label="Full - Eval F1", color="blue", marker="s")
    if lora_data:
        steps, train_loss, eval_steps, eval_loss, eval_acc, eval_f1 = lora_data
        if metric_name == "loss":
            plt.plot(steps, train_loss, label="LoRA - Train Loss", color="red")
            if eval_loss:
                plt.plot(eval_steps, eval_loss, label="LoRA - Eval Loss", color="orange", linestyle="--")
        elif metric_name == "accuracy" and any(eval_acc):
            plt.plot(eval_steps, eval_acc, label="LoRA - Eval Accuracy", color="red", marker="o")
        elif metric_name == "f1" and any(eval_f1):
            plt.plot(eval_steps, eval_f1, label="LoRA - Eval F1", color="red", marker="s")
    plt.xlabel("Training Steps")
    plt.ylabel(ylabel)
    plt.title(f"TweetEval RoBERTa Sentiment — {ylabel} Comparison")
    plt.legend()
    plt.grid(True)
    if ylimit:
        plt.ylim(ylimit)
    plt.tight_layout()
    save_path = os.path.join(PLOT_DIR, filename)
    plt.savefig(save_path)
    plt.show()
    print(f"✅ Saved: {save_path}")

full_logs = load_trainer_state(MODEL_DIRS["full"])
lora_logs = load_trainer_state(MODEL_DIRS["lora"])
full_data = extract_metrics(full_logs) if full_logs else None
lora_data = extract_metrics(lora_logs) if lora_logs else None

if full_data or lora_data:
    plot_training_curve("loss", full_data, lora_data, "Loss", "training_eval_loss.png")
    plot_training_curve("accuracy", full_data, lora_data, "Evaluation Accuracy", "eval_accuracy.png", ylimit=(0.7,1.0))
    plot_training_curve("f1", full_data, lora_data, "Evaluation F1-Macro", "eval_f1_macro.png", ylimit=(0.7,1.0))
else:
    print("⚠️ No trainer_state.json found. Skipping training curves.")