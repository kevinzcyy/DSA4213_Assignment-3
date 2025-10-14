# Fine-tuning Pretrained Transformers on TweetEval Sentiment Classification

This repository contains the implementation for Assignment 3 of DSA4213, comparing full fine-tuning vs. LoRA (Low-Rank Adaptation) for sentiment analysis on Twitter data.

## 📋 Project Overview

This project fine-tunes `cardiffnlp/twitter-roberta-base-sentiment` on the TweetEval sentiment classification task using two different strategies:

1. **Full Fine-tuning**: Updates all 125M model parameters
2. **LoRA Fine-tuning**: Updates only ~2M adapter parameters (98% parameter reduction)

### Key Findings

| Metric | Full Fine-tuning | LoRA Fine-tuning |
|--------|------------------|------------------|
| **Test Accuracy** | 72.10% | 72.40% ✓ |
| **F1 Macro** | 0.7227 | 0.7252 ✓ |
| **Eval Loss** | 0.6586 | 0.6739 |
| **Training Time** | ~35 min | ~23 min (33% faster) ✓ |
| **Model Size** | 499 MB | 9 MB adapters (98% smaller) ✓ |
| **Trainable Params** | 125M | 2M |

**Surprising Result**: LoRA achieves better accuracy despite updating only 1.6% of parameters!

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (tested on Google Colab T4)
- 16GB+ RAM recommended

### Installation

```bash
# Clone the repository
git clone https://github.com/kevinzcyy/DSA4213_Assignment-3.git
cd DSA4213_Assignment-3

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Dataset

The TweetEval dataset will be automatically downloaded from Hugging Face on first run:
```python
from datasets import load_dataset
dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment")
```

**Dataset Statistics:**
- Training samples: 45,615
- Validation samples: 2,000
- Test samples: 12,284
- Classes: 3 (Negative, Neutral, Positive)

---

## 📁 Repository Structure

```
.
├── train_full.py              # Full fine-tuning script
├── train_lora.py              # LoRA fine-tuning script
├── eval_compare.py            # Evaluation and comparison script
├── utils.py                   # Utility functions (data loading, metrics)
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── run_codes_DSA4213_Assignment_3.ipynb  # Google Colab notebook
├── outputs/                   # Output directory (created during training)
│   ├── full/                  # Full model checkpoints
│   ├── lora/                  # LoRA adapter checkpoints
│   ├── plots/                 # Generated plots
│   └── summary_results.csv    # Comparison results
└── logs/                      # Training logs (created during training)
    ├── full/
    └── lora/
```

---

## 🎯 Usage

### Option 1: Run on Google Colab (Recommended)

1. Open `run_codes_DSA4213_Assignment_3.ipynb` in Google Colab
2. Enable GPU: Runtime → Change runtime type → GPU (T4)
3. Run all cells sequentially

### Option 2: Run Locally

#### 1. Train Full Fine-tuning Model

```bash
python train_full.py
```

**Configuration:**
- Learning rate: 2e-5
- Batch size: 16 (train), 32 (eval)
- Epochs: 2
- Max sequence length: 128 tokens
- Estimated time: ~35 minutes on T4 GPU

#### 2. Train LoRA Model

```bash
python train_lora.py
```

**LoRA Configuration:**
- Learning rate: 2e-4 (higher than full fine-tuning)
- Rank (r): 8
- Alpha: 16
- Target modules: query, value (attention layers)
- Dropout: 0.05
- Estimated time: ~23 minutes on T4 GPU

#### 3. Evaluate and Compare

```bash
python eval_compare.py
```

This script will:
- Load both trained models
- Evaluate on test set
- Generate comparison metrics
- Create visualization plots
- Save results to `outputs/summary_results.csv`

**Generated Outputs:**
- `outputs/summary_results.csv`: Detailed metrics comparison
- `outputs/plots/comparison_plot.png`: Bar chart comparing models
- `outputs/plots/training_eval_loss.png`: Training/eval loss curves
- `outputs/plots/eval_accuracy.png`: Accuracy progression
- `outputs/plots/eval_f1_macro.png`: F1-macro score progression

---

### Computational Efficiency

| Metric | Full Fine-tuning | LoRA | Improvement |
|--------|------------------|------|-------------|
| Training Runtime | 2,080 sec (~35 min) | 1,385 sec (~23 min) | 33% faster |
| GPU Memory (Peak) | ~14 GB | ~12 GB | ~14% reduction |
| Storage Required | 499 MB | 9 MB | 98% reduction |
| Trainable Parameters | 125M (100%) | 2M (1.6%) | 98% fewer |

---

## 🔬 Experimental Details

### Hyperparameters

| Parameter | Full Fine-tuning | LoRA Fine-tuning | Rationale |
|-----------|------------------|------------------|-----------|
| Learning Rate | 2e-5 | 2e-4 | Higher LR for LoRA due to smaller parameter space |
| Batch Size | 16 (train), 32 (eval) | 16 (train), 32 (eval) | Balance GPU memory and stability |
| Epochs | 2 | 2 | Sufficient for convergence |
| Max Length | 128 tokens | 128 tokens | Typical tweet length |
| Weight Decay | 0.01 | 0.01 | L2 regularization |
| Warmup Steps | 0 | 0 | Pre-trained model, minimal warmup needed |
| Seed | 42 | 42 | Reproducibility |

### LoRA-Specific Configuration

```python
lora_config = LoraConfig(
    r=8,                          # Rank of decomposition
    lora_alpha=16,                # Scaling factor
    target_modules=["query", "value"],  # Attention matrices
    lora_dropout=0.05,            # Regularization
    bias="none",                  # Don't adapt bias terms
    task_type="SEQ_CLS",          # Sequence classification
)
```

---

## 🛠️ Technical Implementation

### Model Architecture

Base model: `cardiffnlp/twitter-roberta-base-sentiment`
- Pre-trained RoBERTa-base (125M parameters)
- Further pre-trained on 58M English tweets
- Originally fine-tuned on TweetEval

### Key Dependencies

```
transformers==4.44.2    # Hugging Face Transformers
datasets>=2.19.0        # Dataset loading
torch>=2.0.0            # PyTorch backend
peft>=0.10.0            # Parameter-Efficient Fine-Tuning
accelerate>=0.27.0      # Training acceleration
evaluate                # Metrics computation
scikit-learn            # Additional metrics
pandas                  # Data handling
matplotlib              # Visualization
```

---

## 🔄 Reproducibility

All experiments use **seed=42** for reproducibility. To exactly reproduce results:

1. Use the same hardware (Google Colab T4 or equivalent)
2. Use the exact dependency versions in `requirements.txt`
3. Run scripts in order: `train_full.py` → `train_lora.py` → `eval_compare.py`

Expected runtime on T4 GPU:
- Full training: ~35 minutes
- LoRA training: ~23 minutes
- Evaluation: ~3 minutes
- **Total: ~61 minutes**

---

## 📝 Code Quality & Features

### Utilities (`utils.py`)

- `set_seed()`: Ensures reproducibility across random, numpy, torch
- `load_tweeteval()`: Simplified dataset loading
- `tokenize_dataset()`: Batch tokenization with padding
- `compute_metrics()`: Accuracy and F1-macro calculation

### Training Scripts

Both `train_full.py` and `train_lora.py` follow the same structure:
1. Load dataset and tokenizer
2. Define metrics
3. Setup model (with/without LoRA)
4. Configure training arguments
5. Initialize Trainer
6. Train and save model

### Evaluation Script (`eval_compare.py`)

- Loads both models
- Evaluates on test set
- Generates comparison metrics
- Creates visualization plots
- Saves results to CSV

---

## 📚 References

### Papers

- **RoBERTa**: Liu et al., "RoBERTa: A Robustly Optimized BERT Pretraining Approach" (2019)
- **LoRA**: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021)
- **TweetEval**: Barbieri et al., "TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification" (2020)

### Resources

- TweetEval Dataset: [huggingface.co/datasets/cardiffnlp/tweet_eval](https://huggingface.co/datasets/cardiffnlp/tweet_eval)
- Pre-trained Model: [huggingface.co/cardiffnlp/twitter-roberta-base-sentiment](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment)
- Hugging Face PEFT: [github.com/huggingface/peft](https://github.com/huggingface/peft)

---

## 📄 License

This project is created for educational purposes as part of DSA4213 coursework.

---

## 🙏 Acknowledgments

- **Hugging Face** for the Transformers and PEFT libraries
- **Cardiff NLP** for the Twitter-RoBERTa model and TweetEval dataset
- **Google Colab** for providing free GPU resources
- **Course Instructors** for guidance and feedback

---

## ⚙️ Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
```bash
# Reduce batch size in training scripts
per_device_train_batch_size=8  # Instead of 16
per_device_eval_batch_size=16  # Instead of 32
```

**2. Dataset Download Fails**
```bash
# Manually download and specify cache directory
export HF_DATASETS_CACHE="/path/to/cache"
```

**3. Model Loading Issues**
```bash
# Clear Hugging Face cache
rm -rf ~/.cache/huggingface/
```

**4. Import Errors**
```bash
# Reinstall dependencies
pip install --upgrade -r requirements.txt
```