\# Assignment 3 — Fine-tuning Transformers on TweetEval (Sentiment)



This repo fine-tunes `cardiffnlp/twitter-roberta-base-sentiment` on the TweetEval sentiment task via:

\- Full fine-tuning (update all model params)

\- LoRA (parameter-efficient fine-tuning via `peft`)



\## Requirements

See `requirements.txt`. Tested with Python 3.10 on Google Colab (T4).



\## Install

```bash

python -m venv venv

source venv/bin/activate

pip install -r requirements.txt



