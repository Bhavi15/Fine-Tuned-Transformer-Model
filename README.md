<div align="center">

<br />

```
██████╗ ██╗███████╗████████╗██╗██╗      ██████╗ ███████╗██████╗ ████████╗
██╔══██╗██║██╔════╝╚══██╔══╝██║██║     ██╔══██╗██╔════╝██╔══██╗╚══██╔══╝
██║  ██║██║███████╗   ██║   ██║██║     ██████╔╝█████╗  ██████╔╝   ██║
██║  ██║██║╚════██║   ██║   ██║██║     ██╔══██╗██╔══╝  ██╔══██╗   ██║
██████╔╝██║███████║   ██║   ██║███████╗██████╔╝███████╗██║  ██║   ██║
╚═════╝ ╚═╝╚══════╝   ╚═╝   ╚═╝╚══════╝╚═════╝ ╚══════╝╚═╝  ╚═╝   ╚═╝
```

### **DistilBERT Fine-Tuning — Sentiment Classification**

*Production-focused SFT pipeline benchmarking inference cost vs. accuracy trade-offs for deploying transformer models at scale.*

<br />

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![W&B](https://img.shields.io/badge/Weights_&_Biases-Tracking-FFBE00?style=flat-square&logo=weightsandbiases&logoColor=black)
![fp16](https://img.shields.io/badge/fp16-Mixed_Precision-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Accuracy](https://img.shields.io/badge/Accuracy-92.63%25-22c55e?style=flat-square)
![F1](https://img.shields.io/badge/F1_Score-92.77%25-22c55e?style=flat-square)

<br />

</div>

---

## Results

<div align="center">

| Metric | Score |
|:---|:---:|
| ✅ Accuracy | **92.63%** |
| ✅ F1 Score | **92.77%** |
| 📉 vs. TF-IDF baseline | **+6 points** |
| ⚡ Inference cost vs. BERT | **40% of full BERT** |

</div>

> Same task. Significantly cheaper inference. This is the trade-off that matters at production scale.

---

## Motivation

Most fine-tuning walkthroughs optimize for accuracy alone. This project treats **inference cost and latency as first-class metrics** — the constraints that actually govern LLM deployment decisions in high-volume production systems.

DistilBERT's 40% cost reduction over BERT isn't free — it comes with a capability trade-off. This pipeline quantifies exactly where that trade-off lands on a real benchmark, with reproducible experiment tracking via W&B.

---

## Training Pipeline

```
IMDB (50K reviews)
       │
       ▼
Tokenization (DistilBERT tokenizer, max_length=512)
       │
       ▼
DistilBERT (distilbert-base-uncased) + Classification Head
       │
       ├── fp16 Mixed Precision        # halves memory, speeds up training
       ├── Cosine LR Scheduling        # smooth decay, avoids sharp loss spikes
       ├── Gradient Clipping           # stabilizes training on longer sequences
       └── W&B Experiment Tracking     # loss curves, accuracy, hyperparams
       │
       ▼
Evaluation → Accuracy / F1 / Confusion Matrix
```

---

## Key Engineering Choices

**`fp16` Mixed Precision**
Enabled via `torch.cuda.amp`. Halves GPU memory footprint and accelerates matrix ops on Tensor Core hardware with negligible accuracy impact.

**Cosine LR Scheduling**
Avoids the sharp learning rate drops of step decay. Smoother convergence across the 50K training set, especially effective in the later epochs where the model is fine-tuning boundary cases.

**Gradient Clipping**
`max_norm=1.0` applied before each optimizer step. Prevents exploding gradients on longer review sequences without requiring aggressive LR reduction.

**W&B Tracking**
Every run logs loss curves, per-epoch accuracy, F1, and hyperparameter config. Reproducible, diff-able experiment history.

---

## Quick Start

### 1 · Clone & install

```bash
git clone https://github.com/yourusername/distilbert-sentiment.git
cd distilbert-sentiment
pip install -r requirements.txt
```

### 2 · Configure

```bash
# .env or direct export
WANDB_API_KEY=your_wandb_api_key
```

### 3 · Train

```bash
python train.py
```

### 4 · Evaluate

```bash
python evaluate.py --checkpoint checkpoints/best_model
```

---

## Project Structure

```
distilbert-sentiment/
│
├── train.py               # SFT pipeline — tokenize, train, log
├── evaluate.py            # Accuracy, F1, confusion matrix
├── model.py               # DistilBERT + classification head
├── dataset.py             # IMDB loader + tokenization
├── config.py              # Hyperparameters, paths, W&B config
│
├── checkpoints/           # Saved model weights
├── notebooks/             # Exploratory analysis + result plots
└── requirements.txt
```

---

## Stack

```python
"torch"                  # Training loop, fp16 AMP, gradient clipping
"transformers"           # DistilBERT model + tokenizer
"datasets"               # HuggingFace IMDB dataset loader
"wandb"                  # Experiment tracking + hyperparameter logging
"scikit-learn"           # F1, accuracy, confusion matrix
```

---

<div align="center">

*92.63% accuracy. 40% of the cost. That's the production argument.*

<br />

![NLP](https://img.shields.io/badge/NLP-Sentiment_Classification-3b82f6?style=flat-square)
![Efficient](https://img.shields.io/badge/Efficient-Inference_Optimized-f59e0b?style=flat-square)

</div>
