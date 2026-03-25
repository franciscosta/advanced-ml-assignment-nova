# Advanced Topics in Machine Learning — Nova SBE (2024/25)

> **Course:** Advanced Topics in Machine Learning | Nova School of Business & Economics
> **Author:** Francisco Costa

---

## Overview

This repository contains an individual assignment from the Advanced Topics in Machine Learning course at Nova SBE. The work covers two distinct problems: a warm-up neural network exercise on real-world economic data, and a comprehensive multimodal deep learning challenge to detect AI-generated fake reviews using images, text, and large language models.

---

## Question 1 — Modelling Trump's Reciprocal Tariff Rates

### Context
Between January and April 2025, the average effective US tariff rate rose from 2.5% to ~27% — the highest level in over a century. This exercise used real US trade data to validate the tariff formula published by the US Trade Representative and build a neural network to model the relationship between trade deficits and tariff rates.

### Key Results
- **R² = 0.8711** — a single-feature neural network explained ~87% of the variance in tariff rates using trade deficit alone
- Validated the official USTR tariff formula against real 2024 US Census Bureau trade data
- Identified the countries with the highest and lowest reciprocal tariff rates under the formula

### Methodology
- Loaded and merged tariff data with US Census Bureau trade statistics (2024)
- Computed trade deficit as `(Imports - Exports) / Exports`
- Analysed correlation between trade deficit and tariff rate
- Built a single hidden-layer PyTorch neural network with an appropriate activation function matching the data distribution
- Evaluated with R² score on test set

---

## Question 2 — Detecting AI-Generated Fake Reviews (Multimodal)

### Context
Online reviews significantly influence consumer decisions, but AI-generated fake reviews are increasingly compromising platform credibility. This question built and compared multiple deep learning architectures to detect AI-generated reviews — using images, text, and LLMs — in a progressively more complex series of experiments.

### Results Summary

| Approach | Architecture | Accuracy | F1-Score |
|----------|-------------|----------|----------|
| Image only (from scratch) | LeNet-5 CNN | 77% | ~0.77 |
| Image only (transfer learning) | VGG-16 zero-shot | 49% | — |
| Image only (transfer learning) | VGG-16 fine-tuned | Strong | — |
| Text only (learned embeddings) | LSTM | 95% | 0.95 |
| Text only (pretrained embeddings) | LSTM + FastText | **98%** | **0.98** |
| Text (transformer) | RoBERTa zero-shot | 49% | 0.33 |
| Text (transformer) | RoBERTa fine-tuned | **99%** | **0.99** |
| Image (transformer) | ViT zero-shot | 51% | 0.51 |
| Image (transformer) | ViT fine-tuned | 90% | 0.90 |
| LLM zero-shot | Gemini 1.5 Flash | 50% | — |
| LLM few-shot | Gemini 1.5 Flash | **90%** | **0.90** |

### Q2.1 — CNN from Scratch (Images)
- Implemented **LeNet-5** architecture from scratch in PyTorch
- Trained for 20 epochs on AI-generated vs authentic review images
- Achieved **77% test accuracy** with balanced precision/recall — no overfitting

### Q2.2 — Transfer Learning with VGG-16 (Images)
- **Zero-shot**: Used pretrained VGG-16 with untrained classification head → 49% accuracy (random guessing)
- **Fine-tuned**: Adapted VGG-16 on the validation set, updating only the classification layers → significant improvement
- Demonstrated that pretrained features require task-specific adaptation to be useful

### Q2.3 — LSTM for Text Detection
- **Approach 1 — Jointly learned embeddings**: Trained word embeddings end-to-end with the LSTM → **95% test accuracy**, F1 = 0.95
- **Approach 2 — Pretrained FastText embeddings**: Used 300-dimensional FastText vectors as fixed embeddings → **98% test accuracy**, F1 = 0.98
- Pretrained embeddings captured richer semantic patterns, delivering a meaningful accuracy boost

### Q2.4 — Transformer Models
- **RoBERTa (text)**:
  - Zero-shot: 49% — model predicted almost all reviews as authentic without fine-tuning
  - Fine-tuned (5 epochs, classifier head only): **99% accuracy**, F1 = 0.99 — best performing model overall
- **ViT — Vision Transformer (images)**:
  - Zero-shot: 51% — no meaningful signal without adaptation
  - Fine-tuned (5 epochs): **90% accuracy**, F1 = 0.90 — strong improvement confirming transformers generalise well with minimal labelled data

### Q2.5 — LLM Detection with Google Gemini 1.5 Flash
- **Zero-shot**: Prompted Gemini directly to classify reviews → 50% accuracy, over-predicted authentic class
- **Few-shot (20 examples)**: Provided 10 authentic + 10 AI-generated examples in the prompt → **90% accuracy**, macro F1 = 0.90
- Demonstrated that few-shot prompting dramatically improves LLM classification without any fine-tuning

### Key Takeaways
- **Fine-tuned transformers (RoBERTa, ViT) outperform all other architectures** when labelled data is available
- **Zero-shot models** — whether CNNs, transformers, or LLMs — consistently perform near random guessing without task-specific adaptation
- **Pretrained word embeddings (FastText) significantly boost LSTM performance** over randomly initialised ones
- **LLMs with few-shot prompting** are a powerful and practical alternative when fine-tuning infrastructure is unavailable

---

## Technologies Used

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/HuggingFace%20Transformers-FFD21E?style=flat&logo=huggingface&logoColor=black)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat)
![Google Gemini](https://img.shields.io/badge/Google%20Gemini-4285F4?style=flat&logo=google&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat&logo=googlecolab&logoColor=white)

---

## Skills Demonstrated

- **Deep Learning from Scratch** — Implementing and training CNN (LeNet-5) and LSTM architectures in PyTorch
- **Transfer Learning** — Fine-tuning pretrained models (VGG-16, RoBERTa, ViT) for downstream classification tasks
- **Natural Language Processing** — Tokenisation, vocabulary building, sequence encoding, word embeddings (FastText)
- **Computer Vision** — Image classification with CNNs and Vision Transformers
- **Multimodal Learning** — Combining image and text modalities for the same classification task and comparing performance
- **LLM Prompting** — Zero-shot and few-shot classification with Google Gemini 1.5 Flash
- **Model Evaluation** — Accuracy, Precision, Recall, F1-Score, R², confusion matrices
- **Real-World Data** — Working with US Census Bureau trade data and a custom AI-generated review dataset

---

## Files

| File | Description |
|------|-------------|
| `2758_Advanced_ML_Assignment1_67754.ipynb` | Full assignment notebook |

---

## Dataset & API Notes

- **Review images and text** — provided through the course (not included in this repo)
- **US trade data** — sourced from the [US Census Bureau](https://www.census.gov/foreign-trade/balance/country.xlsx)
- **FastText embeddings** — [wiki-news-300d-1M](https://fasttext.cc/docs/en/english-vectors.html) (not included — download separately)
- **Gemini API** — key loaded securely via Google Colab's secret manager (`userdata.get`). Never stored in the notebook

---

## How to Run

1. Clone this repository
   ```bash
   git clone https://github.com/franciscosta/advanced-ml-nova.git
   ```
2. Open the notebook in [Google Colab](https://colab.research.google.com/) with a GPU runtime
3. Add the course datasets to your Google Drive under `files_ml_assignment/`
4. For Q2.5, add your Gemini API key to Colab's secret manager under the key `GEMINI_API_KEY`
5. Run all cells in order

---

## Course

Advanced Topics in Machine Learning — Nova School of Business & Economics, 2024/25
