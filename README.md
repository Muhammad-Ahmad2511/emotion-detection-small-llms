# Emotion Detection in Social Media Text using Small LLMs

A systematic comparison of **zero-shot**, **few-shot**, and **fine-tuning** prompt strategies for multi-class emotion detection using small language models — **Flan-T5-base** and **DistilBERT** — on the GoEmotions dataset.

> NLP Course Project — CS4063 | FAST-NUCES Lahore | May 2026

---

## Overview

Social media text carries rich emotional signals, but most state-of-the-art emotion detection relies on large, computationally expensive models. This project investigates whether **small LLMs (< 500M parameters)** can effectively detect emotions, and how much **prompt engineering** influences their performance.

We evaluate three strategies:
- **Zero-Shot Prompting** — no examples, task description only
- **Few-Shot Prompting** — 6 labeled examples (one per emotion class)
- **Supervised Fine-Tuning** — full task-specific training on ~15,000 samples

---

## Dataset

**GoEmotions** by Google Research — Reddit comments annotated with 27 fine-grained emotion labels.  
We focus on **6 basic emotions** (Ekman's taxonomy): `joy`, `sadness`, `anger`, `fear`, `surprise`, `neutral`.

- Training set: ~15,000 samples (filtered)
- Test set: 545 samples
- Source: [HuggingFace Datasets](https://huggingface.co/datasets/google-research-datasets/go_emotions)

---

## Models

| Model | Parameters | Architecture | Type |
|---|---|---|---|
| Flan-T5-base | ~250M | Encoder-Decoder | Instruction-tuned |
| DistilBERT-base-uncased | ~66M | Encoder-only | Pre-trained / Fine-tuned |

---

## Results

| Model | Strategy | Accuracy | Macro F1 |
|---|---|---|---|
| Flan-T5-base | Zero-Shot | 0.42 | 0.43 |
| Flan-T5-base | Few-Shot | **0.66** | **0.62** |
| DistilBERT | Zero-Shot | 0.47 | 0.41 |
| DistilBERT | Few-Shot | 0.38 | 0.32 |
| DistilBERT | Fine-Tuned | **0.75** | **0.77** |
| Random Baseline | — | 0.167 | — |

### Key Findings
- Few-shot prompting improved Flan-T5-base accuracy by **57% relative** over zero-shot.
- DistilBERT is **prompt-insensitive** due to its encoder-only architecture — prepending examples actually hurts performance.
- Fine-tuned DistilBERT achieves the best results, outperforming the best prompting approach by **14 percentage points**.
- Long prompts (18 examples) degrade Flan-T5 performance **below zero-shot levels**, confirming prompt length as a critical hyperparameter.

---

## Error Analysis Highlights

- **Fear-class bias**: Zero-shot Flan-T5 over-predicts *fear* (recall 0.93, precision 0.25).
- **Sarcasm misclassification**: "Oh great, another Monday" classified as *joy* due to surface-level cues.
- **Emotion confusion**: *Surprise* and *fear* frequently confused; *neutral* hardest for zero-shot models.

---

## Repository Structure

```
emotion-detection-small-llms/
├── src/                    # All implementation code
│   ├── zero_shot.py
│   ├── few_shot.py
│   └── fine_tuning.py
├── report/
│   └── report.tex          # Full LaTeX research report
└── README.md
```

---

## Fine-Tuning Setup (DistilBERT)

| Hyperparameter | Value |
|---|---|
| Learning rate | 1e-5 |
| Batch size | 32 |
| Epochs | 8 |
| Optimizer | AdamW |
| Loss | Class-weighted CrossEntropy |
| Hardware | Google Colab (NVIDIA T4 GPU) |

---

## Tech Stack

`Python` · `PyTorch` · `HuggingFace Transformers` · `Flan-T5` · `DistilBERT` · `Google Colab`

---

## Authors

| Name | Roll No |
|---|---|
| Muhammad Ahmad | 23L-2511 |
| Muhammad Sufyan | 23L-2518 |
| Muhammad Daniyal | 23L-2600 |

FAST National University of Computer & Emerging Sciences, Lahore