# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Goal

This is a research project investigating whether Topological Data Analysis (TDA) can improve the computational efficiency of language models without significantly sacrificing accuracy. The core idea is to embed language data, construct a simplicial complex (e.g., Vietoris-Rips or Čech) over those embeddings, prune topologically redundant points, and train a downstream model on the pruned representation — then compare it against a baseline trained on the full data.

The **ultimate goal** is to apply this approach to transformer-based models (or similarly capable architectures) that are currently state-of-the-art on NLP tasks. The aim is not to build a toy model, but to demonstrate that TDA-based pruning can meaningfully speed up a strong, production-quality NLP model with minimal accuracy loss.

## Four Research Axes

1. **Encoding strategy** — Determine the best unit of language to embed: subword tokens, full words, or sentences/passages.
2. **Topological representation** — Compare simplicial complex constructions (Vietoris-Rips, Čech, etc.) for which best captures semantic structure while enabling useful pruning.
3. **Model selection** — Identify a realistic model to train given non-LLM compute constraints (e.g., small transformer, LSTM, MLP on embeddings).
4. **Evaluation metrics** — Define metrics to fairly compare a topology-pruned model against a full-data baseline (accuracy, F1, perplexity, inference time, training time, etc.).

## Workflow

```
encode language → build simplicial complex → prune redundant points → train model → evaluate vs. baseline
```

## Development Phases

1. **Notebook phase** (`TDA_Project.ipynb`) — EDA, single runs, and quick model tests. Iterate here until results look promising.
2. **Script phase** (future `tda_grid_search.py`) — Once the notebook approach is validated, convert it into a structured `.py` script with grid search over hyperparameters, designed for submission to remote GPU clusters.

## Git Workflow

- Commit after each major change or logical milestone (e.g., adding a dataset, implementing a new pipeline step, adding a model).
- Use clear, descriptive commit messages that summarize what was done (e.g., "Uploaded Dataset and Added Embedding", "Implemented Vietoris-Rips Pruning Pipeline").

## Key Libraries

- TDA: `giotto-tda`, `ripser`, or `gudhi` for complex construction and persistent homology
- Embeddings: `sentence-transformers`, `gensim`, or HuggingFace `transformers`
- Modeling: `torch`, `scikit-learn`
- Data: `datasets` (HuggingFace) or standard NLP benchmarks
