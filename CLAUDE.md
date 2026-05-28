# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Goal

This is a research project investigating whether Topological Data Analysis (TDA) can improve the computational efficiency of machine learning models without significantly sacrificing accuracy. The core idea is to embed data, construct a simplicial complex (e.g., Vietoris-Rips or Čech) over those embeddings, prune topologically redundant points, and train a downstream model on the pruned representation — then compare it against a baseline trained on the full data.

The approach is applied across two domains:
- **NLP** — transformer-based text classification (AG News)
- **Image** — CNN-based image classification (MNIST, CIFAR-10)

The **ultimate goal** is to demonstrate that TDA-based pruning can meaningfully speed up strong models with minimal accuracy loss, across different data modalities.

## Repository Structure

```
data/           Dataset stubs and TDA-pruned CSVs
  ag_news/        full/ (HuggingFace) + pruned/retained_<fraction>/{train.csv, train_random.csv}
  mnist/          full/ (torchvision) + pruned/retained_<fraction>/{train.csv, train_random.csv}
  cifar10/        full/ (torchvision) + pruned/retained_<fraction>/{train.csv, train_random.csv}
logs/           Per-run output logs from topology_reduction.py
models/         Model definitions
  transformer.py  BaselineTransformer, build_vocab, AGNewsDataset, TextDataset
  cnn.py          BaseCNN stub (in progress)
notebooks/      Reference notebook (TDA_Project.ipynb) — do not edit directly
scripts/
  topology_reduction.py   TDA pruning pipeline (multi-dataset, with random baseline)
  run_experiment.py       Train a model on a given data file, print metrics (stub)
  generate_results.py     Sweep retained_* folders, output table + plot (stub)
results/        Output from generate_results.py (CSV tables, PNG plots)
Makefile        clean_logs, clean_data, clean targets
```

## Current Setup (NLP — AG News)

- **Dataset:** AG News (4-class topic classification, 120K train / 7.6K test)
- **Encoding:** Pretrained sentence embeddings via `all-MiniLM-L6-v2` (384d, frozen). Used only for TDA pruning decisions — the downstream model trains on raw text independently.
- **Tokenizer:** Word-level, built from training data, `MIN_FREQ=2`, `MAX_LEN=128`. Includes light text cleaning (HTML entity stripping, backslash removal, lowercasing).
- **Baseline model:** `BaselineTransformer` (`models/transformer.py`) — 2-layer transformer encoder, 4 heads, 128d model, 256d FFN, sinusoidal positional encoding, mean pooling, 4-class linear head. Trained from scratch with Adam (lr=1e-3).
- **Pruned datasets available:** `retained_0.05`, `retained_0.10`, `retained_0.20` under `data/ag_news/pruned/`.
- **Baseline results (M2 CPU, 5 epochs, batch size 128):**

| Epoch | Train Loss | Test Acc |
|-------|-----------|----------|
| 1     | 0.3303    | 0.8855   |
| 2     | 0.2863    | 0.9047   |
| 3     | 0.2625    | 0.9091   |
| 4     | 0.2608    | 0.9153   |
| 5     | 0.2702    | 0.9146   |

  **Final test accuracy: 91.46%** — Total training time: 1401s (~280s/epoch on M2 CPU)

## Current Setup (Image — MNIST & CIFAR-10)

- **MNIST:** 60,000 train / 10,000 test, 10-class digit classification. Embedding for TDA: raw 28×28 pixels flattened → TruncatedSVD (50d) → L2-normalize. Pruned datasets at `retained_0.05`, `retained_0.10`, `retained_0.20`.
- **CIFAR-10:** 50,000 train / 10,000 test, 10-class image classification. Embedding for TDA: **frozen ResNet-18 penultimate layer** (512d, ImageNet pretrained) — images resized to 224×224, ImageNet-normalized before forward pass. Then TruncatedSVD (50d) → L2-normalize. Raw pixel SVD was tried first but produced poor topology (38.7% LR baseline vs. 86.97% with ResNet features). Pruned datasets at `retained_0.05`, `retained_0.10`, `retained_0.20`.
- **Output CSV format:** `idx` (original torchvision training index) + `label`. `run_experiment.py` uses these indices to build a torchvision Subset DataLoader — raw images are never stored in the CSV.
- **Important:** The embedding used for TDA pruning decisions is completely separate from what the downstream CNN trains on. The CNN always trains on raw images regardless of which embedding drove the pruning.

### LR Sanity-Check Results (logistic regression on embeddings, not CNN)

**MNIST** (eps_quantile=0.80, 601 components, 500-point component cap):

| Keep fraction | TDA acc | Random acc |
|---|---|---|
| 0.20 | 91.0% | 90.6% |
| 0.10 | 89.9% | 90.1% |
| 0.05 | 88.5% | 88.8% |

**CIFAR-10** (eps_quantile=0.80, 601 components, 500-point component cap, ResNet-18 features):

| Keep fraction | TDA acc | Random acc |
|---|---|---|
| 0.20 | 82.9% | 82.5% |
| 0.10 | 81.6% | 82.7% |
| 0.05 | 81.3% | 81.6% |

## Topology Pipeline Details

`scripts/topology_reduction.py` supports `--dataset ag_news | mnist | cifar10` and writes both a TDA-pruned CSV (`train.csv`) and a size-matched random baseline (`train_random.csv`) to each retention folder.

**Key parameters:**
- `--keep-fraction` — fraction of training data to retain (e.g. 0.10)
- `--eps-quantile` — quantile of H0 MST merge scales used to set ε (default 0.80). Higher → fewer, larger components. At 0.80, both MNIST and CIFAR-10 produce 601 components, which is too fine-grained. At 0.90 MNIST produces 301 components and TDA consistently outperforms random.
- `--topo-sample-n` — subsample size for topology estimation (default 3000). Larger → better topology estimate but O(n²) cost.
- `--max-component-size` — cap on component size for both local MST scoring and budget weighting (default 500). Prevents a single dominant cluster from consuming the entire keep budget. Without this cap, MNIST had one component of ~2,600 points consuming most of the budget, making TDA equivalent to random sampling.
- `--svd-dim` — SVD dimensionality before topology (default 50)

**Known issues / TODO:**
- 601 components at eps_quantile=0.80 is too many for low keep-fractions — budget per component becomes ~5 points, making FPS within components nearly arbitrary. **TODO: re-run CIFAR-10 at eps_quantile=0.90** to see if 301 components produces a consistent TDA > random result as it did for MNIST.
- Component structure is highly imbalanced even after the size cap — true root cause is that the 3,000-point topology subsample over-represents the dominant cluster. Increasing `--topo-sample-n` would help but increases O(n²) cost.
- The local MST re-run on each component was the main speed bottleneck (especially for CIFAR-10). Fixed by capping component size at 500 points for scoring.

## Four Research Axes

1. **Encoding strategy** *(current: sentence embeddings for NLP, ResNet-18 for CIFAR-10, pixel SVD for MNIST)* — Pretrained sentence embeddings via `all-MiniLM-L6-v2` for AG News. Frozen ResNet-18 penultimate layer for CIFAR-10. Alternatives to explore: Word2Vec/GloVe, learned subword embeddings, contrastive features (SimCLR).
2. **Topological representation** — Compare simplicial complex constructions (Vietoris-Rips, Čech, etc.) for which best captures semantic structure while enabling useful pruning. Current implementation uses VR H0 via MST (does not build full simplicial complex — uses MST=H0 equivalence). Ripser or Gudhi would be needed for H1/H2 or alternative complex types.
3. **Model selection** *(current: small custom transformer for NLP; CNN for images)* — Small custom transformer encoder trained from scratch for text. CNN (`models/cnn.py`) for MNIST and CIFAR-10. Alternatives to explore: fine-tuned DistilBERT/BERT-tiny, LSTM, or MLP on frozen embeddings.
4. **Evaluation metrics** — Formalized below. The primary metric is AUC over a k sweep; secondary metrics are available for comparison tables.

### Pruning Fraction (k_r)

For dataset D, clusters C_i (where a cluster = all points connected within a given homology), and pruning parameter k ∈ (0, 1]:

```
k_r = Σ_i floor(k · |C_i|) / |D|
```

- k_r ∈ [0, 1] is the fraction of D **retained** after TDA pruning
- k controls retention: larger k → more data kept
- Each cluster C_i contributes floor(k · |C_i|) retained points, proportional to its size
- As k → 1, k_r → 1 (keep everything); as k → 0, k_r → 0 (keep nothing)

### Primary Metric: AUC over k Sweep

Vary k across a range, compute at each value:
- accuracy_ratio r = acc_tda / acc_baseline (y-axis)
- k_r = fraction of data retained (x-axis)

**Both TDA and random baseline curves should be plotted** — if TDA AUC > random AUC that is the positive result; if comparable, that is also a reportable finding. AG News notebook results showed TDA and random performing comparably, which motivates tuning eps_quantile and component cap.

Plot the curve and compute the area under it. A high AUC means the topology model maintains strong accuracy even at low retention levels.

**Good result thresholds:**
- AUC > 0.85: respectable
- AUC > 0.90: strong
- Curve stays above r = 0.95 down to at least k_r = 0.70 (30% pruned): strong operating regime

### Secondary Metrics (optional, for comparison tables)

- **Harmonic mean:** M = 2 · r · (1 − k_r) / (r + (1 − k_r)) — balances accuracy ratio against pruning fraction (1 − k_r); penalizes if either is poor. Good: M > 0.85.
- **Accuracy cost per unit pruned:** penalty = (acc_baseline − acc_tda) / (1 − k_r) — lower is better; measures accuracy loss per unit of data removed.

## Workflow

```
encode data → build simplicial complex → prune redundant points → train model → evaluate vs. baseline
```

Concretely:
1. `scripts/topology_reduction.py --dataset <name> --keep-fraction <k>` — runs TDA pruning, outputs `data/<dataset>/pruned/retained_<k>/train.csv` and `train_random.csv`
2. `scripts/run_experiment.py` — train a model on a given CSV, print per-epoch metrics (stub)
3. `scripts/generate_results.py` — sweep all retention levels, write `results/metrics_table.csv` + `results/acc_vs_retention.png` (stub)

## Development Phases

1. **Notebook phase** *(complete)* — `notebooks/TDA_Project.ipynb` contains reference runs for AG News baseline, 10% TDA-pruned model, and random-20% comparison. Do not edit; treat as a reference.
2. **Script phase** *(in progress)* — `topology_reduction.py` is fully functional for all three datasets. `run_experiment.py` and `generate_results.py` are stubs. Goal: full k-sweep automation ready for submission to remote GPU clusters.

## Git Workflow

- Commit after each major change or logical milestone (e.g., adding a dataset, implementing a new pipeline step, adding a model).
- Use clear, descriptive commit messages that summarize what was done (e.g., "Uploaded Dataset and Added Embedding", "Implemented Vietoris-Rips Pruning Pipeline").

## Key Libraries

- TDA: `giotto-tda`, `ripser`, or `gudhi` for complex construction and persistent homology. Current implementation uses only `scipy` (MST + connected components) — sufficient for H0 only.
- Embeddings: `sentence-transformers` (AG News TDA), `torchvision.models` ResNet-18 (CIFAR-10 TDA), `gensim` (for Word2Vec/GloVe if exploring alternatives)
- Modeling: `torch`, `scikit-learn`
- Data: `datasets` (HuggingFace for AG News), `torchvision` (MNIST, CIFAR-10), `pandas`
- Core: `numpy`
