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
data/           TDA-pruned CSVs and full dataset downloads
  ag_news/        pruned/retained_<fraction>/{train.csv, train_random.csv}
  mnist/          full/ (torchvision download) + pruned/retained_<fraction>/...
  cifar10/        full/ (torchvision download) + pruned/retained_<fraction>/...
logs/           Per-run logs from topology_reduction_new.py and generate_results.py
models/         Model definitions
  transformer.py  BaselineTransformer, build_vocab, AGNewsDataset, TextDataset
  cnn.py          BaseCNN (flexible in_channels/img_size — supports MNIST and CIFAR-10)
notebooks/      Reference notebook (TDA_Project.ipynb) — do not edit directly
scripts/
  topology_reduction_new.py  Active TDA pruning pipeline (birth-guided epsilon selection)
  topology_reduction.py      Old pipeline (fixed quantile epsilon) — kept for reference
  run_experiment.py          Train a model on a given CSV; print per-epoch metrics
  generate_results.py        Sweep retained_* folders; write metrics_table.csv + plot
results/        Output from generate_results.py
  ag_news/        metrics_table.csv, acc_vs_retention.png
  mnist/          metrics_table.csv, acc_vs_retention.png
  cifar10/        metrics_table.csv, acc_vs_retention.png
Makefile        clean_logs, clean_data, clean targets
```

## Current Setup (NLP — AG News)

- **Dataset:** AG News (4-class topic classification, 120K train / 7.6K test). Loaded from HuggingFace `sh0416/ag_news` — fields are `title` + `description`, concatenated to form `text`.
- **TDA embedding:** TF-IDF (50K features, 1–2-grams) → TruncatedSVD (50d) → L2-normalize. Used only for pruning decisions.
- **Tokenizer:** Word-level, built from full HF train split, `MIN_FREQ=2`, `MAX_LEN=128`. Includes light text cleaning (HTML entity stripping, backslash removal, lowercasing).
- **Downstream model:** `BaselineTransformer` (`models/transformer.py`) — 2-layer transformer encoder, 4 heads, 128d model, 256d FFN, sinusoidal positional encoding, mean pooling, 4-class linear head. Trained from scratch with Adam (lr=1e-3).
- **Pruned datasets:** `retained_0.05` (6K), `retained_0.10` (12K), `retained_0.20` (24K) under `data/ag_news/pruned/`. CSV format: `text, label` columns (0-indexed labels).
- **MPS note:** `run_experiment.py` sets `PYTORCH_ENABLE_MPS_FALLBACK=1` automatically — required because the transformer's padding-mask op (`aten::_nested_tensor_from_mask_left_aligned`) is not yet implemented on Apple Silicon MPS.

### AG News Baseline Results (M2 CPU, 5 epochs, batch size 128)

| Epoch | Train Loss | Test Acc |
|-------|-----------|----------|
| 1     | 0.3303    | 0.8855   |
| 2     | 0.2863    | 0.9047   |
| 3     | 0.2625    | 0.9091   |
| 4     | 0.2608    | 0.9153   |
| 5     | 0.2702    | 0.9146   |

**Final test accuracy: 91.46%** — Total training time: 1401s (~280s/epoch on M2 CPU)

### AG News Sweep Results (CNN transformer, 5 epochs)

| Fraction | TDA acc | Random acc | TDA ratio | Random ratio |
|----------|---------|------------|-----------|--------------|
| 0.05 | 64.2% | 64.0% | 0.701 | 0.700 |
| 0.10 | 67.2% | 67.1% | 0.735 | 0.734 |
| 0.20 | 68.5% | 69.0% | 0.749 | 0.754 |

**TDA AUC: 0.810 | Random AUC: 0.812** — effectively tied. Large accuracy drop vs. baseline is expected when training from scratch on 5–20% of data for only 5 epochs. Consistent with notebook findings.

## Current Setup (Image — MNIST & CIFAR-10)

- **MNIST:** 60,000 train / 10,000 test, 10-class digit classification. TDA embedding: raw 28×28 pixels flattened → TruncatedSVD (50d) → L2-normalize. Downstream model: `BaseCNN(in_channels=1, img_size=28)`.
- **CIFAR-10:** 50,000 train / 10,000 test, 10-class image classification. TDA embedding: **frozen ResNet-18 penultimate layer** (512d, ImageNet pretrained) → TruncatedSVD (50d) → L2-normalize. Raw pixel SVD was tried first but produced poor topology. Downstream model: `BaseCNN(in_channels=3, img_size=32)`.
- **Output CSV format:** `idx` (original torchvision training index) + `label`. `run_experiment.py` builds a `torch.utils.data.Subset` from these indices — raw images are never stored in the CSV.
- **Important:** The TDA embedding drives pruning decisions only. The CNN always trains on raw images via torchvision, regardless of which embedding was used for pruning.

### MNIST Sweep Results (BaseCNN, 10 epochs, baseline 99.07%)

| Fraction | TDA acc | Random acc | TDA ratio | Random ratio |
|----------|---------|------------|-----------|--------------|
| 0.05 | 96.40% | 95.94% | 0.973 | 0.968 |
| 0.10 | 97.48% | 97.77% | 0.984 | 0.987 |
| 0.20 | 98.14% | 98.43% | 0.991 | 0.994 |

**TDA AUC: 0.944 | Random AUC: 0.945** — both well above the 0.85 threshold. Effectively tied; both methods retain accuracy extremely well even at 5% data. MNIST may be too easy to differentiate the two approaches.

### CIFAR-10 Sweep Results (BaseCNN, 15 epochs, baseline 69.92%)

| Fraction | TDA acc | Random acc | TDA ratio | Random ratio |
|----------|---------|------------|-----------|--------------|
| 0.05 | 49.35% | 48.76% | 0.706 | 0.697 |
| 0.10 | 52.32% | 53.75% | 0.748 | 0.769 |
| 0.20 | 60.11% | 58.30% | 0.860 | 0.834 |

**TDA AUC: 0.861 | Random AUC: 0.850** — strongest positive finding. TDA leads at 0.05 and 0.20; TDA AUC clears the 0.85 "respectable" threshold while random does not. ResNet-18 features produce topology that generalises better than pixel SVD (MNIST) or TF-IDF (AG News).

## Topology Pipeline Details

**Active script:** `scripts/topology_reduction_new.py`

Supports `--dataset ag_news | mnist | cifar10` and writes both `train.csv` (TDA-pruned) and `train_random.csv` (size-matched random baseline) to each retention folder.

**Key innovation over old pipeline:** Birth-guided epsilon selection. Instead of using a fixed quantile of H0 merge scales, the script generates candidate epsilons from the merge-scale spectrum and selects the one that maximises logistic regression validation accuracy on an internal held-out split.

**Key parameters:**
- `--keep-fraction` — fraction of training data to retain (e.g. 0.10)
- `--eps-quantile` — fallback quantile if validation-guided selection fails (default 0.80)
- `--candidate-eps` — number of epsilon candidates sampled from merge scales (default 11)
- `--val-fraction` — internal validation split fraction for epsilon tuning (default 0.20)
- `--epsilon-smooth-window` — moving-average window for smoothing validation scores (default 3)
- `--topo-sample-n` — subsample size for topology estimation (default 3000). O(n²) cost.
- `--max-component-size` — cap on component size for scoring and budget weighting (default 500). Prevents a single dominant cluster from consuming the entire keep budget.
- `--svd-dim` — SVD dimensionality before topology (default 50)

**LR sanity-check results from new pipeline (logistic regression on embeddings):**

AG News (301 components at retained_0.20):

| Keep fraction | TDA acc | Random acc |
|---|---|---|
| 0.20 | 90.7% | 90.4% |
| 0.10 | 89.7% | 89.5% |
| 0.05 | 88.8% | 88.5% |

CIFAR-10 (ResNet-18 features, eps chosen via validation):

| Keep fraction | TDA acc | Random acc |
|---|---|---|
| 0.20 | 82.9% | 82.5% |
| 0.10 | 81.6% | 82.7% |
| 0.05 | 81.3% | 81.6% |

## Four Research Axes

1. **Encoding strategy** *(current: TF-IDF+SVD for NLP, ResNet-18 for CIFAR-10, pixel SVD for MNIST)* — Alternatives to explore: sentence embeddings (`all-MiniLM-L6-v2`) for AG News TDA, Word2Vec/GloVe, contrastive features (SimCLR).
2. **Topological representation** — Current implementation uses VR H0 via MST (MST = H0 equivalence). Does not build a full simplicial complex. Ripser or Gudhi would be needed for H1/H2 features or alternative complex types (Čech, alpha).
3. **Model selection** *(current: small custom transformer for NLP; BaseCNN for images)* — Alternatives to explore: fine-tuned DistilBERT/BERT-tiny, LSTM, MLP on frozen embeddings for text; deeper CNN or ResNet for images.
4. **Evaluation metrics** — Formalised below. Primary metric is AUC over a k sweep; secondary metrics in the results CSV.

### Pruning Fraction (k_r)

For dataset D, clusters C_i, and pruning parameter k ∈ (0, 1]:

```
k_r = Σ_i floor(k · |C_i|) / |D|
```

In practice, `k_r` is computed as `len(train.csv) / total_train_size`.

### Primary Metric: AUC over k Sweep

- x-axis: k_r (fraction retained)
- y-axis: acc_ratio r = acc_tda / acc_baseline

AUC is computed by sorting k_r ascending, appending the anchor point (k_r=1, r=1), and integrating with `np.trapz`. TDA AUC > Random AUC is the positive result.

**Good result thresholds:**
- AUC > 0.85: respectable
- AUC > 0.90: strong

### Secondary Metrics

- **Harmonic mean:** M = 2 · r · (1 − k_r) / (r + (1 − k_r)) — balances accuracy ratio against pruning fraction.
- **Accuracy cost per unit pruned:** penalty = (acc_baseline − acc_tda) / (1 − k_r) — lower is better.

## Run Commands

**Topology pruning (new pipeline):**
```bash
python scripts/topology_reduction_new.py --dataset ag_news  --keep-fraction 0.10
python scripts/topology_reduction_new.py --dataset mnist    --keep-fraction 0.10
python scripts/topology_reduction_new.py --dataset cifar10  --keep-fraction 0.10
```

**Single experiment:**
```bash
python scripts/run_experiment.py --dataset ag_news  --data-path data/ag_news/pruned/retained_0.1/train.csv  --epochs 5
python scripts/run_experiment.py --dataset mnist    --data-path data/mnist/pruned/retained_0.1/train.csv    --epochs 10
python scripts/run_experiment.py --dataset cifar10  --data-path data/cifar10/pruned/retained_0.1/train.csv  --epochs 15
```

**Full sweep (trains baseline automatically if --baseline-acc is omitted):**
```bash
python scripts/generate_results.py --dataset ag_news  --baseline-acc 0.9146 --epochs 5  --out-dir results/ag_news
python scripts/generate_results.py --dataset mnist    --epochs 10 --out-dir results/mnist
python scripts/generate_results.py --dataset cifar10  --epochs 15 --out-dir results/cifar10
```

## Development Phases

1. **Notebook phase** *(complete)* — `notebooks/TDA_Project.ipynb` contains reference runs for AG News baseline, 10% TDA-pruned model, and random-20% comparison. Do not edit; treat as a reference.
2. **Script phase** *(complete for local runs)* — `topology_reduction_new.py`, `run_experiment.py`, and `generate_results.py` are all fully implemented. All three datasets have been swept locally on M2 CPU. Results are in `results/`.
3. **GPU phase** *(next)* — re-run sweeps on school GPU cluster for more epochs, larger models, and additional retention fractions. Scripts are ready; no code changes needed.

## Git Workflow

- Commit after each major change or logical milestone.
- Use clear, descriptive commit messages that summarize what was done.

## Key Libraries

- TDA: current implementation uses only `scipy` (MST + connected components) — sufficient for H0 only. `ripser` or `gudhi` would be needed for H1/H2.
- Embeddings: `torchvision.models` ResNet-18 (CIFAR-10 TDA), `sklearn` TF-IDF+SVD (AG News TDA), pixel SVD (MNIST TDA)
- Modeling: `torch`, `torchvision`, `scikit-learn`
- Data: `datasets` (HuggingFace for AG News), `torchvision` (MNIST, CIFAR-10), `pandas`
- Core: `numpy`, `scipy`, `matplotlib`
