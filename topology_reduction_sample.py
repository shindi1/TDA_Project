"""Topology-based dataset reduction for Hugging Face AG News.

This script:
1) Loads a Hugging Face dataset (default: sh0416/ag_news).
2) Builds a text field from the available columns.
3) Embeds text with TF-IDF.
4) Reduces the embedding space with SVD for tractable topology computations.
5) Computes an H0-style persistence score using connected-component merge scales.
6) Splits the training data into connected components at a chosen scale.
7) Allocates a sampling budget across components proportional to persistence.
8) Samples representatives inside each component.
9) Trains a classifier on the reduced train set and evaluates on the untouched test set.

Install:
    pip install numpy pandas scipy scikit-learn datasets

Optional (for later topology visualization):
    pip install matplotlib ripser persim

Example:
    python topology_reduction_sample.py \
        --dataset sh0416/ag_news \
        --output reduced_train.csv \
        --keep-fraction 0.1
"""

from __future__ import annotations

import argparse
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from datasets import load_dataset
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import normalize


# -----------------------------
# Utility functions
# -----------------------------

def rng_from_seed(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    return normalize(X, norm="l2", axis=1)


def farthest_point_sampling(X: np.ndarray, m: int) -> np.ndarray:
    """Return indices of m diverse points by greedy farthest-point sampling."""
    n = X.shape[0]
    if m >= n:
        return np.arange(n, dtype=int)
    if m <= 0:
        return np.array([], dtype=int)

    D = squareform(pdist(X, metric="euclidean"))

    # Start from the point closest to the centroid.
    start = int(np.argmin(D.sum(axis=1)))
    selected = [start]
    min_dist = D[start].copy()

    while len(selected) < m:
        nxt = int(np.argmax(min_dist))
        if nxt in selected:
            remaining = np.setdiff1d(np.arange(n), np.array(selected), assume_unique=False)
            if remaining.size == 0:
                break
            nxt = int(remaining[0])
        selected.append(nxt)
        min_dist = np.minimum(min_dist, D[nxt])

    return np.array(selected, dtype=int)


def allocate_budget(weights: np.ndarray, k: int) -> np.ndarray:
    """Largest-remainder apportionment of integer budget k across weights."""
    weights = np.asarray(weights, dtype=float)
    if weights.size == 0:
        return np.array([], dtype=int)

    total = weights.sum()
    if total <= 0:
        base = np.full(weights.shape, k // len(weights), dtype=int)
        rem = k - base.sum()
        if rem > 0:
            base[:rem] += 1
        return base

    raw = k * weights / total
    base = np.floor(raw).astype(int)
    rem = k - base.sum()
    if rem > 0:
        frac = raw - base
        order = np.argsort(-frac)
        for idx in order[:rem]:
            base[idx] += 1
    return base


# -----------------------------
# H0 persistence via MST merges
# -----------------------------

def h0_merge_scales(X: np.ndarray) -> np.ndarray:
    """Return MST edge weights, which correspond to H0 merge scales."""
    D = squareform(pdist(X, metric="euclidean"))
    mst = minimum_spanning_tree(D).toarray()
    merge_scales = mst[mst > 0]
    return np.sort(merge_scales)


def connected_components_at_scale(X: np.ndarray, eps: float) -> np.ndarray:
    """Build epsilon-neighborhood graph and return connected component labels."""
    D = squareform(pdist(X, metric="euclidean"))
    A = (D <= eps).astype(np.int8)
    np.fill_diagonal(A, 0)
    graph = csr_matrix(A)
    _, labels = connected_components(graph, directed=False, connection="weak")
    return labels


def choose_epsilon_from_merge_scales(merge_scales: np.ndarray, quantile: float) -> float:
    """Choose the connected-component scale from a quantile of H0 merge scales."""
    if merge_scales.size == 0:
        return 0.0
    quantile = float(np.clip(quantile, 0.0, 1.0))
    return float(np.quantile(merge_scales, quantile))


# -----------------------------
# Homology-based reduction
# -----------------------------

def homology_reduction(
    X_topo: np.ndarray,
    k: int,
    eps_quantile: float,
    topo_sample_n: int,
    seed: int,
) -> Tuple[np.ndarray, Dict]:
    """
    Reduce X_topo to k points using H0 persistence.

    To avoid an O(n^2) distance matrix on very large datasets, the
    topological scale selection is computed on a subsample of size
    `topo_sample_n`. The final reduction is still chosen from the full
    training set.

    Returns:
        selected_indices: indices into X_topo
        info: dictionary of diagnostics
    """
    n = X_topo.shape[0]
    rng = np.random.default_rng(seed)

    if k >= n:
        return np.arange(n, dtype=int), {
            "epsilon": None,
            "n_components": 1,
            "component_sizes": [n],
            "component_persistence": [1.0],
            "allocations": [n],
        }

    # Compute topology on a manageable subsample.
    topo_n = min(max(2, topo_sample_n), n)
    topo_idx = rng.choice(n, size=topo_n, replace=False)
    X_topo_small = X_topo[topo_idx]

    # H0 merge scales from MST on the subsample.
    merge_scales = h0_merge_scales(X_topo_small)
    eps = choose_epsilon_from_merge_scales(merge_scales, eps_quantile)

    # Components at chosen scale, computed on the subsample.
    labels_small = connected_components_at_scale(X_topo_small, eps)
    components = np.unique(labels_small)
    comp_indices_small = [np.where(labels_small == c)[0] for c in components]

    # Map subsample components back to original indices.
    comp_indices = [topo_idx[idx] for idx in comp_indices_small]

    # Component score: average truncated merge scale within the component.
    comp_scores = []
    comp_sizes = []
    for idx in comp_indices:
        Xc = X_topo[idx]
        comp_sizes.append(int(len(idx)))
        if len(idx) <= 1:
            comp_scores.append(float(eps))
            continue
        local_merges = h0_merge_scales(Xc)
        if local_merges.size == 0:
            comp_scores.append(float(eps))
        else:
            p = np.minimum(local_merges, eps)
            comp_scores.append(float(p.mean()))

    comp_scores = np.array(comp_scores, dtype=float)
    comp_sizes = np.array(comp_sizes, dtype=int)

    # Optional size stabilization so tiny components are not always starved.
    size_term = np.log1p(comp_sizes)
    weights = comp_scores * size_term

    allocations = allocate_budget(weights, k)

    selected = []
    for idx, m in zip(comp_indices, allocations):
        if m <= 0:
            continue
        local_X = X_topo[idx]
        local_sel = farthest_point_sampling(local_X, m=min(int(m), len(idx)))
        selected.extend(idx[local_sel].tolist())

    selected = np.unique(np.array(selected, dtype=int))

    # If rounding caused us to undershoot k, top up from the remaining points.
    # Use simple random sampling here to avoid another O(n^2) distance matrix.
    if selected.size < k:
        remaining = np.setdiff1d(np.arange(n), selected, assume_unique=False)
        need = k - selected.size
        if remaining.size > 0 and need > 0:
            topup = rng.choice(remaining, size=min(need, remaining.size), replace=False)
            selected = np.unique(np.concatenate([selected, topup]))

    # If overshot due to duplicates, trim deterministically.
    if selected.size > k:
        selected = selected[:k]

    info = {
        "epsilon": float(eps),
        "n_components": int(len(components)),
        "component_sizes": comp_sizes.tolist(),
        "component_persistence": comp_scores.tolist(),
        "allocations": allocations.tolist(),
        "merge_scales": merge_scales,
        "topo_sample_n": int(topo_n),
    }
    return selected, info


# -----------------------------
# Dataset loading
# -----------------------------

def load_ag_news_dataset(dataset_name: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load a Hugging Face dataset and convert to train/test DataFrames."""
    ds = load_dataset(dataset_name)

    def row_to_example(ex: Dict) -> Dict:
        # Prefer title + description if present, otherwise text, otherwise concatenate available string fields.
        if "title" in ex and "description" in ex:
            text = f"{ex['title']} {ex['description']}"
        elif "text" in ex:
            text = str(ex["text"])
        else:
            # Fallback: concatenate all string-like fields except label.
            parts = []
            for key, value in ex.items():
                if key == "label":
                    continue
                if isinstance(value, str):
                    parts.append(value)
            text = " ".join(parts)

        label = ex.get("label", None)
        return {"text": text, "label": int(label) if label is not None else None}

    train_df = pd.DataFrame([row_to_example(ex) for ex in ds["train"]])
    test_df = pd.DataFrame([row_to_example(ex) for ex in ds["test"]])

    if train_df["label"].isna().any() or test_df["label"].isna().any():
        raise ValueError("Dataset must contain a label field for supervised evaluation.")

    return train_df, test_df


# -----------------------------
# Evaluation model
# -----------------------------

def train_eval_classifier(X_train, y_train, X_test, y_test) -> Dict:
    clf = LogisticRegression(
        max_iter=5000,
        n_jobs=-1,
        class_weight="balanced",
        random_state=42,
        solver="lbfgs",
    )
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1_weighted": float(f1_score(y_test, pred, average="weighted")),
    }


# -----------------------------
# Main
# -----------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="sh0416/ag_news", help="Hugging Face dataset name")
    parser.add_argument("--output", type=str, default="reduced_train.csv", help="Output CSV for reduced train set")
    parser.add_argument("--keep-fraction", type=float, default=0.1, help="Fraction of training rows to keep")
    parser.add_argument("--seed", type=int, default=42)

    # Representation settings
    parser.add_argument("--max-features", type=int, default=50000)
    parser.add_argument("--ngram-min", type=int, default=1)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--svd-dim", type=int, default=50)
    parser.add_argument("--eps-quantile", type=float, default=0.80, help="Quantile of H0 merge scales")
    parser.add_argument("--topo-sample-n", type=int, default=3000, help="Number of points used to estimate topology")

    args = parser.parse_args()
    rng = rng_from_seed(args.seed)

    # Load dataset
    train_df, test_df = load_ag_news_dataset(args.dataset)
    train_df = train_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    train_texts = train_df["text"].astype(str).tolist()
    train_labels = train_df["label"].astype(int).tolist()
    test_texts = test_df["text"].astype(str).tolist()
    test_labels = test_df["label"].astype(int).tolist()

    n_train = len(train_df)
    k = max(1, int(round(args.keep_fraction * n_train)))

    # Text -> TF-IDF
    vectorizer = TfidfVectorizer(
        ngram_range=(args.ngram_min, args.ngram_max),
        min_df=args.min_df,
        max_features=args.max_features,
        stop_words="english",
        lowercase=True,
    )
    X_train_tfidf = vectorizer.fit_transform(train_texts)
    X_test_tfidf = vectorizer.transform(test_texts)

    # Reduce dimensionality for topology computation
    svd_dim = max(2, min(args.svd_dim, X_train_tfidf.shape[1] - 1 if X_train_tfidf.shape[1] > 2 else 2))
    svd = TruncatedSVD(n_components=svd_dim, random_state=args.seed)
    X_train_topo = svd.fit_transform(X_train_tfidf)
    X_train_topo = l2_normalize_rows(X_train_topo)

    # Homology-based subset selection on train split
    selected_idx, info = homology_reduction(
        X_topo=X_train_topo,
        k=k,
        eps_quantile=args.eps_quantile,
        topo_sample_n=args.topo_sample_n,
        seed=args.seed,
    )

    reduced_train_df = train_df.iloc[selected_idx].copy().reset_index(drop=True)
    reduced_train_df.to_csv(args.output, index=False)

    # Evaluate full train vs reduced train on the same test set
    full_metrics = train_eval_classifier(X_train_tfidf, train_labels, X_test_tfidf, test_labels)
    reduced_metrics = train_eval_classifier(X_train_tfidf[selected_idx], [train_labels[i] for i in selected_idx], X_test_tfidf, test_labels)

    print("=== Dataset reduction complete ===")
    print(f"Dataset: {args.dataset}")
    print(f"Train size: {n_train}")
    print(f"Test size: {len(test_df)}")
    print(f"Keep fraction: {args.keep_fraction}")
    print(f"Target k: {k}")
    print(f"Actual kept: {len(reduced_train_df)}")
    print(f"Chosen epsilon: {info['epsilon']}")
    print(f"Number of connected components: {info['n_components']}")
    print(f"Component sizes: {info['component_sizes']}")
    print(f"Component persistence scores: {info['component_persistence']}")
    print(f"Component allocations: {info['allocations']}")
    print()
    print("Full-data training metrics:")
    print(full_metrics)
    print("Reduced-data training metrics:")
    print(reduced_metrics)
    print(f"Saved reduced training set to: {args.output}")


if __name__ == "__main__":
    main()
