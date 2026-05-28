"""Topology-based dataset reduction.

Supports three datasets selectable via --dataset:
  ag_news  — HuggingFace sh0416/ag_news (text classification, 4 classes)
  mnist    — torchvision MNIST (image classification, 10 classes)
  cifar10  — torchvision CIFAR-10 (image classification, 10 classes)

Pipeline:
1) Load dataset -> embeddings (TF-IDF+SVD for text; flattened pixels+SVD for images).
2) Compute H0 persistence via MST merge scales on a subsample.
3) Find connected components at a chosen epsilon scale.
4) Allocate a keep-budget across components proportional to persistence x log-size.
5) Select representatives per component via farthest-point sampling.
6) Write retained indices (+ text for ag_news) to data/<dataset>/pruned/retained_<k>/train.csv.

Install:
    pip install numpy pandas scipy scikit-learn datasets torchvision

Example:
    python scripts/topology_reduction.py --dataset ag_news --keep-fraction 0.10
    python scripts/topology_reduction.py --dataset mnist   --keep-fraction 0.20
    python scripts/topology_reduction.py --dataset cifar10 --keep-fraction 0.10
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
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
    max_component_size: int = 500,
) -> Tuple[np.ndarray, Dict]:
    """
    Reduce X_topo to k points using H0 persistence.

    To avoid an O(n^2) distance matrix on very large datasets, the
    topological scale selection is computed on a subsample of size
    `topo_sample_n`. The final reduction is still chosen from the full
    training set.

    max_component_frac: any component larger than this fraction of n is
    subsampled down to that size before local MST scoring. This prevents
    one dominant cluster from (a) incurring an O(n^2) MST and (b) consuming
    the entire keep budget, which would make TDA equivalent to random sampling.

    Returns:
        selected_indices: indices into X_topo
        info: dictionary of diagnostics
    """
    n = X_topo.shape[0]
    rng = np.random.default_rng(seed)
    max_comp_size = max(2, max_component_size)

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
    # For oversized components, subsample before computing the local MST to
    # keep cost bounded and prevent one giant cluster dominating the budget.
    comp_scores = []
    comp_sizes = []
    for idx in comp_indices:
        comp_sizes.append(int(len(idx)))
        if len(idx) <= 1:
            comp_scores.append(float(eps))
            continue
        score_idx = idx
        if len(idx) > max_comp_size:
            score_idx = rng.choice(idx, size=max_comp_size, replace=False)
        Xc = X_topo[score_idx]
        local_merges = h0_merge_scales(Xc)
        if local_merges.size == 0:
            comp_scores.append(float(eps))
        else:
            p = np.minimum(local_merges, eps)
            comp_scores.append(float(p.mean()))

    comp_scores = np.array(comp_scores, dtype=float)
    comp_sizes = np.array(comp_sizes, dtype=int)

    # Cap sizes used for weighting so oversized components don't consume the
    # entire budget. True sizes are preserved in the info dict for diagnostics.
    capped_sizes = np.minimum(comp_sizes, max_comp_size)
    size_term = np.log1p(capped_sizes)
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

def load_ag_news() -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Load AG News from HuggingFace. Returns (train_df, test_df, modality='text')."""
    ds = load_dataset("sh0416/ag_news")

    def row_to_example(ex: Dict) -> Dict:
        if "title" in ex and "description" in ex:
            text = f"{ex['title']} {ex['description']}"
        elif "text" in ex:
            text = str(ex["text"])
        else:
            parts = [v for k, v in ex.items() if k != "label" and isinstance(v, str)]
            text = " ".join(parts)
        label = ex.get("label", None)
        return {"text": text, "label": int(label) if label is not None else None}

    train_df = pd.DataFrame([row_to_example(ex) for ex in ds["train"]])
    test_df = pd.DataFrame([row_to_example(ex) for ex in ds["test"]])

    if train_df["label"].isna().any() or test_df["label"].isna().any():
        raise ValueError("Dataset must contain a label field.")

    return train_df, test_df, "text"


def load_mnist(data_root: str = "data/mnist/full") -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Load MNIST via torchvision. Returns (train_df, test_df, modality='image').

    DataFrame columns: idx (original position in torchvision dataset), label, pixels (flat float32).
    The idx column is what run_experiment.py uses to subset the torchvision dataset at train time.
    """
    try:
        import torchvision.datasets as tvd
    except ImportError:
        raise ImportError("torchvision is required for MNIST: pip install torchvision")

    train_ds = tvd.MNIST(root=data_root, train=True, download=True)
    test_ds = tvd.MNIST(root=data_root, train=False, download=True)

    def ds_to_df(ds) -> pd.DataFrame:
        pixels = ds.data.numpy().reshape(len(ds), -1).astype(np.float32) / 255.0
        labels = ds.targets.numpy().astype(int)
        return pd.DataFrame({
            "idx": np.arange(len(ds)),
            "label": labels,
            "pixels": list(pixels),
        })

    return ds_to_df(train_ds), ds_to_df(test_ds), "image"


def extract_resnet18_features(images_nhwc: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Extract 512-dim ResNet-18 penultimate-layer features from NHWC uint8 images.

    Images are resized to 224x224 and normalized with ImageNet statistics before
    the forward pass, matching the training distribution of the pretrained weights.
    The final classification head is replaced with an identity so the output is the
    512-dim global-average-pool vector, not class logits.
    """
    import torch
    import torchvision.models as tvm
    import torchvision.transforms as T

    weights = tvm.ResNet18_Weights.IMAGENET1K_V1
    model = tvm.resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()

    transform = T.Compose([
        T.ToPILImage(),
        T.Resize(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    all_features = []
    n = len(images_nhwc)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch = images_nhwc[start : start + batch_size]
            tensors = torch.stack([transform(img) for img in batch])
            all_features.append(model(tensors).numpy())
        print(f"  ResNet-18 features extracted: {n} images → 512-dim")

    return np.concatenate(all_features, axis=0).astype(np.float32)


def load_cifar10(data_root: str = "data/cifar10/full") -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Load CIFAR-10 via torchvision. Returns (train_df, test_df, modality='image').

    The 'pixels' column contains 512-dim ResNet-18 penultimate features (not raw pixels).
    Using pretrained ImageNet features instead of raw pixels gives the TDA stage a
    semantically meaningful metric space — two dogs cluster together regardless of pose
    or color, which raw pixel SVD cannot achieve on 32x32 images.

    The idx column is what run_experiment.py uses to subset the torchvision dataset at train time.
    """
    try:
        import torchvision.datasets as tvd
    except ImportError:
        raise ImportError("torchvision is required for CIFAR-10: pip install torchvision")

    train_ds = tvd.CIFAR10(root=data_root, train=True, download=True)
    test_ds = tvd.CIFAR10(root=data_root, train=False, download=True)

    print("Extracting ResNet-18 features for CIFAR-10 train split...")
    train_features = extract_resnet18_features(train_ds.data)
    print("Extracting ResNet-18 features for CIFAR-10 test split...")
    test_features = extract_resnet18_features(test_ds.data)

    train_df = pd.DataFrame({
        "idx": np.arange(len(train_ds)),
        "label": np.array(train_ds.targets, dtype=int),
        "pixels": list(train_features),
    })
    test_df = pd.DataFrame({
        "idx": np.arange(len(test_ds)),
        "label": np.array(test_ds.targets, dtype=int),
        "pixels": list(test_features),
    })

    return train_df, test_df, "image"


DATASET_LOADERS = {
    "ag_news": load_ag_news,
    "mnist": load_mnist,
    "cifar10": load_cifar10,
}


def load_dataset_by_name(name: str) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Dispatch to the correct loader. Returns (train_df, test_df, modality)."""
    if name not in DATASET_LOADERS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {list(DATASET_LOADERS)}")
    return DATASET_LOADERS[name]()


# -----------------------------
# Embedding helpers
# -----------------------------

def embed_text(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    svd_dim: int,
    max_features: int,
    ngram_range: Tuple[int, int],
    min_df: int,
    seed: int,
) -> Tuple[np.ndarray, object, object]:
    """TF-IDF -> SVD -> L2-normalize. Returns (X_train_topo, X_train_tfidf, X_test_tfidf)."""
    train_texts = train_df["text"].astype(str).tolist()
    test_texts = test_df["text"].astype(str).tolist()

    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        min_df=min_df,
        max_features=max_features,
        stop_words="english",
        lowercase=True,
    )
    X_train_tfidf = vectorizer.fit_transform(train_texts)
    X_test_tfidf = vectorizer.transform(test_texts)

    dim = max(2, min(svd_dim, X_train_tfidf.shape[1] - 1 if X_train_tfidf.shape[1] > 2 else 2))
    svd = TruncatedSVD(n_components=dim, random_state=seed)
    X_train_topo = l2_normalize_rows(svd.fit_transform(X_train_tfidf))
    return X_train_topo, X_train_tfidf, X_test_tfidf


def embed_images(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    svd_dim: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten pixels -> SVD -> L2-normalize. Returns (X_train_topo, X_train_pixels, X_test_pixels)."""
    X_train_pixels = np.stack(train_df["pixels"].values)
    X_test_pixels = np.stack(test_df["pixels"].values)

    dim = max(2, min(svd_dim, X_train_pixels.shape[1] - 1))
    svd = TruncatedSVD(n_components=dim, random_state=seed)
    X_train_topo = l2_normalize_rows(svd.fit_transform(X_train_pixels))
    return X_train_topo, X_train_pixels, X_test_pixels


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
    parser = argparse.ArgumentParser(description="TDA-based dataset pruning.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="ag_news",
        choices=list(DATASET_LOADERS),
        help="Dataset to load and prune (default: ag_news)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV path. Defaults to data/<dataset>/pruned/retained_<keep-fraction>/train.csv",
    )
    parser.add_argument("--keep-fraction", type=float, default=0.1, help="Fraction of training rows to keep")
    parser.add_argument("--seed", type=int, default=42)

    # Representation settings
    parser.add_argument("--max-features", type=int, default=50000, help="(text only) TF-IDF max features")
    parser.add_argument("--ngram-min", type=int, default=1, help="(text only) min n-gram")
    parser.add_argument("--ngram-max", type=int, default=2, help="(text only) max n-gram")
    parser.add_argument("--min-df", type=int, default=2, help="(text only) TF-IDF min document frequency")
    parser.add_argument("--svd-dim", type=int, default=50, help="SVD dimensionality for topology")
    parser.add_argument("--eps-quantile", type=float, default=0.80, help="Quantile of H0 merge scales")
    parser.add_argument("--topo-sample-n", type=int, default=3000, help="Subsample size for topology estimation")
    parser.add_argument("--max-component-size", type=int, default=500, help="Cap component size at this many points before local MST scoring")

    args = parser.parse_args()

    # Resolve output path
    output_path = args.output or os.path.join(
        "data", args.dataset, "pruned", f"retained_{args.keep_fraction}", "train.csv"
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    print(f"=== Loading dataset: {args.dataset} ===")
    train_df, test_df, modality = load_dataset_by_name(args.dataset)
    train_df = train_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    n_train = len(train_df)
    k = max(1, int(round(args.keep_fraction * n_train)))
    print(f"Train size: {n_train} | Keep fraction: {args.keep_fraction} | Target k: {k}")

    # Embed for topology
    if modality == "text":
        X_train_topo, X_train_full, X_test_full = embed_text(
            train_df, test_df,
            svd_dim=args.svd_dim,
            max_features=args.max_features,
            ngram_range=(args.ngram_min, args.ngram_max),
            min_df=args.min_df,
            seed=args.seed,
        )
    else:
        X_train_topo, X_train_full, X_test_full = embed_images(
            train_df, test_df, svd_dim=args.svd_dim, seed=args.seed
        )

    train_labels = train_df["label"].astype(int).tolist()
    test_labels = test_df["label"].astype(int).tolist()

    # TDA pruning
    print("Running homology-based reduction...")
    selected_idx, info = homology_reduction(
        X_topo=X_train_topo,
        k=k,
        eps_quantile=args.eps_quantile,
        topo_sample_n=args.topo_sample_n,
        seed=args.seed,
        max_component_size=args.max_component_size,
    )

    cols = ["text", "label"] if modality == "text" else ["idx", "label"]

    # TDA-pruned CSV
    out_df = train_df[cols].iloc[selected_idx].copy().reset_index(drop=True)
    out_df.to_csv(output_path, index=False)

    # Random baseline CSV — same size, same seed, for direct comparison
    random_idx = rng_from_seed(args.seed).choice(n_train, size=len(selected_idx), replace=False)
    random_path = output_path.replace("train.csv", "train_random.csv")
    random_df = train_df[cols].iloc[random_idx].copy().reset_index(drop=True)
    random_df.to_csv(random_path, index=False)

    # Quick logistic-regression sanity check on raw embeddings
    print("Running quick evaluation (logistic regression on embeddings)...")
    full_metrics = train_eval_classifier(X_train_full, train_labels, X_test_full, test_labels)
    reduced_metrics = train_eval_classifier(
        X_train_full[selected_idx], [train_labels[i] for i in selected_idx],
        X_test_full, test_labels,
    )
    random_metrics = train_eval_classifier(
        X_train_full[random_idx], [train_labels[i] for i in random_idx],
        X_test_full, test_labels,
    )

    print("\n=== Dataset reduction complete ===")
    print(f"Dataset:              {args.dataset}")
    print(f"Train size:           {n_train}")
    print(f"Test size:            {len(test_df)}")
    print(f"Keep fraction:        {args.keep_fraction}")
    print(f"Target k:             {k}")
    print(f"Actual kept:          {len(out_df)}")
    print(f"Chosen epsilon:       {info['epsilon']}")
    print(f"Connected components: {info['n_components']}")
    print(f"Component sizes:      {info['component_sizes']}")
    print(f"Full-data metrics:    {full_metrics}")
    print(f"TDA metrics:          {reduced_metrics}")
    print(f"Random metrics:       {random_metrics}")
    print(f"TDA saved to:         {output_path}")
    print(f"Random saved to:      {random_path}")


if __name__ == "__main__":
    main()
