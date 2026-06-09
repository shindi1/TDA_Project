"""
Train a model on a given dataset file and report per-epoch metrics.

Usage:
    python scripts/run_experiment.py \
        --dataset ag_news \
        --data-path data/ag_news/pruned/retained_0.10/train.csv \
        --epochs 5

    python scripts/run_experiment.py \
        --dataset mnist \
        --data-path data/mnist/pruned/retained_0.10/train.csv \
        --epochs 10

Output (stdout):
    epoch,train_loss,train_acc,test_acc,time_s
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

# Ensure project root is on the path so models/ is importable.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

TRAIN_SIZES = {"ag_news": 120_000, "mnist": 60_000, "cifar10": 50_000}


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_loss / total, correct / total


def _eval_epoch(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.size(0)
    return correct / total


def run_ag_news(
    data_path: str,
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Train BaselineTransformer on an AG News text CSV. Returns final metrics."""
    from datasets import load_dataset as hf_load
    from models.transformer import (
        AGNewsDataset,
        BaselineTransformer,
        TextDataset,
        build_vocab,
    )

    torch.manual_seed(seed)
    device = get_device()

    if verbose:
        print("Loading AG News dataset...", flush=True)
    ds = hf_load("sh0416/ag_news")

    vocab = build_vocab(ds["train"])

    df = pd.read_csv(data_path)
    train_ds = TextDataset(df["text"].tolist(), df["label"].tolist(), vocab)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    test_ds = AGNewsDataset(ds["test"], vocab)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = BaselineTransformer(vocab_size=len(vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    if verbose:
        print("epoch,train_loss,train_acc,test_acc,time_s", flush=True)

    history = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = _train_epoch(model, train_loader, optimizer, criterion, device)
        test_acc = _eval_epoch(model, test_loader, device)
        elapsed = time.time() - t0
        row = dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                   test_acc=test_acc, time_s=elapsed)
        history.append(row)
        if verbose:
            print(f"{epoch},{train_loss:.4f},{train_acc:.4f},{test_acc:.4f},{elapsed:.1f}",
                  flush=True)

    return {"history": history, "final_test_acc": history[-1]["test_acc"],
            "n_train": len(df), "total_time_s": sum(r["time_s"] for r in history)}


def run_cnn(
    data_path: str,
    dataset: str,
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Train BaseCNN on MNIST or CIFAR-10 using a torchvision Subset. Returns final metrics."""
    import torchvision
    import torchvision.transforms as T

    from models.cnn import BaseCNN

    torch.manual_seed(seed)
    device = get_device()

    if dataset == "mnist":
        transform = T.Compose([T.ToTensor(), T.Normalize((0.1307,), (0.3081,))])
        full_train = torchvision.datasets.MNIST(
            root="data/mnist/full", train=True, download=True, transform=transform
        )
        test_ds = torchvision.datasets.MNIST(
            root="data/mnist/full", train=False, download=True, transform=transform
        )
        model = BaseCNN(in_channels=1, img_size=28, num_classes=10).to(device)
    elif dataset == "cifar10":
        transform = T.Compose([
            T.ToTensor(),
            T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        full_train = torchvision.datasets.CIFAR10(
            root="data/cifar10/full", train=True, download=True, transform=transform
        )
        test_ds = torchvision.datasets.CIFAR10(
            root="data/cifar10/full", train=False, download=True, transform=transform
        )
        model = BaseCNN(in_channels=3, img_size=32, num_classes=10).to(device)
    else:
        raise ValueError(f"Unknown image dataset: {dataset}")

    df = pd.read_csv(data_path)
    indices = df["idx"].tolist()
    train_loader = DataLoader(Subset(full_train, indices), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    if verbose:
        print("epoch,train_loss,train_acc,test_acc,time_s", flush=True)

    history = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = _train_epoch(model, train_loader, optimizer, criterion, device)
        test_acc = _eval_epoch(model, test_loader, device)
        elapsed = time.time() - t0
        row = dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                   test_acc=test_acc, time_s=elapsed)
        history.append(row)
        if verbose:
            print(f"{epoch},{train_loss:.4f},{train_acc:.4f},{test_acc:.4f},{elapsed:.1f}",
                  flush=True)

    return {"history": history, "final_test_acc": history[-1]["test_acc"],
            "n_train": len(df), "total_time_s": sum(r["time_s"] for r in history)}


def run_experiment(
    dataset: str,
    data_path: str,
    epochs: int | None = None,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Dispatch to the right training function based on dataset."""
    default_epochs = {"ag_news": 5, "mnist": 10, "cifar10": 15}
    epochs = epochs if epochs is not None else default_epochs[dataset]

    if dataset == "ag_news":
        return run_ag_news(data_path, epochs=epochs, batch_size=batch_size,
                           lr=lr, seed=seed, verbose=verbose)
    else:
        return run_cnn(data_path, dataset, epochs=epochs, batch_size=batch_size,
                       lr=lr, seed=seed, verbose=verbose)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["ag_news", "mnist", "cifar10"])
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--epochs", type=int, default=None,
                        help="Training epochs (default: 5 for ag_news, 10 for mnist, 15 for cifar10)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_experiment(
        dataset=args.dataset,
        data_path=args.data_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        verbose=True,
    )


if __name__ == "__main__":
    main()
