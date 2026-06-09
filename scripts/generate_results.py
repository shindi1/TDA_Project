"""
Sweep over retained_* data folders, train TDA and random models at each retention
level, and output a results table + accuracy-vs-retention plot.

Usage:
    python scripts/generate_results.py \
        --dataset ag_news \
        --baseline-acc 0.9146 \
        --epochs 5 \
        --out-dir results/ag_news

    python scripts/generate_results.py \
        --dataset mnist \
        --baseline-acc 0.982 \
        --out-dir results/mnist

Output:
    <out-dir>/metrics_table.csv   — per-fraction metrics for TDA and random
    <out-dir>/acc_vs_retention.png — accuracy-ratio curve with AUC annotation
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
for _p in (_ROOT, _SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TRAIN_SIZES = {"ag_news": 120_000, "mnist": 60_000, "cifar10": 50_000}


def compute_metrics(test_acc: float, baseline_acc: float, n_kept: int, n_total: int) -> dict:
    k_r = n_kept / n_total
    acc_ratio = test_acc / baseline_acc if baseline_acc > 0 else float("nan")
    pruned = 1.0 - k_r
    harmonic = (2 * acc_ratio * pruned / (acc_ratio + pruned)) if (acc_ratio + pruned) > 0 else 0.0
    penalty = (baseline_acc - test_acc) / pruned if pruned > 0 else 0.0
    return dict(k_r=k_r, test_acc=test_acc, acc_ratio=acc_ratio,
                harmonic_mean=harmonic, penalty=penalty)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["ag_news", "mnist", "cifar10"])
    parser.add_argument(
        "--data-dir", default=None,
        help="Directory containing retained_* subdirs. Defaults to data/<dataset>/pruned",
    )
    parser.add_argument("--baseline-acc", type=float, default=None,
                        help="Accuracy of a model trained on the full dataset. "
                             "If omitted, a baseline run is trained automatically.")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Training epochs per run (uses run_experiment defaults if omitted)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=None,
                        help="Output directory. Defaults to results/<dataset>")
    args = parser.parse_args()

    from run_experiment import run_baseline, run_experiment  # noqa: PLC0415

    data_dir = Path(args.data_dir or os.path.join("data", args.dataset, "pruned"))
    out_dir = Path(args.out_dir or os.path.join("results", args.dataset))
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_acc = args.baseline_acc
    if baseline_acc is None:
        print("\n" + "=" * 60)
        print("No --baseline-acc provided — training baseline on full dataset")
        print("=" * 60)
        baseline_result = run_baseline(
            dataset=args.dataset,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            verbose=True,
        )
        baseline_acc = baseline_result["final_test_acc"]
        print(f"\nBaseline accuracy: {baseline_acc:.4f}")

    n_total = TRAIN_SIZES[args.dataset]

    # Collect all (fraction, tda_csv, random_csv) triples, sorted ascending.
    entries = []
    for folder in sorted(data_dir.glob("retained_*")):
        frac_str = folder.name.replace("retained_", "")
        try:
            frac = float(frac_str)
        except ValueError:
            continue
        tda_csv = folder / "train.csv"
        rand_csv = folder / "train_random.csv"
        if tda_csv.exists():
            entries.append((frac, tda_csv, rand_csv if rand_csv.exists() else None))

    if not entries:
        print(f"No retained_* folders found in {data_dir}")
        return

    rows = []
    for frac, tda_csv, rand_csv in entries:
        n_kept = len(pd.read_csv(tda_csv))

        print(f"\n{'='*60}")
        print(f"Fraction {frac} | TDA ({tda_csv})")
        print(f"{'='*60}")
        tda_result = run_experiment(
            dataset=args.dataset,
            data_path=str(tda_csv),
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            verbose=True,
        )
        tda_acc = tda_result["final_test_acc"]
        tda_time = tda_result["total_time_s"]
        tda_m = compute_metrics(tda_acc, baseline_acc, n_kept, n_total)

        rand_acc, rand_time = float("nan"), float("nan")
        rand_m = {k: float("nan") for k in tda_m}
        if rand_csv is not None:
            n_kept_rand = len(pd.read_csv(rand_csv))
            print(f"\n{'='*60}")
            print(f"Fraction {frac} | Random ({rand_csv})")
            print(f"{'='*60}")
            rand_result = run_experiment(
                dataset=args.dataset,
                data_path=str(rand_csv),
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                verbose=True,
            )
            rand_acc = rand_result["final_test_acc"]
            rand_time = rand_result["total_time_s"]
            rand_m = compute_metrics(rand_acc, baseline_acc, n_kept_rand, n_total)

        rows.append(dict(
            keep_fraction=frac,
            n_kept=n_kept,
            k_r=tda_m["k_r"],
            tda_test_acc=tda_acc,
            tda_acc_ratio=tda_m["acc_ratio"],
            tda_harmonic_mean=tda_m["harmonic_mean"],
            tda_penalty=tda_m["penalty"],
            tda_train_time_s=tda_time,
            random_test_acc=rand_acc,
            random_acc_ratio=rand_m["acc_ratio"],
            random_harmonic_mean=rand_m["harmonic_mean"],
            random_penalty=rand_m["penalty"],
            random_train_time_s=rand_time,
        ))

    table = pd.DataFrame(rows).sort_values("k_r").reset_index(drop=True)
    csv_path = out_dir / "metrics_table.csv"
    table.to_csv(csv_path, index=False)
    print(f"\nMetrics table saved to {csv_path}")
    print(table.to_string(index=False))

    # --- Plot ---
    _plot(table, baseline_acc, out_dir, args.dataset)


def _plot(table: pd.DataFrame, baseline_acc: float, out_dir: Path, dataset: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy.integrate import trapezoid
    except ImportError:
        print("matplotlib/scipy not available — skipping plot")
        return

    k_r = table["k_r"].to_numpy()
    tda_ratio = table["tda_acc_ratio"].to_numpy()
    rand_ratio = table["random_acc_ratio"].to_numpy()

    # Append the baseline point (k_r=1, ratio=1) and sort ascending for correct AUC.
    k_all = np.concatenate([k_r, [1.0]])
    tda_all = np.concatenate([tda_ratio, [1.0]])
    rand_all = np.concatenate([rand_ratio, [1.0]])
    order = np.argsort(k_all)
    k_all, tda_all, rand_all = k_all[order], tda_all[order], rand_all[order]

    tda_auc = float(np.trapz(tda_all, k_all)) if len(k_all) > 1 else float("nan")
    rand_auc = float(np.trapz(rand_all, k_all)) if len(k_all) > 1 else float("nan")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(k_r, tda_ratio, "o-", color="steelblue", label=f"TDA (AUC={tda_auc:.3f})")
    ax.plot(k_r, rand_ratio, "s--", color="darkorange", label=f"Random (AUC={rand_auc:.3f})")
    ax.axhline(1.0, color="gray", linewidth=0.8, linestyle=":")
    ax.axhline(0.95, color="gray", linewidth=0.5, linestyle=":")
    ax.fill_between(k_r, rand_ratio, tda_ratio, alpha=0.12, color="steelblue",
                    label="TDA advantage")

    ax.set_xlabel("Fraction of data retained ($k_r$)", fontsize=12)
    ax.set_ylabel("Accuracy ratio ($r = acc_{TDA} / acc_{baseline}$)", fontsize=12)
    ax.set_title(f"{dataset.upper()} — TDA vs Random pruning\n"
                 f"(baseline acc = {baseline_acc:.4f})", fontsize=12)
    ax.legend(fontsize=10)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(max(0, min(np.nanmin(rand_ratio), np.nanmin(tda_ratio)) - 0.05), 1.05)
    ax.grid(True, alpha=0.3)

    png_path = out_dir / "acc_vs_retention.png"
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {png_path}")
    print(f"TDA AUC: {tda_auc:.4f} | Random AUC: {rand_auc:.4f}")


if __name__ == "__main__":
    main()
