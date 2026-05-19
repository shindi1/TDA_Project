"""
Sweep over retained_* data folders, run experiments at each retention level,
and output a results table + accuracy-vs-retention plot.

Usage:
    python scripts/generate_results.py \
        --data-dir data/ag_news/pruned \
        --baseline-acc 0.9146 \
        --epochs 5 \
        --out-dir results/

Output:
    results/metrics_table.csv   — k_r, test_acc, acc_ratio, harmonic_mean, penalty
    results/acc_vs_retention.png — accuracy ratio curve with AUC annotation
"""

import argparse

# TODO: implement results generator
# Steps:
#   1. Glob --data-dir for retained_*/train.csv; sort by retention fraction
#   2. For each CSV, call run_experiment logic (import or subprocess)
#   3. Compute k_r, acc_ratio, harmonic mean M, penalty per CLAUDE.md formulas
#   4. Write metrics_table.csv
#   5. Plot acc_ratio vs k_r with matplotlib; shade AUC; save to --out-dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/ag_news/pruned")
    parser.add_argument("--baseline-acc", type=float, default=0.9146)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--out-dir", default="results/")
    args = parser.parse_args()

    raise NotImplementedError("generate_results.py not yet implemented")


if __name__ == "__main__":
    main()
