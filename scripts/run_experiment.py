"""
Train a model on a given dataset file and report per-epoch metrics.

Usage:
    python scripts/run_experiment.py \
        --model transformer \
        --data-path data/ag_news/pruned/retained_0.10/train.csv \
        --epochs 5

Output (stdout):
    epoch, train_loss, train_acc, test_acc, time_s
"""

import argparse

# TODO: implement experiment runner
# Steps:
#   1. Load vocab from full AG News train split (for consistent embedding size)
#   2. Load --data-path CSV; convert 1-indexed labels to 0-indexed
#   3. Instantiate model from models/ based on --model flag
#   4. Train for --epochs; print per-epoch metrics
#   5. Optionally save final model checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="transformer", choices=["transformer", "cnn"])
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    raise NotImplementedError("run_experiment.py not yet implemented")


if __name__ == "__main__":
    main()
