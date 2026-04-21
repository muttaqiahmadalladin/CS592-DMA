#!/usr/bin/env python3
"""
Run all six ablation experiments and write a combined summary table.

This is the script I will use for the actual study execution so the user gets:
- per-experiment per-paper CSVs
- per-experiment summary JSONs
- one final combined CSV + Markdown table
"""

import argparse

from utils.ablation_core import run_all_experiments
from utils.experiment_configs import ALL_EXPERIMENTS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rebuild-indexes",
        action="store_true",
        help="Force all experiment indexes to be rebuilt from source PDFs.",
    )
    args = parser.parse_args()
    run_all_experiments(ALL_EXPERIMENTS, rebuild_indexes=args.rebuild_indexes)


if __name__ == "__main__":
    main()
