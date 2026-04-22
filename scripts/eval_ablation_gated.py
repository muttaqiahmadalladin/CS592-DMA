#!/usr/bin/env python3
"""
Recompute ablation-study metrics in gated mode.

Why this script exists
----------------------
The original ablation summary aggregated ungated micro metrics across
product/precursor/solvent/reagent. For the poster, the user wants the
downstream Stage B metrics to count only when the product prediction is
correct for that paper.

This script does not rerun retrieval or LLM extraction. Instead, it reads the
already generated per-paper ablation outputs and applies the same gating rule
used in the earlier two-stage evaluation scripts:

1. Product correctness is an exact set match after the judged product metrics
   have already been computed.
2. If product_correct is False for a paper, every predicted precursor/solvent/
   reagent item is counted as a false positive and every GT precursor/solvent/
   reagent item is counted as a false negative for gated scoring.
3. If product_correct is True, the stored Stage B tag metrics are used as-is.

Outputs
-------
- scripts/ablation_outputs/gated_eval.csv
  Summary table with one row per experiment.
- scripts/ablation_outputs/gated_eval_per_paper.csv
  Flat per-paper table so the summary can be audited later.
"""

from __future__ import annotations

import csv
import glob
import json
import os
import statistics
from typing import Dict, Iterable, List


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ABLATION_ROOT = os.path.join(REPO_ROOT, "scripts", "ablation_outputs")
RESULTS_ROOT = os.path.join(ABLATION_ROOT, "results")
UNGATED_SUMMARY_CSV = os.path.join(ABLATION_ROOT, "ablation_summary.csv")
GATED_SUMMARY_CSV = os.path.join(ABLATION_ROOT, "gated_eval.csv")
GATED_PER_PAPER_CSV = os.path.join(ABLATION_ROOT, "gated_eval_per_paper.csv")


def load_csv_rows(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(path: str, rows: Iterable[Dict[str, object]], fieldnames: List[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def product_is_correct(product_metrics: Dict[str, object]) -> bool:
    """
    Mirror the earlier two-stage gating rule.

    In the previous evaluator, product correctness meant the predicted product
    set matched the GT product set exactly after normalization and optional LLM
    judge fallback. With stored metrics, that is equivalent to fp == 0 and
    fn == 0 for the product tag.
    """

    return int(product_metrics.get("fp", 0)) == 0 and int(product_metrics.get("fn", 0)) == 0


def gated_stageb_metrics(metrics: Dict[str, object], product_correct: bool) -> Dict[str, object]:
    """
    Apply the paper-level gate to one Stage B tag.

    If the product is correct, keep the already-computed tag metrics.
    Otherwise, zero out all true positives and count every predicted item as an
    FP and every gold item as an FN. We can recover those counts from the stored
    tp/fp/fn values:

    predicted_count = tp + fp
    gold_count = tp + fn
    """

    tp = int(metrics.get("tp", 0))
    fp = int(metrics.get("fp", 0))
    fn = int(metrics.get("fn", 0))

    if product_correct:
        gated_tp = tp
        gated_fp = fp
        gated_fn = fn
    else:
        gated_tp = 0
        gated_fp = tp + fp
        gated_fn = tp + fn

    precision = gated_tp / (gated_tp + gated_fp) if (gated_tp + gated_fp) else 0.0
    recall = gated_tp / (gated_tp + gated_fn) if (gated_tp + gated_fn) else 0.0
    return {
        "tp": gated_tp,
        "fp": gated_fp,
        "fn": gated_fn,
        "precision": precision,
        "recall": recall,
    }


def micro_from_rows(rows: List[Dict[str, object]]) -> Dict[str, float]:
    tp = sum(int(row.get("tp", 0)) for row in rows)
    fp = sum(int(row.get("fp", 0)) for row in rows)
    fn = sum(int(row.get("fn", 0)) for row in rows)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
    }


def load_ungated_summary_lookup() -> Dict[str, Dict[str, str]]:
    if not os.path.exists(UNGATED_SUMMARY_CSV):
        return {}
    rows = load_csv_rows(UNGATED_SUMMARY_CSV)
    return {row["experiment_name"]: row for row in rows}


def main() -> None:
    summary_lookup = load_ungated_summary_lookup()
    per_experiment_summaries = []
    per_paper_rows = []

    pattern = os.path.join(RESULTS_ROOT, "*", "*_per_paper.csv")
    for per_paper_csv in sorted(glob.glob(pattern)):
        experiment_name = os.path.basename(per_paper_csv).replace("_per_paper.csv", "")
        experiment_rows = load_csv_rows(per_paper_csv)
        ungated_summary = summary_lookup.get(experiment_name, {})

        product_correct_count = 0
        gated_micro_inputs = []
        gated_macro_precisions = []
        gated_macro_recalls = []

        for row in experiment_rows:
            per_tag = json.loads(row["per_tag_metrics_json"])
            product_metrics = per_tag.get("product", {})
            product_correct = product_is_correct(product_metrics)
            if product_correct:
                product_correct_count += 1

            gated_by_tag = {}
            for tag in ["precursor", "solvent", "reagent"]:
                gated_by_tag[tag] = gated_stageb_metrics(per_tag.get(tag, {}), product_correct)

            gated_micro = micro_from_rows(list(gated_by_tag.values()))
            gated_micro_inputs.append(gated_micro)
            gated_macro_precisions.append(gated_micro["precision"])
            gated_macro_recalls.append(gated_micro["recall"])

            per_paper_rows.append(
                {
                    "experiment_name": experiment_name,
                    "pdf_name": row["pdf_name"],
                    "product_correct": product_correct,
                    "gated_precision": gated_micro["precision"],
                    "gated_recall": gated_micro["recall"],
                    "gated_tp": gated_micro["tp"],
                    "gated_fp": gated_micro["fp"],
                    "gated_fn": gated_micro["fn"],
                    "gated_per_tag_json": json.dumps(gated_by_tag, ensure_ascii=False),
                    "source_per_paper_csv": per_paper_csv,
                }
            )

        pooled = micro_from_rows(gated_micro_inputs)
        papers_evaluated = len(experiment_rows)
        product_correct_rate = (
            product_correct_count / papers_evaluated if papers_evaluated else 0.0
        )
        macro_precision = (
            statistics.mean(gated_macro_precisions) if gated_macro_precisions else 0.0
        )
        macro_recall = statistics.mean(gated_macro_recalls) if gated_macro_recalls else 0.0

        per_experiment_summaries.append(
            {
                "experiment_name": experiment_name,
                "chunking_mode": ungated_summary.get("chunking_mode", ""),
                "embedding_backend": ungated_summary.get("embedding_backend", ""),
                "agentic_dynamic_k": ungated_summary.get("agentic_dynamic_k", ""),
                "papers_evaluated": papers_evaluated,
                "product_correct_count": product_correct_count,
                "product_correct_rate": product_correct_rate,
                "gated_pooled_precision": pooled["precision"],
                "gated_pooled_recall": pooled["recall"],
                "gated_macro_precision": macro_precision,
                "gated_macro_recall": macro_recall,
                "source_per_paper_csv": per_paper_csv,
            }
        )

    write_csv_rows(
        GATED_PER_PAPER_CSV,
        per_paper_rows,
        fieldnames=[
            "experiment_name",
            "pdf_name",
            "product_correct",
            "gated_precision",
            "gated_recall",
            "gated_tp",
            "gated_fp",
            "gated_fn",
            "gated_per_tag_json",
            "source_per_paper_csv",
        ],
    )
    write_csv_rows(
        GATED_SUMMARY_CSV,
        per_experiment_summaries,
        fieldnames=[
            "experiment_name",
            "chunking_mode",
            "embedding_backend",
            "agentic_dynamic_k",
            "papers_evaluated",
            "product_correct_count",
            "product_correct_rate",
            "gated_pooled_precision",
            "gated_pooled_recall",
            "gated_macro_precision",
            "gated_macro_recall",
            "source_per_paper_csv",
        ],
    )

    print(f"Wrote gated summary to {GATED_SUMMARY_CSV}")
    print(f"Wrote gated per-paper details to {GATED_PER_PAPER_CSV}")


if __name__ == "__main__":
    main()
