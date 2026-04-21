#!/usr/bin/env python3
"""Run the section-aware agentic dynamic-k + Chroma default embeddings ablation arm."""

from utils.ablation_core import evaluate_papers_for_experiment
from utils.experiment_configs import SECTION_AGENTIC_CHROMA_DEFAULT


if __name__ == "__main__":
    evaluate_papers_for_experiment(SECTION_AGENTIC_CHROMA_DEFAULT)
