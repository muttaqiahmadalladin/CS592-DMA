#!/usr/bin/env python3
"""Run the naive chunking + OpenAI embeddings ablation arm."""

from utils.ablation_core import evaluate_papers_for_experiment
from utils.experiment_configs import NAIVE_OPENAI


if __name__ == "__main__":
    evaluate_papers_for_experiment(NAIVE_OPENAI)
