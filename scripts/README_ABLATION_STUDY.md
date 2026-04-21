# Chunking Ablation Study

This experiment suite is fully separate from the existing repo scripts. It compares:

1. Naive chunking + OpenAI embeddings
2. Naive chunking + Chroma default embeddings
3. Section-aware chunking + OpenAI embeddings
4. Section-aware chunking + Chroma default embeddings
5. Section-aware chunking + agentic dynamic-k + OpenAI embeddings
6. Section-aware chunking + agentic dynamic-k + Chroma default embeddings

## Past OpenAI defaults preserved

- Embeddings: `text-embedding-3-small`
- Chat / extraction / evaluation: `gpt-4.1-mini`

These defaults match the earlier repo scripts and can still be overridden with:

```bash
export OPENAI_API_KEY="..."
export OPENAI_EMBED_MODEL="text-embedding-3-small"
export OPENAI_CHAT_MODEL="gpt-4.1-mini"
```

## New scripts

Experiment entrypoints:

- `scripts/ablation_naive_openai.py`
- `scripts/ablation_naive_chroma_default.py`
- `scripts/ablation_section_openai.py`
- `scripts/ablation_section_chroma_default.py`
- `scripts/ablation_section_agentic_openai.py`
- `scripts/ablation_section_agentic_chroma_default.py`

Shared utilities:

- `scripts/utils/ablation_core.py`
- `scripts/utils/experiment_configs.py`

Run the full study:

- `scripts/run_ablation_study.py`

## Output layout

All generated artifacts are written under:

```bash
scripts/ablation_outputs/
```

Important outputs:

- `scripts/ablation_outputs/indexes/...`
  Experiment-specific Chroma indexes and manifests.
- `scripts/ablation_outputs/results/...`
  One folder per experiment containing the per-paper CSV and summary JSON.
- `scripts/ablation_outputs/ablation_summary.csv`
  Combined poster-friendly summary table.
- `scripts/ablation_outputs/ablation_summary.md`
  Markdown version of the same table.

## Notes on fairness

- The extraction task is fixed across all six arms.
- The evaluation logic is fixed across all six arms.
- Only chunking, embedding backend, and agentic dynamic-k behavior change.
- Agentic mode is only applied to the section-aware setting, matching the repo's earlier semantics.

## Install requirements

If the active environment is missing dependencies:

```bash
python -m pip install openai chromadb pymupdf tiktoken
```
