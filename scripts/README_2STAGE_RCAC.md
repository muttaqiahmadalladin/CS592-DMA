# 2-Stage RCAC Pipeline

This adds a new RCAC-backed 2-stage pipeline that keeps the existing Chroma chunk
storage strategy intact and uses RCAC for chunk selection plus Stage A/Stage B extraction.

## Setup

Export your Purdue GenAI Studio API key:

```bash
export GENAI_RCAC_API_KEY="your_key_here"
```

Optional overrides:

```bash
export RCAC_MODEL="llama3.1:latest"
export CHROMA_PERSIST_DIR="./chroma_papers"
export CHROMA_COLLECTION_NAME="papers_rag"
```

Install if needed:

```bash
pip install chromadb requests
```

## Optional Clone To A Separate DB

If you still want a duplicate collection for RCAC experiments, this script copies the
existing ids, documents, metadatas, and stored embeddings into
`./chroma_papers_rcac` / `papers_rag_rcac` without re-embedding.

```bash
python scripts/reindex_to_rcac_db.py
```

## Run Retrieval + 2-Stage Extraction

By default the retrieval script reads from the existing `./chroma_papers` /
`papers_rag` store and asks RCAC to pick the top-k chunk ids per section.

```bash
python scripts/retrieve_2stage_rcac.py \
  --pdf "sciadv.adx3927.pdf" \
  --k 6
```

It prints two JSON objects in order:

1. Stage A product-only JSON
2. Stage B conditioned extraction JSON

## Run Evaluation

The evaluator uses the same RCAC retrieval/extraction flow, builds GT tags, and
writes gated + ungated metrics to `./eval_results_2stage.csv`.

```bash
python scripts/eval_2stage_rcac.py \
  --manifest ./papers_manifest.csv \
  --gt-csv "./New Microsoft Excel Worksheet.xlsx - Sheet1.csv" \
  --k 6 \
  --out ./eval_results_2stage.csv
```

## Rate Limiting / Backoff Notes

- RCAC requests use `Authorization: Bearer <GENAI_RCAC_API_KEY>`.
- The default model is `llama3.1:latest`.
- Each request sleeps for `0.4s` before sending.
- Retries use exponential backoff plus jitter for `429`, `500`, `502`, `503`, `504`, network errors, and invalid JSON responses.
- Relevant env overrides:

```bash
export RCAC_FIXED_SLEEP_SECONDS="0.4"
export RCAC_MAX_RETRIES="6"
export RCAC_BACKOFF_BASE_SECONDS="1.0"
export RCAC_BACKOFF_JITTER_SECONDS="0.5"
export RCAC_TIMEOUT_SECONDS="180"
```
