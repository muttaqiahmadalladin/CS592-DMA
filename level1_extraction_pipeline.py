#!/usr/bin/env python3
import os
import json
import requests
import argparse
import pandas as pd
from pathlib import Path
from typing import List
from dotenv import load_dotenv

from sentence_transformers import SentenceTransformer

from chroma_utils import (
    get_chroma_collection,
    read_index_meta,
    documents_to_context,
    dedup_chunks,
    DEFAULT_HF_EMBED,
)

load_dotenv()

# -----------------------------
# LLM CALL (Purdue LLM)
# -----------------------------
def call_purdue_llm(prompt: str, model: str = "llama3.1:latest",
                    temperature: float = 0.1, max_tokens: int | None = None) -> str:
    api_key = os.getenv("PURDUE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing PURDUE_API_KEY in environment.")
    url = "https://genai.rcac.purdue.edu/api/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": temperature,
    }
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    resp = requests.post(url, headers=headers, json=body, timeout=120)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


# -----------------------------
# PROMPT BUILDING
# -----------------------------
def make_level1_prompt(clean_id: str, context_str: str) -> str:
    return f"""
You are extracting **Level-1 materials synthesis information** from a scientific paper.

### TASK
From the EVIDENCE below, extract:
- **product**: the final material that is synthesized / prepared / grown (often in “Materials Synthesis”; typically **no amount** stated).
- **precursors**: raw materials **sharing elements** with the product (often with **amounts** or stoichiometry).
- **reagents**: materials that **do not** share elements with the product (solvents, gases, catalysts, acids/bases, etc.; often with amounts).
- **metadata**: DOI, title, authors, journal, year (only if present; else null/[]).

### RULES
- Use **only** the EVIDENCE provided. **Do not invent** values.
- If a field is missing, set it to **null** (strings) or **[]** (lists).
- Distinguish **precursors vs reagents** by element overlap with the product.
- Prefer **exact names** as written. Keep amounts as free text when present.
- Include short **evidence_span** (≤200 chars) and **page** (if available) for each listed item.
- If multiple candidates exist for product, choose the **most specific final product**.
- If DOI appears in the text, copy it exactly (pattern like `10.****/...`). Otherwise null.

### OUTPUT JSON SCHEMA (strict)
{{
  "product": {{
    "name": string|null,
    "phase_or_structure": string|null,
    "evidence_span": string|null,
    "page": int|null
  }},
  "precursors": [
    {{
      "name": string,
      "amount": string|null,
      "evidence_span": string,
      "page": int|null
    }}
  ],
  "reagents": [
    {{
      "name": string,
      "amount": string|null,
      "evidence_span": string,
      "page": int|null
    }}
  ],
  "metadata": {{
    "doi": string|null,
    "title": string|null,
    "authors": [string]|[],
    "journal": string|null,
    "year": string|null
  }}
}}

### EVIDENCE (Source: {clean_id})
{context_str}

### INSTRUCTIONS
Return **only** the JSON object. No commentary, no markdown.
""".strip()


# -----------------------------
# Retrieval helper
# -----------------------------
def build_context_for_source(collection,
                             embedder: SentenceTransformer,
                             source_path: str,
                             queries: List[str],
                             k_per_query: int = 5,
                             max_chunks: int = 10,
                             max_chars: int = 6000) -> tuple[str, list[int]]:
    """Query Chroma with embeddings per query, filter by source, dedup, then join."""
    all_chunks, all_pages = [], []
    for q in queries:
        q_emb = embedder.encode([q], normalize_embeddings=True).astype("float32").tolist()
        r = collection.query(
            query_embeddings=q_emb,
            n_results=k_per_query,
            where={"source": source_path},
            include=["documents", "metadatas"],
        )
        if not r or not r.get("documents"):
            continue
        docs = r["documents"][0]
        metas = r.get("metadatas", [None])[0] or [{} for _ in docs]
        pages = [m.get("page") if isinstance(m, dict) else None for m in metas]
        all_chunks.extend(docs)
        all_pages.extend(pages)

    # dedup by text; keep first page occurrence
    deduped = []
    deduped_pages = []
    seen = set()
    for txt, pg in zip(all_chunks, all_pages):
        key = " ".join((txt or "").split())[:400]
        if len(key) < 40 or key in seen:
            continue
        seen.add(key)
        deduped.append(txt)
        deduped_pages.append(pg)

    # cap to max_chunks and format into context
    deduped = deduped[:max_chunks]
    deduped_pages = deduped_pages[:max_chunks]
    context = documents_to_context(deduped, pages=deduped_pages, max_chars=max_chars)
    return context, deduped_pages


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroma-dir", type=Path, default=Path("./indexes/chroma_papers"))
    ap.add_argument("--collection-name", type=str, default="papers")
    ap.add_argument("--out-jsonl", type=Path, default=Path("./outputs/level1_outputs.jsonl"))
    ap.add_argument("--out-csv", type=Path, default=Path("./outputs/level1_outputs.csv"))
    ap.add_argument("--k-per-query", type=int, default=5)
    ap.add_argument("--max-chunks", type=int, default=10)
    args = ap.parse_args()

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Load collection + embedder
    col = get_chroma_collection(args.chroma_dir, args.collection_name)
    meta = read_index_meta(args.chroma_dir)
    model_name = meta.get("embed_model", DEFAULT_HF_EMBED)
    embedder = SentenceTransformer(model_name)

    # Unique sources (papers)
    all_meta = col.get(include=["metadatas"])
    unique_sources = sorted({m["source"] for m in all_meta["metadatas"] if m and "source" in m})
    print(f"Found {len(unique_sources)} papers.")

    # Queries to probe synthesis sections
    QUERIES = [
        "materials synthesis product precursors reagents amounts",
        "synthesized prepared grown solid-state hydrothermal sol-gel",
        "calcined annealed sintered precursor stoichiometric molar",
    ]

    rows = []
    with args.out_jsonl.open("w", encoding="utf-8") as fjsonl:
        for source in unique_sources:
            clean_id = os.path.basename(source)
            print(f"Processing {clean_id} ...")

            context, _pages = build_context_for_source(
                collection=col,
                embedder=embedder,
                source_path=source,
                queries=QUERIES,
                k_per_query=args.k-per-query if hasattr(args, "k-per-query") else args.k_per_query,
                max_chunks=args.max_chunks,
                max_chars=6000,
            )

            if not context.strip():
                print("No relevant chunks found; skipping.")
                continue

            prompt = make_level1_prompt(clean_id, context)
            raw = call_purdue_llm(prompt)
            # Clean potential code fences
            cleaned = raw.replace("```json", "").replace("```", "").strip()

            # Try to parse JSON; keep raw if it fails
            try:
                parsed = json.loads(cleaned)
                parsed_ok = True
            except Exception:
                parsed = None
                parsed_ok = False

            # Write JSONL line
            rec = {
                "filename": clean_id,
                "source_path": source,
                "prompt_tokens": None,
                "parsed_ok": parsed_ok,
                "json": parsed if parsed_ok else cleaned,
            }
            fjsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
            rows.append(rec)

    # CSV
    df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"Saved:\n- {args.out_jsonl}\n- {args.out_csv}")

if __name__ == "__main__":
    main()
