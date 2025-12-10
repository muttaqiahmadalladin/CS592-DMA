#!/usr/bin/env python3
import os
import json
import re
import time
import functools
import requests
import argparse
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict, Any, Set
from dotenv import load_dotenv

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from sentence_transformers import SentenceTransformer

from chroma_utils import (
    get_chroma_collection,
    read_index_meta,
    documents_to_context,
    DEFAULT_HF_EMBED,
)

load_dotenv()

# -----------------------------
# HTTP session with retries
# -----------------------------
def make_retrying_session(total_retries: int = 3, backoff_factor: float = 1.5,
                          status_forcelist=(429, 500, 502, 503, 504),
                          timeout: Tuple[int, int] = (10, 90)) -> requests.Session:
    """
    Returns a requests.Session that:
      - Retries on connect/read/status errors with exponential backoff
      - Applies a default (connect, read) timeout to every request
    """
    retry = Retry(
        total=total_retries,
        connect=total_retries,
        read=total_retries,
        status=total_retries,
        backoff_factor=backoff_factor,
        status_forcelist=status_forcelist,
        allowed_methods=frozenset(["POST", "GET"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=2, pool_maxsize=4)
    s = requests.Session()
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    # set a default timeout on every request
    s.request = functools.partial(s.request, timeout=timeout)
    return s

# -----------------------------
# LLM CALL (Purdue LLM) with retry + fallback shrinking
# -----------------------------
def call_purdue_llm(session: requests.Session, prompt: str,
                    model: str = None) -> str:
    """
    Calls Purdue LLM with the given prompt.
    Raises on final failure; caller should catch.
    """
    api_key = os.getenv("PURDUE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing PURDUE_API_KEY in environment.")

    url = os.getenv("PURDUE_API_URL", "https://genai.rcac.purdue.edu/api/chat/completions")
    model = model or os.getenv("PURDUE_MODEL", "llama3.1:latest")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": float(os.getenv("PURDUE_TEMPERATURE", "0.1")),
    }
    resp = session.post(url, headers=headers, json=body)
    resp.raise_for_status()
    j = resp.json()
    return j["choices"][0]["message"]["content"]

# -----------------------------
# PROMPT CONSTRUCTION
# -----------------------------
def make_level1_prompt(clean_id: str, context_str: str) -> str:
    return f"""
You are extracting **Level-1 materials synthesis information**.

EVIDENCE (source: {clean_id})
{context_str}

RULES
- Use ONLY the EVIDENCE. Do NOT invent values.
- **Copy names/formulas exactly** as written (no paraphrasing).
- Distinguish **precursors** (share elements with product) vs **reagents** (no shared elements: solvents, acids/bases, surfactants).
- Amount/ratio text is free-form (e.g., "1 mmol", "1:1", "0.2 M").
- Include a short **evidence_span** (≤200 chars) and **page** when available.
- If something is missing, use null or [].
- Return ALL distinct synthesized products.

OUTPUT (strict JSON)
{{
  "products": [
    {{
      "name": string,
      "phase_or_structure": string|null,
      "evidence_span": string,
      "page": int|null,
      "precursors": [{{"name": string, "amount": string|null, "evidence_span": string, "page": int|null}}],
      "reagents":   [{{"name": string, "amount": string|null, "evidence_span": string, "page": int|null}}]
    }}
  ],
  "metadata": {{"doi": string|null, "title": string|null, "authors": [string]|[], "journal": string|null, "year": string|null}}
}}
Return ONLY the JSON object (no markdown).
""".strip()

# -----------------------------
# Retrieval helpers
# -----------------------------
REQUIRED_ANY = (
    "synthes", "prepared", "grown", "fabricat", "calcined", "anneal", "sinter",
    "hydrothermal", "sol-gel", "sol–gel", "coprecip", "precursor", "stoichiomet",
    "molar", "mmol", "wt%", "ratio", "materials and methods", "experimental"
)

def looks_synthesis(text: str) -> bool:
    t = (text or "").lower()
    return any(k in t for k in REQUIRED_ANY)

def build_context_for_source(collection,
                             embedder: SentenceTransformer,
                             source_path: str,
                             queries: List[str],
                             k_per_query: int = 8,
                             max_chunks: int = 16,
                             max_chars: int = 7000) -> tuple[str, list[int]]:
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
        for d, p in zip(docs, pages):
            if looks_synthesis(d):
                all_chunks.append(d)
                all_pages.append(p)

    # dedup by normalized text; keep first page occurrence
    deduped, deduped_pages, seen = [], [], set()
    for txt, pg in zip(all_chunks, all_pages):
        key = " ".join((txt or "").split())[:400]
        if len(key) < 40 or key in seen:
            continue
        seen.add(key)
        deduped.append(txt)
        deduped_pages.append(pg)

    # cap + format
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
    ap.add_argument("--k-per-query", type=int, default=8)
    ap.add_argument("--max-chunks", type=int, default=16)
    ap.add_argument("--max-chars", type=int, default=7000)
    # New: LLM reliability controls
    ap.add_argument("--llm-retries", type=int, default=3)
    ap.add_argument("--llm-backoff", type=float, default=1.5)
    ap.add_argument("--timeout-connect", type=int, default=10)
    ap.add_argument("--timeout-read", type=int, default=90)
    # New: filter to debug a subset (substring match on basename)
    ap.add_argument("--paper-like", type=str, default=None)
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
    if args.paper_like:
        unique_sources = [s for s in unique_sources if args.paper_like.lower() in os.path.basename(s).lower()]
    print(f"Found {len(unique_sources)} papers.")

    QUERIES = [
        "materials synthesis product precursors reagents amounts",
        "synthesized prepared grown solid-state hydrothermal sol-gel calcined annealed sintered",
        "precursor nitrate acetate chloride sulfate carbonate 'mmol' 'M' 'wt%' ratio",
    ]

    # HTTP session with retry & timeouts
    session = make_retrying_session(
        total_retries=args.llm_retries,
        backoff_factor=args.llm_backoff,
        timeout=(args.timeout_connect, args.timeout_read),
    )

    rows = []
    with args.out_jsonl.open("w", encoding="utf-8") as fjsonl:
        for source in unique_sources:
            clean_id = os.path.basename(source)
            print(f"Processing {clean_id} ...")

            try:
                context, _ = build_context_for_source(
                    collection=col,
                    embedder=embedder,
                    source_path=source,
                    queries=QUERIES,
                    k_per_query=args.k_per_query,
                    max_chunks=args.max_chunks,
                    max_chars=args.max_chars,
                )
                if not context.strip():
                    print("  No relevant chunks found; skipping.")
                    continue

                # Try call; on read timeouts, progressively shrink context and retry manually once
                prompt = make_level1_prompt(clean_id, context)
                try:
                    raw = call_purdue_llm(session, prompt)
                except requests.ReadTimeout:
                    # shrink context by half and try once more immediately
                    print("  Read timeout. Retrying once with smaller context...")
                    half = max(2000, args.max_chars // 2)
                    prompt_small = make_level1_prompt(clean_id, context[:half])
                    raw = call_purdue_llm(session, prompt_small)

                cleaned = raw.replace("```json", "").replace("```", "").strip()

                parsed_ok = False
                parsed: Any = cleaned
                try:
                    obj = json.loads(cleaned)
                    parsed = obj
                    parsed_ok = True
                except Exception:
                    parsed_ok = False

                rec = {
                    "filename": clean_id,
                    "source_path": source,
                    "parsed_ok": parsed_ok,
                    "json": parsed,  # dict if ok, else raw string
                }
                fjsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rows.append(rec)

            except Exception as e:
                # Do not crash the whole run — record a failure line and continue.
                err_rec = {
                    "filename": clean_id,
                    "source_path": source,
                    "parsed_ok": False,
                    "error": f"{type(e).__name__}: {e}",
                    "json": "",
                }
                fjsonl.write(json.dumps(err_rec, ensure_ascii=False) + "\n")
                rows.append(err_rec)
                print(f"  !! Skipped due to error: {e}")

    # CSV index of outputs
    df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"Saved:\n- {args.out_jsonl}\n- {args.out_csv}")

if __name__ == "__main__":
    main()
