#!/usr/bin/env python3
import os
import json
import requests
import argparse
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Tuple
from dotenv import load_dotenv
from dataclasses import dataclass
import hashlib

from sentence_transformers import SentenceTransformer

# Assuming these exist in your utils
from chroma_utils import (
    get_chroma_collection,
    read_index_meta,
    documents_to_context,
    DEFAULT_HF_EMBED,
)

load_dotenv()

# -----------------------------
# CONFIGURATION
# -----------------------------
@dataclass
class AttributeConfig:
    name: str
    description: str
    queries: List[str]
    json_schema: Dict[str, Any]

# Define the attributes we want to extract separately
ATTRIBUTES = [
    AttributeConfig(
        name="product",
        description="The final material synthesized, grown, or prepared.",
        queries=[
            "target material synthesis product",
            "final compound grown synthesized prepared",
            "material phase structure description"
        ],
        json_schema={
            "name": "string|null",
            "phase_or_structure": "string|null",
            "evidence_span": "string|null"
        }
    ),
    AttributeConfig(
        name="precursors",
        description="Raw materials (chemicals) that share elements with the final product.",
        queries=[
            "starting materials precursors chemicals",
            "stoichiometric amounts sources reactants",
            "metal salts oxides used as precursors"
        ],
        json_schema=[
            {
                "name": "string",
                "amount": "string|null",
                "evidence_span": "string"
            }
        ]
    ),
    AttributeConfig(
        name="reagents",
        description="Materials that do not share elements with product (solvents, catalysts, surfactants, etc).",
        queries=[
            "solvents catalysts surfactants mineralizers",
            "reaction medium atmosphere pH adjuster",
            "reducing agent oxidizing agent"
        ],
        json_schema=[
            {
                "name": "string",
                "amount": "string|null",
                "evidence_span": "string"
            }
        ]
    ),
    AttributeConfig(
        name="metadata",
        description="Publication details like DOI, authors, and journal.",
        queries=[
            "journal doi publication details",
            "article title authors year vol",
            "copyright info"
        ],
        json_schema={
            "doi": "string|null",
            "title": "string|null",
            "authors": "[string]|[]",
            "journal": "string|null",
            "year": "string|null"
        }
    )
]

def get_chunk_hash(text: str) -> str:
    """Create a stable ID for a chunk of text to track it across different queries."""
    # Normalize whitespace to avoid near-duplicates
    clean = " ".join(text.split())
    return hashlib.md5(clean.encode("utf-8")).hexdigest()

# -----------------------------
# LLM CALL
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
    
    try:
        resp = requests.post(url, headers=headers, json=body, timeout=120)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"LLM Error: {e}")
        return "{}" # Return empty JSON string on failure

# -----------------------------
# PROMPT BUILDING
# -----------------------------
def make_attribute_prompt(attr: AttributeConfig, context_str: str) -> str:
    return f"""
You are an expert scientific data extractor.

### TASK
Extract the **{attr.name}** ({attr.description}) from the numbered context chunks below.

### INPUT CONTEXT
{context_str}

### INSTRUCTIONS
1. Extract the information matching the schema below.
2. **CITE SOURCES:** Identify which context chunks (by their [ID]) provided the information.
3. If the information is not found, set "value" to null (or empty list) and "citations" to [].
4. Return strict JSON.

### OUTPUT SCHEMA
{{
    "value": {json.dumps(attr.json_schema)},
    "citations": [int]  // List of chunk IDs used (e.g. [0, 2])
}}

### OUTPUT
Return **only** the JSON object.
""".strip()

# -----------------------------
# RETRIEVAL HELPER
# -----------------------------
def retrieve_chunks(collection,
                    embedder: SentenceTransformer,
                    source_path: str,
                    queries: List[str],
                    k_per_query: int = 5,
                    max_chunks: int = 10) -> Tuple[List[str], List[int]]:
    """
    Retrieves chunks and returns a list of text strings and their page numbers.
    Does NOT join them into a string yet.
    """
    all_chunks = []
    all_pages = []

    # 1. Query per query string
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
        
        for doc, meta in zip(docs, metas):
            if doc:
                all_chunks.append(doc)
                all_pages.append(meta.get("page") if meta else None)

    # 2. Deduplicate
    deduped_docs = []
    deduped_pages = []
    seen = set()
    
    for doc, pg in zip(all_chunks, all_pages):
        # Normalize simple whitespace for dedup key
        key = " ".join(doc.split())[:100] 
        if key in seen:
            continue
        seen.add(key)
        deduped_docs.append(doc)
        deduped_pages.append(pg)

    return deduped_docs[:max_chunks], deduped_pages[:max_chunks]

def format_context_with_ids(chunks: List[str]) -> str:
    """Formats chunks as: [0] text... \n [1] text..."""
    formatted = []
    for i, chunk in enumerate(chunks):
        # Escape newlines to keep one chunk per line visually or just for cleanliness
        clean_chunk = chunk.replace("\n", " ") 
        formatted.append(f"[{i}] {clean_chunk}")
    return "\n\n".join(formatted)

def create_bitmap(num_chunks: int, cited_indices: List[int]) -> List[int]:
    """Creates a binary list [0, 1, 0...] of length num_chunks."""
    bitmap = [0] * num_chunks
    for idx in cited_indices:
        if 0 <= idx < num_chunks:
            bitmap[idx] = 1
    return bitmap

# -----------------------------
# MAIN
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroma-dir", type=Path, default=Path("./indexes/chroma_papers"))
    ap.add_argument("--collection-name", type=str, default="papers")
    ap.add_argument("--out-file", type=Path, default=Path("./outputs/attribute_level_output.jsonl"))
    ap.add_argument("--k-per-query", type=int, default=2) # Lower k since we run specific queries
    ap.add_argument("--max-chunks", type=int, default=5)
    args = ap.parse_args()

    args.out_file.parent.mkdir(parents=True, exist_ok=True)

    # Init Resources
    col = get_chroma_collection(args.chroma_dir, args.collection_name)
    meta = read_index_meta(args.chroma_dir)
    model_name = meta.get("embed_model", DEFAULT_HF_EMBED)
    embedder = SentenceTransformer(model_name)

    # # Get Sources
    all_meta = col.get(include=["metadatas"])
    unique_sources = sorted({m["source"] for m in all_meta["metadatas"] if m and "source" in m})
    print(f"Found {len(unique_sources)} papers.")
    chunk_registry = {}

    with args.out_file.open("w", encoding="utf-8") as f_out:
        for source in unique_sources:
            clean_id = os.path.basename(source)
            paper_result = {
                "filename": clean_id,
                "attributes": {},
                "final_synthesis": None 
            }
            
            # Reset registry for this paper
            chunk_registry = {} 

            # --- PHASE 1: Attribute Extraction & Scoring ---
            for attr in ATTRIBUTES:
                chunks, _ = retrieve_chunks(col, embedder, source, attr.queries, k_per_query=args.k_per_query)
                context_str = format_context_with_ids(chunks)
                
                # Ask LLM
                prompt = make_attribute_prompt(attr, context_str)
                raw_resp = call_purdue_llm(prompt)
                
                # Parse citations
                try:
                    parsed = json.loads(raw_resp.replace("```json", "").replace("```", "").strip())
                    citations = [int(c) for c in parsed.get("citations", []) if isinstance(c, int)]
                    value = parsed.get("value")
                except:
                    citations = []
                    value = None

                # *** KEY CHANGE: Update Global Scores ***
                # We iterate through the chunks we just retrieved.
                # If the LLM cited them, we boost their score.
                for idx, chunk_text in enumerate(chunks):
                    c_hash = get_chunk_hash(chunk_text)
                    
                    if c_hash not in chunk_registry:
                        chunk_registry[c_hash] = {"text": chunk_text, "score": 0, "cited_by": []}
                    
                    # If this specific index was cited by the LLM
                    if idx in citations:
                        chunk_registry[c_hash]["score"] += 1
                        chunk_registry[c_hash]["cited_by"].append(attr.name)

                # Save attribute result
                paper_result["attributes"][attr.name] = {"value": value, "citations": citations}

            # --- PHASE 2: Select Top Chunks based on "Bitmap" Score ---
            # Convert registry to list and sort by score (highest first)
            all_scored_chunks = list(chunk_registry.values())
            all_scored_chunks.sort(key=lambda x: x["score"], reverse=True)

            # Take the top K chunks that were cited the most
            TOP_K_SYNTHESIS = 5
            best_chunks = [item["text"] for item in all_scored_chunks[:TOP_K_SYNTHESIS]]
            
            # If no chunks were cited anywhere, fallback to raw top chunks or skip
            if not best_chunks and all_scored_chunks:
                best_chunks = [item["text"] for item in all_scored_chunks[:TOP_K_SYNTHESIS]]

            # --- PHASE 3: Final Synthesis ---
            if best_chunks:
                final_context = "\n\n".join(best_chunks)
                synthesis_prompt = f"""
                Synthesize a coherent summary of the material synthesis using these high-value excerpts.
                
                CONTEXT:
                {final_context}
                """
                paper_result["final_synthesis"] = call_purdue_llm(synthesis_prompt)
            
            f_out.write(json.dumps(paper_result) + "\n")

    print(f"Done. Output saved to {args.out_file}")

if __name__ == "__main__":
    main()