import os, json, re
import argparse
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from cerebras.cloud.sdk import Cerebras

from chroma_utils import (
    get_chroma_collection,
    read_index_meta,
    DEFAULT_HF_EMBED,
    documents_to_context,
)


def extract_json(text: str):
    """Parse strict JSON from an LLM response without fancy regex."""
    if not text:
        return None
    
    try:
        return json.loads(text)
    except Exception:
        pass
    
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
        
    s = text.find("{")

    if s != -1:
        depth = 0
        for i, ch in enumerate(text[s:], start=s):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[s:i+1]
                    try:
                        return json.loads(candidate)
                    except Exception:
                        break

    return None


PROMPT_TEMPLATE = """You are extracting **Level-1 materials synthesis information**.
Use ONLY the provided CONTEXT. If a field is not explicitly stated, return null or an empty list (do NOT hallucinate).

Return **STRICT JSON** with EXACT keys: "products", "metadata".

- "products": array of objects, each with EXACT keys:
  {{
    "product": string,               # synthesized/prepared/grown target (no amount if possible)
    "precursors": list[string],      # share elements with the product; often with amounts
    "reagents": list[string]         # do NOT share elements with the product; often with amounts
  }}

- "metadata": object with EXACT keys:
  {{
    "doi": string|null,
    "title": string|null,
    "authors": list[string],
    "journal": string|null,
    "year": string|null
  }}

Guidelines:
- Prefer product names/formulas mentioned with “synthesized / prepared / grown / obtained”.
- Distinguish *precursors* vs *reagents* by elemental overlap (if unclear, put in precursors).
- Keep strings concise; amounts may be inline (e.g., "Li2CO3 (1 mmol)").
- If DOI not present in CONTEXT, return null (do NOT invent).

CONTEXT:
{context}
"""


def main():
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", type=Path, required=True)
    ap.add_argument("--chroma-dir", type=Path, required=True)
    ap.add_argument("--collection-name", type=str, default="papers")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--max-context-chars", type=int, default=6000)
    ap.add_argument("--out", type=Path, default=Path("./outputs/level1_outputs.jsonl"))
    ap.add_argument("--query", type=str, default="materials synthesis; synthesized OR prepared OR grown; product; precursors; reagents; amounts")
    ap.add_argument("--model", type=str, default="llama3.3-70b")
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted([p for p in args.pdf_dir.glob("*.pdf")])

    if not pdf_files:
        raise SystemExit(f"No PDFs in {args.pdf_dir}")

    _, col = get_chroma_collection(args.chroma_dir, args.collection_name)
    meta = read_index_meta(args.chroma_dir)
    embed_model = meta.get("embed_model", DEFAULT_HF_EMBED)
    embedder = SentenceTransformer(embed_model)

    api_key = os.getenv("CEREBRAS_API_KEY")
    if not api_key:
        raise SystemExit("Missing CEREBRAS_API_KEY")
    client = Cerebras(api_key=api_key)

    q_emb = embedder.encode([args.query], normalize_embeddings=True).astype("float32").tolist()

    n_ok = 0
    with args.out.open("w", encoding="utf-8") as fout:
        for pdf in pdf_files:
            filename = pdf.name
            res = col.query(
                query_embeddings=q_emb,
                n_results=args.k,
                include=["documents", "metadatas"],
                where={"source_basename": filename},
            )
            docs = res.get("documents", [[]])[0] if res and res.get("documents") else []
            
            # fallback: if no docs found for this paper, do a global search
            if not docs:
                res = col.query(
                    query_embeddings=q_emb,
                    n_results=args.k,
                    include=["documents", "metadatas"],
                )
                docs = res.get("documents", [[]])[0] if res and res.get("documents") else []

            context = documents_to_context(docs, max_chars=args.max_context_chars)

            prompt = PROMPT_TEMPLATE.format(context=context or "[NO CONTEXT]")
            resp = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "system", "content": "You extract Level-1 materials synthesis information as strict JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=args.temperature,
                max_tokens=1500,
            )
            content = resp.choices[0].message.content
            data = extract_json(content) or {}

            products = data.get("products")

            if not isinstance(products, list):
                p = data.get("product")
                prec = data.get("precursors") or []
                reag = data.get("reagents") or []
                products = [{"product": p, "precursors": prec, "reagents": reag}] if p else []

            metadata = data.get("metadata") or {}

            if not isinstance(metadata.get("authors"), list):
                metadata["authors"] = metadata.get("authors") or []

            record = {
                "filename": filename,
                "products": [
                    {
                        "product": (it.get("product") or None),
                        "precursors": list(it.get("precursors") or []),
                        "reagents": list(it.get("reagents") or []),
                    }
                    for it in products
                    if (it.get("product") or "").strip()
                ],
                "metadata": {
                    "doi": metadata.get("doi"),
                    "title": metadata.get("title"),
                    "authors": metadata.get("authors") or [],
                    "journal": metadata.get("journal"),
                    "year": metadata.get("year"),
                },
                "raw": content,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            n_ok += 1

    print(f"Saved {n_ok} records to {args.out}")

if __name__ == "__main__":
    main()
