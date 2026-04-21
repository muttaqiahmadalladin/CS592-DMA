#!/usr/bin/env python3
"""
2-stage RCAC retrieval/extraction pipeline over the original stored Chroma chunks.

Install requirements if needed:
  pip install chromadb requests
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple

import chromadb
import requests

MANIFEST_CSV = os.getenv("MANIFEST_CSV", "./papers_manifest.csv")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_papers")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "papers_rag")

GENAI_RCAC_API_URL = os.getenv(
    "GENAI_RCAC_API_URL", "https://genai.rcac.purdue.edu/api/chat/completions"
)
RCAC_MODEL = os.getenv("RCAC_MODEL", "llama3.1:latest")
RCAC_TIMEOUT_SECONDS = float(os.getenv("RCAC_TIMEOUT_SECONDS", "180"))
RCAC_MAX_RETRIES = int(os.getenv("RCAC_MAX_RETRIES", "6"))
RCAC_BACKOFF_BASE_SECONDS = float(os.getenv("RCAC_BACKOFF_BASE_SECONDS", "1.0"))
RCAC_BACKOFF_JITTER_SECONDS = float(
    os.getenv("RCAC_BACKOFF_JITTER_SECONDS", "0.5")
)
RCAC_FIXED_SLEEP_SECONDS = float(os.getenv("RCAC_FIXED_SLEEP_SECONDS", "0.4"))

DEFAULT_TOP_K = int(os.getenv("TOP_K", "6"))
DEFAULT_MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "18000"))
DEFAULT_MAX_SELECTION_CHUNK_CHARS = int(
    os.getenv("MAX_SELECTION_CHUNK_CHARS", "900")
)
DEFAULT_RETRIEVAL_QUERY = os.getenv(
    "RCAC_RETRIEVAL_QUERY",
    (
        "final synthesized target products materials synthesized prepared obtained "
        "grown precursor solvent reagent reaction conditions methods chemistry"
    ),
)

SECTION_SELECTION_SYSTEM_PROMPT = (
    "You are selecting evidence chunks from one chemistry paper section. Output valid "
    'JSON only. Use ONLY the provided chunk ids. Return exactly {"chunk_ids":[...]} '
    "with up to TOP_K chunk ids. Prefer chunks most useful for identifying final "
    "products/materials first, then chunks useful for precursors, solvents, reagents, "
    "and metadata. Prefer direct synthesis/procedure evidence over background."
)

STAGE_A_SYSTEM_PROMPT = (
    'You are a strict extraction system for chemistry papers. Output valid JSON only. '
    'Use ONLY provided evidence chunks. Do NOT guess. Return only final synthesized '
    'target products/materials (not precursors, not solvents). Schema: '
    '{ "products":[{"name":"...","evidence_chunks":[...]}] }. '
    'If none, return {"products":[]}.'
)

STAGE_B_SYSTEM_PROMPT = (
    'You are a strict extraction system for chemistry papers. Output valid JSON only. '
    'Use ONLY provided evidence chunks. Do NOT guess. Classify chemicals relative to '
    'given product(s). Schema: {product_context, precursors, solvents, reagents, '
    'metadata, comments}. precursor: contributes elements to product. solvent: liquid '
    'medium. reagent: acids/bases/catalysts/ligands/oxidants/reductants/buffers/'
    'additives/salts/binders/gases. If unsure omit or put into comments.'
)

_CHROMA_CLIENT = None
_CHROMA_COLLECTION = None
_CHROMA_CACHE_KEY: Optional[Tuple[str, str]] = None
_RCAC_CLIENT = None


def build_where(
    paper_id: Optional[str] = None, section: Optional[str] = None
) -> Optional[dict]:
    clauses = []
    if paper_id:
        clauses.append({"paper_id": paper_id})
    if section:
        clauses.append({"section": section})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def parse_sections(sections_available: str) -> List[str]:
    parts = [part.strip() for part in (sections_available or "").split("|") if part.strip()]
    order = ["abstract", "introduction", "methods", "results", "discussion"]
    ordered = [section for section in order if section in parts]
    extras = [section for section in parts if section not in ordered]
    return ordered + extras


def load_manifest_rows(manifest_csv: Optional[str] = None) -> List[Dict[str, str]]:
    manifest_path = manifest_csv or MANIFEST_CSV
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def find_manifest_row(
    pdf_name: str, rows: Sequence[Dict[str, str]]
) -> Dict[str, str]:
    wanted = (pdf_name or "").strip()
    for row in rows:
        if (row.get("paper_name") or "").strip() == wanted:
            return row
    raise ValueError(f"PDF name not found in manifest: {pdf_name}")


class RCACChatClient:
    def __init__(
        self,
        api_url: str,
        api_key: str,
        default_model: str,
        timeout_seconds: float,
        max_retries: int,
        backoff_base_seconds: float,
        backoff_jitter_seconds: float,
        fixed_sleep_seconds: float,
    ) -> None:
        if not api_key:
            raise RuntimeError(
                "GENAI_RCAC_API_KEY is not set. Export it before running this script."
            )
        self.api_url = api_url
        self.api_key = api_key
        self.default_model = default_model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.backoff_base_seconds = backoff_base_seconds
        self.backoff_jitter_seconds = backoff_jitter_seconds
        self.fixed_sleep_seconds = fixed_sleep_seconds

    def _sleep_before_request(self) -> None:
        if self.fixed_sleep_seconds > 0:
            time.sleep(self.fixed_sleep_seconds)

    def _retry_delay(self, attempt_index: int) -> float:
        return (self.backoff_base_seconds * (2 ** attempt_index)) + random.uniform(
            0.0, self.backoff_jitter_seconds
        )

    def _post(self, body: dict) -> dict:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_error = "unknown error"

        for attempt in range(self.max_retries + 1):
            self._sleep_before_request()
            try:
                response = requests.post(
                    self.api_url,
                    headers=headers,
                    json=body,
                    timeout=self.timeout_seconds,
                )
            except requests.RequestException as exc:
                last_error = str(exc)
                if attempt >= self.max_retries:
                    break
                time.sleep(self._retry_delay(attempt))
                continue

            if response.status_code in {429, 500, 502, 503, 504}:
                last_error = f"HTTP {response.status_code}: {response.text[:500]}"
                if attempt >= self.max_retries:
                    break
                time.sleep(self._retry_delay(attempt))
                continue

            if response.status_code != 200:
                raise RuntimeError(
                    f"RCAC API error {response.status_code}: {response.text[:1000]}"
                )

            try:
                return response.json()
            except ValueError as exc:
                last_error = f"Invalid JSON response: {exc}"
                if attempt >= self.max_retries:
                    break
                time.sleep(self._retry_delay(attempt))

        raise RuntimeError(f"RCAC request failed after retries: {last_error}")

    def chat(
        self,
        messages: List[dict],
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1800,
    ) -> dict:
        payload = {
            "model": model or self.default_model,
            "messages": messages,
            "stream": False,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = self._post(payload)
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("RCAC API returned no choices.")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise RuntimeError("RCAC API returned an unexpected message payload.")
        return {"content": content, "raw": data}


def get_rcac_client() -> RCACChatClient:
    global _RCAC_CLIENT
    if _RCAC_CLIENT is None:
        _RCAC_CLIENT = RCACChatClient(
            api_url=GENAI_RCAC_API_URL,
            api_key=os.getenv("GENAI_RCAC_API_KEY", ""),
            default_model=RCAC_MODEL,
            timeout_seconds=RCAC_TIMEOUT_SECONDS,
            max_retries=RCAC_MAX_RETRIES,
            backoff_base_seconds=RCAC_BACKOFF_BASE_SECONDS,
            backoff_jitter_seconds=RCAC_BACKOFF_JITTER_SECONDS,
            fixed_sleep_seconds=RCAC_FIXED_SLEEP_SECONDS,
        )
    return _RCAC_CLIENT


def get_chroma_collection(
    persist_dir: Optional[str] = None,
    collection_name: Optional[str] = None,
):
    global _CHROMA_CLIENT, _CHROMA_COLLECTION, _CHROMA_CACHE_KEY
    chosen_dir = persist_dir or CHROMA_PERSIST_DIR
    chosen_collection = collection_name or CHROMA_COLLECTION_NAME
    cache_key = (chosen_dir, chosen_collection)

    if _CHROMA_COLLECTION is not None and _CHROMA_CACHE_KEY == cache_key:
        return _CHROMA_CLIENT, _CHROMA_COLLECTION

    os.makedirs(chosen_dir, exist_ok=True)
    client = chromadb.PersistentClient(path=chosen_dir)
    try:
        collection = client.get_collection(name=chosen_collection)
    except Exception as exc:
        raise RuntimeError(f"Chroma collection not found: {chosen_collection}") from exc

    _CHROMA_CLIENT = client
    _CHROMA_COLLECTION = collection
    _CHROMA_CACHE_KEY = cache_key
    return client, collection


def extract_json_text(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if not text:
        return ""

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

    try:
        json.loads(text)
        return text
    except Exception:
        pass

    fenced_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced_match:
        return fenced_match.group(1).strip()

    start = text.find("{")
    if start < 0:
        return ""

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]

    return ""


def parse_json_object(raw_text: str) -> dict:
    candidate = extract_json_text(raw_text)
    if not candidate:
        return {}
    try:
        parsed = json.loads(candidate)
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def dedupe_named_items(items: Sequence[dict]) -> List[dict]:
    merged: Dict[str, dict] = {}
    for item in items:
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        key = re.sub(r"\s+", " ", name.lower()).strip()
        if key not in merged:
            merged[key] = {"name": name, "evidence_chunks": []}
        for chunk_id in item.get("evidence_chunks") or []:
            if chunk_id not in merged[key]["evidence_chunks"]:
                merged[key]["evidence_chunks"].append(chunk_id)
    return list(merged.values())


def clean_evidence_chunks(values, valid_chunk_ids: Sequence[str]) -> List[str]:
    valid_set = set(valid_chunk_ids)
    cleaned = []
    for value in values or []:
        chunk_id = str(value).strip()
        if chunk_id and chunk_id in valid_set and chunk_id not in cleaned:
            cleaned.append(chunk_id)
    return cleaned


def normalize_stage_a_output(data: dict, valid_chunk_ids: Sequence[str]) -> dict:
    products = []
    for product in data.get("products") or []:
        if not isinstance(product, dict):
            continue
        name = str(product.get("name") or "").strip()
        if not name:
            continue
        products.append(
            {
                "name": name,
                "evidence_chunks": clean_evidence_chunks(
                    product.get("evidence_chunks"), valid_chunk_ids
                ),
            }
        )
    return {"products": dedupe_named_items(products)}


def empty_stage_b(product_context: Optional[Sequence[str]] = None) -> dict:
    return {
        "product_context": list(product_context or []),
        "precursors": [],
        "solvents": [],
        "reagents": [],
        "metadata": {
            "doi": None,
            "title": None,
            "authors": [],
            "journal": None,
            "year": None,
            "publisher": None,
        },
        "comments": "",
    }


def clean_product_context(
    raw_value, fallback_product_context: Sequence[str]
) -> List[str]:
    if not isinstance(raw_value, list):
        return list(fallback_product_context)
    cleaned = []
    for item in raw_value:
        if isinstance(item, dict):
            name = str(item.get("name") or "").strip()
        else:
            name = str(item).strip()
        if name and name not in cleaned:
            cleaned.append(name)
    return cleaned or list(fallback_product_context)


def clean_named_group(
    raw_items, valid_chunk_ids: Sequence[str]
) -> List[dict]:
    items = []
    if not isinstance(raw_items, list):
        return items
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        items.append(
            {
                "name": name,
                "evidence_chunks": clean_evidence_chunks(
                    item.get("evidence_chunks"), valid_chunk_ids
                ),
            }
        )
    return dedupe_named_items(items)


def normalize_stage_b_output(
    data: dict, valid_chunk_ids: Sequence[str], fallback_product_context: Sequence[str]
) -> dict:
    normalized = empty_stage_b(product_context=fallback_product_context)
    normalized["product_context"] = clean_product_context(
        data.get("product_context"), fallback_product_context
    )
    normalized["precursors"] = clean_named_group(data.get("precursors"), valid_chunk_ids)
    normalized["solvents"] = clean_named_group(data.get("solvents"), valid_chunk_ids)
    normalized["reagents"] = clean_named_group(data.get("reagents"), valid_chunk_ids)

    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    authors = metadata.get("authors")
    normalized["metadata"] = {
        "doi": metadata.get("doi"),
        "title": metadata.get("title"),
        "authors": authors if isinstance(authors, list) else [],
        "journal": metadata.get("journal"),
        "year": metadata.get("year"),
        "publisher": metadata.get("publisher"),
    }
    normalized["comments"] = str(data.get("comments") or "").strip()
    return normalized


def truncate_text(text: str, max_chars: int) -> str:
    compact = re.sub(r"\s+", " ", text or "").strip()
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def fetch_section_chunks(
    pdf_name: str,
    manifest_csv: Optional[str] = None,
    persist_dir: Optional[str] = None,
    collection_name: Optional[str] = None,
) -> Dict[str, List[dict]]:
    rows = load_manifest_rows(manifest_csv=manifest_csv)
    row = find_manifest_row(pdf_name, rows)

    paper_id = (row.get("paper_id") or "").strip()
    if not paper_id:
        raise ValueError(f"paper_id missing in manifest for: {pdf_name}")

    sections = parse_sections(row.get("sections_available", ""))
    if not sections:
        raise ValueError(f"No sections listed in manifest for: {pdf_name}")

    _, collection = get_chroma_collection(
        persist_dir=persist_dir, collection_name=collection_name
    )
    results: Dict[str, List[dict]] = {}

    for section in sections:
        response = collection.get(
            where=build_where(paper_id=paper_id, section=section),
            limit=10000,
            include=["documents", "metadatas"],
        )
        ids = response.get("ids") or []
        documents = response.get("documents") or []
        metadatas = response.get("metadatas") or []

        hits = []
        for chunk_id, document, metadata in zip(ids, documents, metadatas):
            hits.append(
                {
                    "id": chunk_id,
                    "distance": None,
                    "text": document,
                    "metadata": metadata or {},
                    "section": section,
                }
            )
        results[section] = hits

    return results


def select_topk_for_section(
    section: str,
    hits: Sequence[dict],
    top_k: int,
    query_text: str,
    model: Optional[str],
) -> List[dict]:
    if len(hits) <= top_k:
        return list(hits)

    chunk_blocks = []
    for hit in hits:
        chunk_blocks.append(
            {
                "id": hit["id"],
                "text": truncate_text(hit.get("text") or "", DEFAULT_MAX_SELECTION_CHUNK_CHARS),
            }
        )

    user_prompt = (
        f"SECTION: {section}\n"
        f"TOP_K: {top_k}\n"
        f"RETRIEVAL GOAL: {query_text}\n"
        f"CHUNKS:\n{json.dumps(chunk_blocks, ensure_ascii=False)}\n"
    )
    response = get_rcac_client().chat(
        messages=[
            {"role": "system", "content": SECTION_SELECTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        model=model,
        temperature=0.0,
        max_tokens=1200,
    )
    parsed = parse_json_object(response["content"])
    selected_ids = []
    valid_ids = {hit["id"] for hit in hits}
    for chunk_id in parsed.get("chunk_ids") or []:
        chunk_id = str(chunk_id).strip()
        if chunk_id and chunk_id in valid_ids and chunk_id not in selected_ids:
            selected_ids.append(chunk_id)
        if len(selected_ids) >= top_k:
            break

    if not selected_ids:
        return list(hits[:top_k])

    selected_lookup = {hit["id"]: hit for hit in hits}
    ordered = [selected_lookup[chunk_id] for chunk_id in selected_ids if chunk_id in selected_lookup]
    if len(ordered) < top_k:
        for hit in hits:
            if hit["id"] not in selected_ids:
                ordered.append(hit)
            if len(ordered) >= top_k:
                break
    return ordered[:top_k]


def retrieve_topk_per_section(
    pdf_name: str,
    top_k: int = DEFAULT_TOP_K,
    query_text: Optional[str] = None,
    model: Optional[str] = None,
    manifest_csv: Optional[str] = None,
    persist_dir: Optional[str] = None,
    collection_name: Optional[str] = None,
) -> Dict[str, List[dict]]:
    all_hits_by_section = fetch_section_chunks(
        pdf_name=pdf_name,
        manifest_csv=manifest_csv,
        persist_dir=persist_dir,
        collection_name=collection_name,
    )
    selected_hits = {}
    for section, hits in all_hits_by_section.items():
        selected_hits[section] = select_topk_for_section(
            section=section,
            hits=hits,
            top_k=top_k,
            query_text=query_text or DEFAULT_RETRIEVAL_QUERY,
            model=model,
        )
    return selected_hits


def flatten_unique_hits(results_by_section: Dict[str, List[dict]]) -> List[dict]:
    seen = set()
    ordered_hits = []
    for section, hits in results_by_section.items():
        for hit in hits:
            chunk_id = str(hit.get("id") or "").strip()
            if not chunk_id or chunk_id in seen:
                continue
            seen.add(chunk_id)
            enriched = dict(hit)
            enriched["section"] = enriched.get("section") or section
            ordered_hits.append(enriched)
    return ordered_hits


def build_evidence_blob(
    results_by_section: Dict[str, List[dict]],
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> Tuple[str, List[str]]:
    blocks = []
    used = 0
    valid_chunk_ids = []
    for hit in flatten_unique_hits(results_by_section):
        chunk_id = str(hit.get("id") or "").strip()
        text = str(hit.get("text") or "").strip()
        section = str(hit.get("section") or "").strip()
        if not chunk_id or not text:
            continue
        block = f"[CHUNK {chunk_id}]\nSECTION: {section}\n{text}\n"
        if used + len(block) > max_chars:
            break
        used += len(block)
        blocks.append(block)
        valid_chunk_ids.append(chunk_id)
    return "\n".join(blocks).strip(), valid_chunk_ids


def run_stage_a(
    results_by_section: Dict[str, List[dict]],
    model: Optional[str] = None,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> dict:
    evidence_blob, valid_chunk_ids = build_evidence_blob(
        results_by_section, max_chars=max_context_chars
    )
    if not evidence_blob:
        return {"products": []}

    user_prompt = (
        "Use the evidence chunks below from one chemistry paper.\n"
        "Return JSON only.\n\n"
        f"EVIDENCE CHUNKS:\n{evidence_blob}\n"
    )
    response = get_rcac_client().chat(
        messages=[
            {"role": "system", "content": STAGE_A_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        model=model,
        temperature=0.0,
        max_tokens=1200,
    )
    return normalize_stage_a_output(
        parse_json_object(response["content"]), valid_chunk_ids
    )


def run_stage_b(
    results_by_section: Dict[str, List[dict]],
    stage_a_products: dict,
    model: Optional[str] = None,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> dict:
    evidence_blob, valid_chunk_ids = build_evidence_blob(
        results_by_section, max_chars=max_context_chars
    )
    product_context = [
        product["name"]
        for product in stage_a_products.get("products", [])
        if isinstance(product, dict) and str(product.get("name") or "").strip()
    ]

    if not evidence_blob:
        return empty_stage_b(product_context=product_context)

    user_prompt = (
        "Given the extracted product list below, classify other chemicals relative to "
        "those products using only the evidence.\n"
        "Set product_context to the provided product names.\n"
        "Return JSON only.\n\n"
        f"PRODUCTS:\n{json.dumps(stage_a_products, ensure_ascii=False)}\n\n"
        f"EVIDENCE CHUNKS:\n{evidence_blob}\n"
    )
    response = get_rcac_client().chat(
        messages=[
            {"role": "system", "content": STAGE_B_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        model=model,
        temperature=0.0,
        max_tokens=1800,
    )
    return normalize_stage_b_output(
        parse_json_object(response["content"]),
        valid_chunk_ids,
        product_context,
    )


def run_two_stage(
    pdf_name: str,
    top_k: int = DEFAULT_TOP_K,
    query_text: Optional[str] = None,
    model: Optional[str] = None,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    manifest_csv: Optional[str] = None,
    persist_dir: Optional[str] = None,
    collection_name: Optional[str] = None,
) -> dict:
    results_by_section = retrieve_topk_per_section(
        pdf_name=pdf_name,
        top_k=top_k,
        query_text=query_text,
        model=model,
        manifest_csv=manifest_csv,
        persist_dir=persist_dir,
        collection_name=collection_name,
    )
    stage_a = run_stage_a(
        results_by_section=results_by_section,
        model=model,
        max_context_chars=max_context_chars,
    )
    stage_b = run_stage_b(
        results_by_section=results_by_section,
        stage_a_products=stage_a,
        model=model,
        max_context_chars=max_context_chars,
    )
    return {
        "retrieved": results_by_section,
        "stage_a": stage_a,
        "stage_b": stage_b,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pdf", required=True, help="Exact paper_name value from ./papers_manifest.csv"
    )
    parser.add_argument("--k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--model", default=RCAC_MODEL)
    parser.add_argument("--max-context-chars", type=int, default=DEFAULT_MAX_CONTEXT_CHARS)
    parser.add_argument("--query", default=DEFAULT_RETRIEVAL_QUERY)
    args = parser.parse_args()

    result = run_two_stage(
        pdf_name=args.pdf,
        top_k=args.k,
        query_text=args.query,
        model=args.model,
        max_context_chars=args.max_context_chars,
    )
    print(json.dumps(result["stage_a"], ensure_ascii=False, indent=2))
    print()
    print(json.dumps(result["stage_b"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
