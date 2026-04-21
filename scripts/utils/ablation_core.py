#!/usr/bin/env python3
"""
Shared implementation for the chunking ablation study.

Design goals:
- Keep the top-level experiment entrypoints tiny and readable.
- Reuse the repo's existing semantics where possible:
  - OpenAI embedding model defaults to text-embedding-3-small.
  - OpenAI chat model defaults to gpt-4.1-mini.
  - Section-aware chunking follows the existing heuristic pipeline.
  - Agentic mode means dynamic top-k plus section/query refinement retries.
- Write all new study artifacts under scripts/ablation_outputs so the existing repo
  state remains untouched.
"""

from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import re
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import chromadb
import fitz
import tiktoken
from chromadb.utils import embedding_functions
from openai import OpenAI


# ---------------------------------------------------------------------------
# Paths and global defaults
# ---------------------------------------------------------------------------

SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
PDF_DIR = os.path.join(REPO_ROOT, "data", "papers")
GT_CSV = os.path.join(REPO_ROOT, "New Microsoft Excel Worksheet.xlsx - Sheet1.csv")

ABLATION_ROOT = os.path.join(SCRIPTS_DIR, "ablation_outputs")
INDEX_ROOT = os.path.join(ABLATION_ROOT, "indexes")
RESULTS_ROOT = os.path.join(ABLATION_ROOT, "results")
SUMMARY_CSV = os.path.join(ABLATION_ROOT, "ablation_summary.csv")
SUMMARY_MD = os.path.join(ABLATION_ROOT, "ablation_summary.md")

OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")

TOKENIZER_NAME = "cl100k_base"
DEFAULT_CHUNK_TOKENS = 700
DEFAULT_OVERLAP_TOKENS = 100
DEFAULT_TOP_K = 6
DEFAULT_MAX_RETRIES = 1
DEFAULT_MAX_TOP_K = 30
DEFAULT_MAX_CONTEXT_CHARS = 12000

TAGGED_QUERY = (
    "Extract ALL chemicals used or synthesized in this paper and classify each as "
    "product, precursor, solvent, or reagent. If unclear, classify as other."
)

CANONICAL_SECTIONS = [
    "abstract",
    "introduction",
    "methods",
    "results",
    "discussion",
]

SECTION_SYNONYMS = {
    "abstract": ["abstract", "summary"],
    "introduction": ["introduction", "background", "related work"],
    "methods": [
        "methods",
        "materials and methods",
        "methodology",
        "experimental",
        "experimental section",
        "experimental details",
        "materials",
        "computational methods",
    ],
    "results": ["results", "findings", "evaluation", "results and discussion"],
    "discussion": [
        "discussion",
        "discussion and conclusions",
        "conclusion",
        "conclusions",
        "summary and outlook",
        "outlook",
        "future work",
    ],
}

SUBSCRIPT_TRANSLATION = str.maketrans(
    {
        "₀": "0",
        "₁": "1",
        "₂": "2",
        "₃": "3",
        "₄": "4",
        "₅": "5",
        "₆": "6",
        "₇": "7",
        "₈": "8",
        "₉": "9",
        "₊": "+",
        "₋": "-",
        "₍": "(",
        "₎": ")",
    }
)
SUPERSCRIPT_TRANSLATION = str.maketrans(
    {
        "⁰": "0",
        "¹": "1",
        "²": "2",
        "³": "3",
        "⁴": "4",
        "⁵": "5",
        "⁶": "6",
        "⁷": "7",
        "⁸": "8",
        "⁹": "9",
        "⁺": "+",
        "⁻": "-",
        "⁽": "(",
        "⁾": ")",
    }
)
SYNONYM_MAP = {
    "ipa": "isopropyl alcohol",
    "isopropyl alcohol": "isopropyl alcohol",
    "di water": "deionized water",
    "deionized water": "deionized water",
}
SOLVENT_TERMS = [
    "water",
    "deionized water",
    "di water",
    "ultrapure water",
    "ethanol",
    "absolute ethanol",
    "methanol",
    "isopropyl alcohol",
    "ipa",
    "dmf",
    "dmac",
    "dma",
    "nmp",
    "acetone",
    "butanol",
    "acetonitrile",
    "toluene",
    "chloroform",
]

ENCODER = tiktoken.get_encoding(TOKENIZER_NAME)
OPENAI_CLIENT: Optional[OpenAI] = None
REACTION_CACHE: Dict[str, Tuple[List[dict], str]] = {}
JUDGE_CACHE: Dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExperimentConfig:
    """Small config object that keeps each experiment explicit and readable."""

    name: str
    description: str
    chunking_mode: str
    embedding_backend: str
    agentic_dynamic_k: bool
    fixed_top_k: int = DEFAULT_TOP_K
    max_retries: int = DEFAULT_MAX_RETRIES
    max_top_k: int = DEFAULT_MAX_TOP_K
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS

    def index_key(self) -> str:
        # Agentic and fixed-k section-aware experiments intentionally share the same
        # index because only the retrieval loop changes, not the stored chunks.
        return f"{self.chunking_mode}_{self.embedding_backend}"


@dataclass
class PageText:
    page_num: int
    text: str


@dataclass
class ChunkRecord:
    chunk_id: str
    paper_id: str
    section: str
    text: str
    source: str = "body"


# ---------------------------------------------------------------------------
# OpenAI / LLM helpers
# ---------------------------------------------------------------------------


def require_openai_api_key() -> str:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Export it before running the ablation study."
        )
    return api_key


def get_openai_client() -> OpenAI:
    global OPENAI_CLIENT
    if OPENAI_CLIENT is None:
        OPENAI_CLIENT = OpenAI(api_key=require_openai_api_key())
    return OPENAI_CLIENT


def chat_json(system_prompt: str, user_prompt: str, model: str = OPENAI_CHAT_MODEL) -> dict:
    """
    Small wrapper for strict JSON chat responses.

    The ablation study uses the chat model for:
    - section-wise tagged extraction
    - GT cleanup for reaction_conditions
    - borderline match judging
    - agentic dynamic-k planning
    """

    response = get_openai_client().chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )
    return parse_json_object(response.choices[0].message.content or "")


def parse_json_object(raw_text: str) -> dict:
    """Tolerant JSON parser that handles occasional Markdown fences."""

    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Chunking helpers
# ---------------------------------------------------------------------------


def extract_pdf_pages(pdf_path: str) -> List[PageText]:
    """Read PDF text page-by-page with PyMuPDF."""

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    document = fitz.open(pdf_path)
    pages = []
    for page_index in range(len(document)):
        page = document[page_index]
        text = page.get_text("text").replace("\u00ad", "")
        pages.append(PageText(page_num=page_index + 1, text=text))
    document.close()
    return pages


def normalize_heading(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"[^a-z0-9 &\-]", "", text)


def map_to_canonical(heading: str) -> Optional[str]:
    normalized = normalize_heading(heading)
    if not normalized:
        return None
    for canonical, synonyms in SECTION_SYNONYMS.items():
        for synonym in synonyms:
            synonym_normalized = normalize_heading(synonym)
            if (
                normalized == synonym_normalized
                or normalized.startswith(synonym_normalized + " ")
                or synonym_normalized in normalized
            ):
                return canonical
    return None


def looks_like_heading(line: str) -> bool:
    raw = line.strip()
    if not raw or len(raw) > 90:
        return False
    if re.search(r"(doi:|http|www\.|@|copyright)", raw.lower()):
        return False
    if re.match(r"^\s*\d+(\.\d+)*\s*[\.\)]\s+[A-Za-z]", raw):
        return True
    letters = re.sub(r"[^A-Za-z]", "", raw)
    if letters and letters.isupper() and 4 <= len(letters) <= 30:
        return True
    words = raw.split()
    if 1 <= len(words) <= 8:
        starts_upper = sum(1 for word in words if word[:1].isupper())
        if starts_upper / max(1, len(words)) >= 0.6:
            if not re.match(r"^(table|figure)\s+\d+", raw, flags=re.IGNORECASE):
                return True
    return False


def clean_heading(line: str) -> str:
    text = line.strip()
    text = re.sub(r"^\s*\d+(\.\d+)*\s*[\.\)]\s*", "", text)
    return text.strip(" :.-\t").strip()


def detect_headings(pages: Sequence[PageText]) -> List[dict]:
    found = []
    for page in pages:
        lines = page.text.splitlines()
        for line_index, line in enumerate(lines):
            if not looks_like_heading(line):
                continue
            cleaned = clean_heading(line)
            canonical = map_to_canonical(cleaned)
            if canonical is None:
                continue
            found.append(
                {
                    "page": page.page_num,
                    "line_idx": line_index,
                    "raw": line.strip(),
                    "clean": cleaned,
                    "canonical": canonical,
                }
            )

    deduped = []
    last_seen = {}
    for heading in sorted(found, key=lambda item: (item["page"], item["line_idx"])):
        key = (heading["canonical"], normalize_heading(heading["clean"]))
        previous = last_seen.get(key)
        if previous and (heading["page"] - previous["page"] <= 1):
            continue
        deduped.append(heading)
        last_seen[key] = heading
    return deduped


def build_section_buckets(pages: Sequence[PageText]) -> Dict[str, str]:
    """
    Recreates the repo's section-aware strategy:
    detect canonical headings, slice text between them, then token-chunk within each
    canonical bucket.
    """

    headings = detect_headings(pages)
    if not headings:
        full_text = "\n\n".join(page.text for page in pages).strip()
        return {"discussion": full_text} if full_text else {}

    page_lines = {page.page_num: page.text.splitlines() for page in pages}
    headings_sorted = sorted(headings, key=lambda item: (item["page"], item["line_idx"]))
    end_marker = {
        "page": pages[-1].page_num,
        "line_idx": len(page_lines[pages[-1].page_num]),
        "clean": "__END__",
        "canonical": None,
    }
    headings_sorted.append(end_marker)

    buckets = {section: [] for section in CANONICAL_SECTIONS}

    for index in range(len(headings_sorted) - 1):
        heading = headings_sorted[index]
        next_heading = headings_sorted[index + 1]
        canonical = heading["canonical"]
        if canonical is None:
            continue

        collected = []
        for page_num in range(heading["page"], next_heading["page"] + 1):
            lines = page_lines.get(page_num, [])
            if page_num == heading["page"] and page_num == next_heading["page"]:
                collected.extend(lines[heading["line_idx"] + 1 : next_heading["line_idx"]])
            elif page_num == heading["page"]:
                collected.extend(lines[heading["line_idx"] + 1 :])
            elif page_num == next_heading["page"]:
                collected.extend(lines[: next_heading["line_idx"]])
            else:
                collected.extend(lines)

        text = "\n".join(collected).strip()
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        if len(text) < 50:
            continue

        if normalize_heading(heading["clean"]) == "results and discussion":
            buckets["results"].append(text)
            buckets["discussion"].append(text)
        else:
            buckets[canonical].append(text)

    if not buckets["abstract"] and pages:
        guess = pages[0].text[:2500].strip()
        if guess:
            buckets["abstract"].append(guess)

    output = {}
    for section, parts in buckets.items():
        joined = "\n\n".join(part.strip() for part in parts if part.strip()).strip()
        if joined:
            output[section] = joined
    return output


def build_naive_bucket(pages: Sequence[PageText]) -> Dict[str, str]:
    full_text = "\n\n".join(page.text for page in pages).strip()
    return {"body": full_text} if full_text else {}


def chunk_text_tokens(
    text: str, chunk_tokens: int, overlap_tokens: int
) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    tokens = ENCODER.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_tokens, len(tokens))
        chunk_text = ENCODER.decode(tokens[start:end]).strip()
        if chunk_text:
            chunks.append(chunk_text)
        if end == len(tokens):
            break
        start = max(0, end - overlap_tokens)
    return chunks


def paper_id_from_file(pdf_path: str) -> str:
    stat = os.stat(pdf_path)
    payload = f"{os.path.basename(pdf_path)}|{stat.st_size}|{int(stat.st_mtime)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_chunk_records(pdf_path: str, config: ExperimentConfig) -> Tuple[str, Dict[str, str], List[ChunkRecord]]:
    pages = extract_pdf_pages(pdf_path)
    if config.chunking_mode == "section":
        buckets = build_section_buckets(pages)
    elif config.chunking_mode == "naive":
        buckets = build_naive_bucket(pages)
    else:
        raise ValueError(f"Unsupported chunking mode: {config.chunking_mode}")

    paper_id = paper_id_from_file(pdf_path)
    records: List[ChunkRecord] = []
    for section, text in buckets.items():
        chunks = chunk_text_tokens(
            text=text,
            chunk_tokens=config.chunk_tokens,
            overlap_tokens=config.overlap_tokens,
        )
        for index, chunk_text in enumerate(chunks):
            records.append(
                ChunkRecord(
                    chunk_id=f"{paper_id}:{section}:{index}",
                    paper_id=paper_id,
                    section=section,
                    text=chunk_text,
                )
            )
    return paper_id, buckets, records


# ---------------------------------------------------------------------------
# Chroma helpers
# ---------------------------------------------------------------------------


def sanitize_metadata(metadata: dict) -> dict:
    clean = {}
    for key, value in metadata.items():
        if value is None or isinstance(value, (str, int, float, bool)):
            clean[key] = value
        else:
            clean[key] = str(value)
    return clean


def experiment_paths(config: ExperimentConfig) -> dict:
    index_dir = os.path.join(INDEX_ROOT, config.index_key())
    result_dir = os.path.join(RESULTS_ROOT, config.name)
    return {
        "index_dir": index_dir,
        "chroma_dir": os.path.join(index_dir, "chroma"),
        "manifest_csv": os.path.join(index_dir, "manifest.csv"),
        "result_dir": result_dir,
        "per_paper_csv": os.path.join(result_dir, f"{config.name}_per_paper.csv"),
        "summary_json": os.path.join(result_dir, f"{config.name}_summary.json"),
    }


def get_embedding_function(config: ExperimentConfig):
    if config.embedding_backend == "openai":
        return embedding_functions.OpenAIEmbeddingFunction(
            api_key=require_openai_api_key(),
            model_name=OPENAI_EMBED_MODEL,
        )
    if config.embedding_backend == "chroma_default":
        return embedding_functions.DefaultEmbeddingFunction()
    raise ValueError(f"Unsupported embedding backend: {config.embedding_backend}")


def get_collection(config: ExperimentConfig):
    paths = experiment_paths(config)
    os.makedirs(paths["chroma_dir"], exist_ok=True)
    client = chromadb.PersistentClient(path=paths["chroma_dir"])
    collection = client.get_or_create_collection(
        name=f"ablation_{config.index_key()}",
        embedding_function=get_embedding_function(config),
        metadata={"hnsw:space": "cosine"},
    )
    return client, collection


def load_manifest_rows(manifest_csv: str) -> List[Dict[str, str]]:
    with open(manifest_csv, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def find_manifest_row(pdf_name: str, rows: Sequence[Dict[str, str]]) -> Dict[str, str]:
    wanted = (pdf_name or "").strip()
    for row in rows:
        if (row.get("paper_name") or "").strip() == wanted:
            return row
    raise ValueError(f"PDF name not found in manifest: {pdf_name}")


def parse_sections(sections_available: str) -> List[str]:
    parts = [part.strip() for part in (sections_available or "").split("|") if part.strip()]
    ordered = [section for section in CANONICAL_SECTIONS if section in parts]
    extras = [section for section in parts if section not in ordered]
    return ordered + extras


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


def collection_has_rows(config: ExperimentConfig) -> bool:
    try:
        _, collection = get_collection(config)
        return collection.count() > 0
    except Exception:
        return False


def ensure_index_built(config: ExperimentConfig, rebuild: bool = False) -> dict:
    """
    Build or reuse the experiment-specific index.

    Indexes are shared by experiments that only differ in retrieval strategy
    (fixed-k vs agentic dynamic-k) but use the same chunking + embedding backend.
    """

    paths = experiment_paths(config)
    os.makedirs(paths["index_dir"], exist_ok=True)

    if (
        not rebuild
        and os.path.exists(paths["manifest_csv"])
        and collection_has_rows(config)
    ):
        return paths

    client, _ = get_collection(config)
    try:
        client.delete_collection(name=f"ablation_{config.index_key()}")
    except Exception:
        pass
    _, collection = get_collection(config)

    pdf_paths = sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf")))
    manifest_rows = []

    for pdf_path in pdf_paths:
        paper_name = os.path.basename(pdf_path)
        indexed_at = datetime.now(timezone.utc).isoformat()
        error = ""

        try:
            paper_id, buckets, records = build_chunk_records(pdf_path, config)
            ids = [record.chunk_id for record in records]
            documents = [record.text for record in records]
            metadatas = [
                sanitize_metadata(
                    {
                        "paper_id": record.paper_id,
                        "section": record.section,
                        "source": record.source,
                    }
                )
                for record in records
            ]
            collection.delete(where={"paper_id": paper_id})
            if ids:
                collection.add(ids=ids, documents=documents, metadatas=metadatas)
            sections_available = "|".join(buckets.keys())
        except Exception as exc:
            paper_id = ""
            sections_available = ""
            error = str(exc)

        manifest_rows.append(
            {
                "paper_name": paper_name,
                "paper_id": paper_id,
                "sections_available": sections_available,
                "pdf_path": pdf_path,
                "indexed_at": indexed_at,
                "error": error,
            }
        )

    with open(paths["manifest_csv"], "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "paper_name",
                "paper_id",
                "sections_available",
                "pdf_path",
                "indexed_at",
                "error",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    return paths


# ---------------------------------------------------------------------------
# Retrieval and extraction helpers
# ---------------------------------------------------------------------------


def retrieve_topk_per_section(
    config: ExperimentConfig,
    pdf_name: str,
    query_text: str,
    top_k: int,
    manifest_csv: str,
) -> Dict[str, List[dict]]:
    rows = load_manifest_rows(manifest_csv)
    row = find_manifest_row(pdf_name, rows)
    paper_id = (row.get("paper_id") or "").strip()
    if not paper_id:
        raise ValueError(f"paper_id missing in manifest for: {pdf_name}")

    _, collection = get_collection(config)
    sections = parse_sections(row.get("sections_available", ""))

    results = {}
    for section in sections:
        response = collection.query(
            query_texts=[query_text],
            n_results=top_k,
            where=build_where(paper_id=paper_id, section=section),
        )
        hits = []
        ids = response.get("ids", [[]])[0]
        documents = response.get("documents", [[]])[0]
        metadatas = response.get("metadatas", [[]])[0]
        distances = response.get("distances", [[]])[0]
        for chunk_id, document, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            hits.append(
                {
                    "id": chunk_id,
                    "distance": distance,
                    "text": document,
                    "metadata": metadata or {},
                }
            )
        results[section] = hits
    return results


def evidence_blob(hits: Sequence[dict], max_chars: int = DEFAULT_MAX_CONTEXT_CHARS) -> str:
    parts = []
    used = 0
    for hit in hits:
        chunk_id = hit["id"]
        text = (hit.get("text") or "").strip()
        block = f"\n[CHUNK {chunk_id}]\n{text}\n"
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n".join(parts).strip()


def section_wise_tagged_extract_with_llm(
    results_by_section: Dict[str, List[dict]],
    model: str = OPENAI_CHAT_MODEL,
) -> Dict[str, dict]:
    """
    This is the core extraction task used across all six arms of the study.

    Keeping the extraction prompt fixed makes the comparison focus on chunking and
    retrieval differences rather than prompt differences.
    """

    per_section_json: Dict[str, dict] = {}
    system_prompt = (
        "You are a strict information extraction system for chemistry papers.\n"
        "You MUST output valid JSON and NOTHING else.\n"
        "Use ONLY the provided evidence chunks. Do NOT guess.\n"
        "Every extracted item must have:\n"
        "  - name: exact string as written\n"
        '  - tag: one of {"product","precursor","solvent","reagent","other"}\n'
        "  - evidence_chunks: list of chunk ids supporting the item\n"
        'If uncertain about tag, use "other".\n'
        "Deduplicate identical chemicals within the section.\n"
    )

    for section, hits in results_by_section.items():
        if not hits:
            per_section_json[section] = {"section": section, "items": []}
            continue

        user_prompt = (
            f"SECTION: {section}\n"
            "TASK:\n"
            "Extract ALL chemicals mentioned in the evidence and classify each as:\n"
            "- product: final synthesized target material(s)\n"
            "- precursor: starting material that contributes elements to product\n"
            "- solvent: liquids used as solvent\n"
            "- reagent: additives, acids/bases, catalysts, ligands, buffers,\n"
            "  oxidants/reductants, binders, gases, etc.\n"
            "- other: chemical mentioned but role is unclear\n\n"
            "Return JSON exactly in this schema:\n"
            "{\n"
            f'  "section": "{section}",\n'
            '  "items": [\n'
            '    {"name": "<string>", "tag": "<product|precursor|solvent|reagent|other>", "evidence_chunks": ["<chunk_id>", ...]}\n'
            "  ]\n"
            "}\n\n"
            f"EVIDENCE:\n{evidence_blob(hits)}\n"
        )
        parsed = chat_json(system_prompt, user_prompt, model=model)
        if not parsed or "items" not in parsed:
            parsed = {"section": section, "items": []}
        per_section_json[section] = parsed

    merge_system = (
        "You consolidate extraction results from multiple paper sections.\n"
        "Output valid JSON only.\n"
        "Rules:\n"
        "- Merge items across sections.\n"
        "- Deduplicate by chemical name (normalize unicode subscripts, whitespace, dot symbols).\n"
        "- If the same chemical appears with different tags, choose the best-supported tag.\n"
        '- If ambiguous, tag it as "other" and keep all evidence_chunks.\n'
        "- Do NOT invent items.\n"
        'Schema: { "items": [ {"name":"...","tag":"...","evidence_chunks":["..."]} ] }\n'
    )
    merge_user = (
        "SECTION JSON OUTPUTS:\n"
        + "\n\n".join(
            f"[{section}]\n{json.dumps(payload, ensure_ascii=False)}"
            for section, payload in per_section_json.items()
        )
        + "\n\nReturn merged JSON now."
    )
    merged = chat_json(merge_system, merge_user, model=model)
    if not merged or "items" not in merged:
        merged = {"items": []}
    return {"per_section": per_section_json, "merged": merged}


def filter_sections(
    results_by_section: Dict[str, List[dict]], sections: Sequence[str]
) -> Dict[str, List[dict]]:
    if not sections or list(sections) == ["all"]:
        return results_by_section
    wanted = {section.lower() for section in sections}
    return {
        section: hits
        for section, hits in results_by_section.items()
        if section.lower() in wanted
    }


def judge_tagged_answer_and_plan_retry(
    query: str,
    merged_items: dict,
    per_section_items: Dict[str, dict],
    available_sections: Sequence[str],
    current_top_k: int,
    attempt: int,
    max_top_k: int,
    model: str = OPENAI_CHAT_MODEL,
) -> dict:
    system_prompt = (
        "You are a strict QA judge for a retrieval-augmented chemistry extraction system.\n"
        "You will be given the original extraction query, the section-wise extraction "
        "JSON, and the merged paper-level extraction JSON.\n"
        "Your job:\n"
        "1) Decide if the merged extraction is acceptable.\n"
        "2) If not acceptable, plan the NEXT retrieval attempt.\n"
        "Rules:\n"
        "- The query asks for ALL relevant chemicals, so prefer comprehensive coverage.\n"
        "- If evidence likely exists in methods/results but coverage seems thin, retry.\n"
        "- next_sections must be chosen from the available sections or ['all'].\n"
        "- next_top_k must be between 4 and max_top_k.\n"
        "- If retrying, prefer changing something: broaden sections, increase top_k, "
        "or rewrite the query.\n"
        "Output valid JSON with keys: acceptable, reason, next_sections, next_top_k, query_rewrite.\n"
    )
    user_prompt = (
        f"Query: {query}\n"
        f"Attempt: {attempt}\n"
        f"Current top_k: {current_top_k}\n"
        f"Available sections: {list(available_sections)}\n"
        f"max_top_k: {max_top_k}\n\n"
        f"Section-wise JSON:\n{json.dumps(per_section_items, ensure_ascii=False)}\n\n"
        f"Merged JSON:\n{json.dumps(merged_items, ensure_ascii=False)}\n"
    )
    plan = chat_json(system_prompt, user_prompt, model=model)
    if not plan:
        plan = {}
    acceptable = bool(plan.get("acceptable", False))
    next_sections = plan.get("next_sections", ["all"])
    if not isinstance(next_sections, list) or not next_sections:
        next_sections = ["all"]
    normalized_sections = [str(section).lower().strip() for section in next_sections]
    if normalized_sections != ["all"]:
        available = {section.lower() for section in available_sections}
        normalized_sections = [
            section for section in normalized_sections if section in available
        ]
        if not normalized_sections:
            normalized_sections = ["all"]
    try:
        next_top_k = int(plan.get("next_top_k", max(current_top_k + 6, 12)))
    except Exception:
        next_top_k = max(current_top_k + 6, 12)
    next_top_k = max(4, min(max_top_k, next_top_k))
    query_rewrite = plan.get("query_rewrite")
    if query_rewrite is not None:
        query_rewrite = str(query_rewrite).strip() or None
    return {
        "acceptable": acceptable,
        "reason": str(plan.get("reason", "")),
        "next_sections": normalized_sections,
        "next_top_k": next_top_k,
        "query_rewrite": query_rewrite,
    }


def agentic_tagged_answer(
    config: ExperimentConfig,
    pdf_name: str,
    query: str,
    manifest_csv: str,
    model: str = OPENAI_CHAT_MODEL,
) -> dict:
    attempts = []
    current_top_k = config.fixed_top_k
    current_query = query
    current_sections = ["all"]

    for attempt in range(1, config.max_retries + 2):
        all_sections_results = retrieve_topk_per_section(
            config=config,
            pdf_name=pdf_name,
            query_text=current_query,
            top_k=current_top_k,
            manifest_csv=manifest_csv,
        )
        available_sections = list(all_sections_results.keys())
        filtered_results = filter_sections(all_sections_results, current_sections)
        extracted = section_wise_tagged_extract_with_llm(filtered_results, model=model)
        judge = judge_tagged_answer_and_plan_retry(
            query=query,
            merged_items=extracted["merged"],
            per_section_items=extracted["per_section"],
            available_sections=available_sections,
            current_top_k=current_top_k,
            attempt=attempt,
            max_top_k=config.max_top_k,
            model=model,
        )
        attempts.append(
            {
                "attempt": attempt,
                "top_k": current_top_k,
                "sections": current_sections,
                "used_query": current_query,
                "merged": extracted["merged"],
                "per_section": extracted["per_section"],
                "judge": judge,
            }
        )
        if judge["acceptable"]:
            return {"merged": extracted["merged"], "attempts": attempts}
        if attempt >= config.max_retries + 1:
            break
        current_sections = judge["next_sections"]
        current_top_k = judge["next_top_k"]
        current_query = judge["query_rewrite"] or current_query

    return {
        "merged": attempts[-1]["merged"] if attempts else {"items": []},
        "attempts": attempts,
    }


# ---------------------------------------------------------------------------
# GT loading and evaluation helpers
# ---------------------------------------------------------------------------


def sniff_delimiter(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        sample = handle.read(4096)
    return "\t" if sample.count("\t") > sample.count(",") else ","


def load_gt_rows(gt_csv: str = GT_CSV) -> List[Dict[str, str]]:
    with open(gt_csv, "r", encoding="utf-8", errors="ignore", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=sniff_delimiter(gt_csv)))


def normalize_filename_key(name: str) -> str:
    text = str(name or "").strip().lower()
    text = re.sub(r"\.(pdf|docx|doc|txt|csv)$", "", text)
    while re.search(r"\s*\([^)]*\)\s*$", text):
        text = re.sub(r"\s*\([^)]*\)\s*$", "", text).strip()
    text = text.replace("_", " ")
    text = text.replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", text).strip()


def filename_matches(gt_filename: str, pdf_name: str) -> bool:
    gt_key = normalize_filename_key(gt_filename)
    pdf_key = normalize_filename_key(pdf_name)
    if not gt_key or not pdf_key:
        return False
    return gt_key == pdf_key or gt_key in pdf_key or pdf_key in gt_key


def normalize_name(name: str) -> str:
    text = str(name or "")
    text = text.translate(SUBSCRIPT_TRANSLATION).translate(SUPERSCRIPT_TRANSLATION)
    text = text.replace("·", ".").replace("⋅", ".").replace("•", ".")
    text = text.replace("–", "-").replace("—", "-")
    text = re.sub(r"\s+", " ", text.lower().strip())
    return SYNONYM_MAP.get(text, text)


def split_simple_list(value: str) -> List[str]:
    if not value:
        return []
    text = str(value).strip().strip('"').replace("\n", " ")
    text = re.sub(r"^\((.*)\)$", r"\1", text)
    parts = re.split(r"\s*[,;]\s*", text)
    cleaned = []
    for part in parts:
        candidate = re.sub(r"^(and|or)\s+", "", part.strip(), flags=re.IGNORECASE)
        if candidate:
            cleaned.append(candidate)
    return cleaned


def dedupe_items(items: Iterable[dict]) -> List[dict]:
    seen = set()
    deduped = []
    for item in items:
        name = str(item.get("name") or "").strip()
        tag = str(item.get("tag") or "").strip()
        key = (normalize_name(name), tag)
        if not key[0] or not tag or key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def heuristic_extract_reaction_items(text: str) -> List[dict]:
    lowered = text.lower()
    items = []
    for term in SOLVENT_TERMS:
        if re.search(r"\b" + re.escape(term.lower()) + r"\b", lowered):
            items.append({"name": term, "tag": "solvent", "source": "gt_reaction_conditions"})

    formula_matches = re.findall(
        r"\b(?:[A-Z][a-z]?\d*(?:[A-Z][a-z]?\d*)*(?:[\.\-·][A-Za-z0-9\(\)\[\]]+)*)\b",
        text,
    )
    for match in formula_matches:
        if len(match.strip()) < 2 or not any(char.isalpha() for char in match):
            continue
        normalized = normalize_name(match)
        tag = "solvent" if normalized in SYNONYM_MAP.values() else "reagent"
        items.append({"name": match.strip(), "tag": tag, "source": "gt_reaction_conditions"})
    return dedupe_items(items)


def llm_tag_chemicals_from_text(text: str, model: str = OPENAI_CHAT_MODEL) -> Tuple[List[dict], str]:
    cached = REACTION_CACHE.get(text)
    if cached is not None:
        return cached
    if not text or not text.strip():
        REACTION_CACHE[text] = ([], "")
        return REACTION_CACHE[text]

    system_prompt = (
        "You are extracting chemicals from a chemistry methods/procedure text.\n"
        "Output JSON only.\n"
        "Extract ONLY chemical substances/materials (not temperatures, times, instruments).\n"
        "Classify each as one of: solvent, reagent, other.\n"
        "Rules:\n"
        "- solvent: liquids used as solvent (water, ethanol, IPA, DMF, etc.)\n"
        "- reagent: acids/bases, catalysts, ligands, buffers, gases, additives,\n"
        "  oxidants/reductants, binders, salts used in procedure\n"
        "- other: chemical mentioned but unclear role\n"
        'Schema: {"items":[{"name":"...","tag":"solvent|reagent|other"}]}\n'
    )
    parsed = chat_json(system_prompt, f"TEXT:\n{text}\n", model=model)
    items = []
    for item in parsed.get("items", []):
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        tag = str(item.get("tag") or "").strip()
        if not name or tag not in {"solvent", "reagent", "other"}:
            continue
        items.append({"name": name, "tag": tag, "source": "gt_reaction_conditions"})

    if items:
        REACTION_CACHE[text] = (dedupe_items(items), "gt_reaction_conditions:llm")
    else:
        REACTION_CACHE[text] = (
            heuristic_extract_reaction_items(text),
            "gt_reaction_conditions:heuristic",
        )
    return REACTION_CACHE[text]


def build_gt_tagged_for_pdf(gt_rows: Sequence[Dict[str, str]], pdf_name: str) -> Tuple[dict, List[str]]:
    matched_rows = [row for row in gt_rows if filename_matches(row.get("filename", ""), pdf_name)]
    if not matched_rows:
        return {"items": [], "by_tag": {}}, []

    items = []
    notes = []
    for row in matched_rows:
        for name in split_simple_list(row.get("material_entity", "")):
            items.append({"name": name, "tag": "product", "source": "gt_material_entity"})
        for name in split_simple_list(row.get("precursors", "")):
            items.append({"name": name, "tag": "precursor", "source": "gt_precursors"})
        reaction_items, note = llm_tag_chemicals_from_text(
            row.get("reaction_conditions", "") or ""
        )
        items.extend(reaction_items)
        if note:
            notes.append(note)

    items = dedupe_items(items)
    by_tag = {"product": [], "precursor": [], "solvent": [], "reagent": []}
    for item in items:
        if item["tag"] in by_tag:
            by_tag[item["tag"]].append(item["name"])

    for tag in by_tag:
        seen = set()
        unique_names = []
        for name in by_tag[tag]:
            key = normalize_name(name)
            if key not in seen:
                seen.add(key)
                unique_names.append(name)
        by_tag[tag] = unique_names
    return {"items": items, "by_tag": by_tag}, notes


def unique_name_lookup(names: Sequence[str]) -> Dict[str, str]:
    lookup = {}
    for name in names:
        key = normalize_name(name)
        if key and key not in lookup:
            lookup[key] = name
    return lookup


def is_borderline_candidate(pred_name: str, gold_name: str) -> bool:
    pred_norm = normalize_name(pred_name)
    gold_norm = normalize_name(gold_name)
    if not pred_norm or not gold_norm or pred_norm == gold_norm:
        return False
    if pred_norm in gold_norm or gold_norm in pred_norm:
        return True
    return difflib_ratio(pred_norm, gold_norm) >= 0.74


def difflib_ratio(a: str, b: str) -> float:
    import difflib

    return difflib.SequenceMatcher(None, a, b).ratio()


def llm_judge_leftovers(
    tag: str,
    pred_leftovers: Sequence[str],
    gt_leftovers: Sequence[str],
    enabled: bool,
    model: str = OPENAI_CHAT_MODEL,
) -> dict:
    if not enabled or not pred_leftovers or not gt_leftovers:
        return {"matches": [], "missing": list(gt_leftovers), "extras": list(pred_leftovers), "comments": ""}
    if not any(
        is_borderline_candidate(pred_name, gold_name)
        for pred_name in pred_leftovers
        for gold_name in gt_leftovers
    ):
        return {"matches": [], "missing": list(gt_leftovers), "extras": list(pred_leftovers), "comments": ""}

    cache_key = json.dumps(
        {"tag": tag, "pred": list(pred_leftovers), "gt": list(gt_leftovers)},
        ensure_ascii=False,
        sort_keys=True,
    )
    if cache_key in JUDGE_CACHE:
        return JUDGE_CACHE[cache_key]

    system_prompt = (
        "You are judging borderline chemical-name equivalence for extraction metrics.\n"
        "Output valid JSON only.\n"
        "Match only chemically equivalent names or obvious aliases/formatting variants.\n"
        "Do NOT match different stoichiometries, broad classes, or related but distinct chemicals.\n"
        "Treat unicode subscripts vs ascii, hydrate dot variants, whitespace differences,\n"
        "IPA vs isopropyl alcohol, and DI water vs deionized water as equivalent when appropriate.\n"
        'Schema: {"matches":[{"pred":"...","gold":"..."}],"missing":[...],"extras":[...],"comments":"..."}\n'
    )
    user_prompt = (
        f"TAG: {tag}\n"
        f"PREDICTED LEFTOVERS: {json.dumps(list(pred_leftovers), ensure_ascii=False)}\n"
        f"GT LEFTOVERS: {json.dumps(list(gt_leftovers), ensure_ascii=False)}\n"
    )
    parsed = chat_json(system_prompt, user_prompt, model=model)

    valid_pred = {name: normalize_name(name) for name in pred_leftovers}
    valid_gt = {name: normalize_name(name) for name in gt_leftovers}
    used_pred = set()
    used_gt = set()
    matches = []

    for match in parsed.get("matches", []):
        if not isinstance(match, dict):
            continue
        pred_name = str(match.get("pred") or "").strip()
        gold_name = str(match.get("gold") or "").strip()
        if pred_name not in valid_pred or gold_name not in valid_gt:
            continue
        pred_key = valid_pred[pred_name]
        gold_key = valid_gt[gold_name]
        if pred_key in used_pred or gold_key in used_gt:
            continue
        used_pred.add(pred_key)
        used_gt.add(gold_key)
        matches.append({"pred": pred_name, "gold": gold_name})

    result = {
        "matches": matches,
        "missing": [name for name in gt_leftovers if normalize_name(name) not in used_gt],
        "extras": [name for name in pred_leftovers if normalize_name(name) not in used_pred],
        "comments": str(parsed.get("comments") or "").strip(),
    }
    JUDGE_CACHE[cache_key] = result
    return result


def compute_tag_metrics(
    pred_names: Sequence[str],
    gt_names: Sequence[str],
    tag: str,
    use_llm_judge: bool = True,
    model: str = OPENAI_CHAT_MODEL,
) -> Tuple[dict, str]:
    pred_lookup = unique_name_lookup(pred_names)
    gt_lookup = unique_name_lookup(gt_names)
    pred_norms = set(pred_lookup.keys())
    gt_norms = set(gt_lookup.keys())
    exact_matches = pred_norms & gt_norms

    pred_leftovers = [pred_lookup[key] for key in pred_norms - exact_matches]
    gt_leftovers = [gt_lookup[key] for key in gt_norms - exact_matches]
    judge_result = llm_judge_leftovers(
        tag=tag,
        pred_leftovers=sorted(pred_leftovers, key=normalize_name),
        gt_leftovers=sorted(gt_leftovers, key=normalize_name),
        enabled=use_llm_judge,
        model=model,
    )

    matched_pred = set(exact_matches)
    matched_gt = set(exact_matches)
    for match in judge_result["matches"]:
        matched_pred.add(normalize_name(match["pred"]))
        matched_gt.add(normalize_name(match["gold"]))

    extras = [pred_lookup[key] for key in pred_norms if key not in matched_pred]
    missing = [gt_lookup[key] for key in gt_norms if key not in matched_gt]
    tp = len(matched_pred)
    fp = len(extras)
    fn = len(missing)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "missing": sorted(missing, key=normalize_name),
        "extras": sorted(extras, key=normalize_name),
    }, judge_result.get("comments", "")


def micro_from_per_tag(per_tag_metrics: Dict[str, dict]) -> dict:
    tp = sum(metric.get("tp", 0) for metric in per_tag_metrics.values())
    fp = sum(metric.get("fp", 0) for metric in per_tag_metrics.values())
    fn = sum(metric.get("fn", 0) for metric in per_tag_metrics.values())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall}


def score_prediction(
    pdf_name: str,
    gt_tagged: dict,
    pred_tagged: dict,
    model: str = OPENAI_CHAT_MODEL,
) -> Tuple[dict, List[str]]:
    notes = []
    per_tag = {}
    for tag in ["product", "precursor", "solvent", "reagent"]:
        metrics, note = compute_tag_metrics(
            pred_names=pred_tagged.get("by_tag", {}).get(tag, []),
            gt_names=gt_tagged.get("by_tag", {}).get(tag, []),
            tag=tag,
            use_llm_judge=True,
            model=model,
        )
        per_tag[tag] = metrics
        if note:
            notes.append(f"{tag}_judge:{note}")
    overall = micro_from_per_tag(per_tag)
    return {"per_tag": per_tag, "overall_micro": overall}, notes


def merged_items_to_by_tag(merged: dict) -> dict:
    by_tag = {"product": [], "precursor": [], "solvent": [], "reagent": [], "other": []}
    items = []
    for item in merged.get("items", []):
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        tag = str(item.get("tag") or "").strip()
        if not name or tag not in by_tag:
            continue
        items.append({"name": name, "tag": tag})
        by_tag[tag].append(name)
    items = dedupe_items(items)
    collapsed = {tag: [] for tag in by_tag}
    for item in items:
        collapsed[item["tag"]].append(item["name"])
    return {"items": items, "by_tag": collapsed}


# ---------------------------------------------------------------------------
# Experiment running and summarisation
# ---------------------------------------------------------------------------


def ensure_directory(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def evaluate_papers_for_experiment(
    config: ExperimentConfig,
    rebuild_index: bool = False,
    model: str = OPENAI_CHAT_MODEL,
) -> dict:
    paths = ensure_index_built(config, rebuild=rebuild_index)
    ensure_directory(paths["result_dir"])

    manifest_rows = load_manifest_rows(paths["manifest_csv"])
    gt_rows = load_gt_rows()
    output_rows = []
    pooled_tp = pooled_fp = pooled_fn = 0

    for manifest_row in manifest_rows:
        pdf_name = (manifest_row.get("paper_name") or "").strip()
        if not pdf_name or manifest_row.get("error"):
            continue

        gt_tagged, gt_notes = build_gt_tagged_for_pdf(gt_rows, pdf_name)
        if not gt_tagged.get("items"):
            continue

        if config.agentic_dynamic_k:
            prediction = agentic_tagged_answer(
                config=config,
                pdf_name=pdf_name,
                query=TAGGED_QUERY,
                manifest_csv=paths["manifest_csv"],
                model=model,
            )
            merged = prediction["merged"]
            attempts_json = prediction["attempts"]
        else:
            retrieved = retrieve_topk_per_section(
                config=config,
                pdf_name=pdf_name,
                query_text=TAGGED_QUERY,
                top_k=config.fixed_top_k,
                manifest_csv=paths["manifest_csv"],
            )
            extracted = section_wise_tagged_extract_with_llm(retrieved, model=model)
            merged = extracted["merged"]
            attempts_json = []

        pred_tagged = merged_items_to_by_tag(merged)
        score, score_notes = score_prediction(
            pdf_name=pdf_name,
            gt_tagged=gt_tagged,
            pred_tagged=pred_tagged,
            model=model,
        )
        pooled_tp += score["overall_micro"]["tp"]
        pooled_fp += score["overall_micro"]["fp"]
        pooled_fn += score["overall_micro"]["fn"]

        output_rows.append(
            {
                "experiment_name": config.name,
                "pdf_name": pdf_name,
                "pred_items_json": json.dumps(pred_tagged, ensure_ascii=False),
                "gt_items_json": json.dumps(gt_tagged, ensure_ascii=False),
                "precision_micro": score["overall_micro"]["precision"],
                "recall_micro": score["overall_micro"]["recall"],
                "per_tag_metrics_json": json.dumps(score["per_tag"], ensure_ascii=False),
                "agentic_attempts_json": json.dumps(attempts_json, ensure_ascii=False),
                "llm_comments": " | ".join(note for note in gt_notes + score_notes if note),
            }
        )

    with open(paths["per_paper_csv"], "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "experiment_name",
                "pdf_name",
                "pred_items_json",
                "gt_items_json",
                "precision_micro",
                "recall_micro",
                "per_tag_metrics_json",
                "agentic_attempts_json",
                "llm_comments",
            ],
        )
        writer.writeheader()
        writer.writerows(output_rows)

    macro_precision = (
        statistics.mean(float(row["precision_micro"]) for row in output_rows)
        if output_rows
        else 0.0
    )
    macro_recall = (
        statistics.mean(float(row["recall_micro"]) for row in output_rows)
        if output_rows
        else 0.0
    )
    pooled_precision = pooled_tp / (pooled_tp + pooled_fp) if (pooled_tp + pooled_fp) else 0.0
    pooled_recall = pooled_tp / (pooled_tp + pooled_fn) if (pooled_tp + pooled_fn) else 0.0

    summary = {
        "experiment_name": config.name,
        "description": config.description,
        "chunking_mode": config.chunking_mode,
        "embedding_backend": config.embedding_backend,
        "agentic_dynamic_k": config.agentic_dynamic_k,
        "openai_embed_model": OPENAI_EMBED_MODEL,
        "openai_chat_model": OPENAI_CHAT_MODEL,
        "papers_evaluated": len(output_rows),
        "pooled_tp": pooled_tp,
        "pooled_fp": pooled_fp,
        "pooled_fn": pooled_fn,
        "pooled_precision": pooled_precision,
        "pooled_recall": pooled_recall,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "per_paper_csv": paths["per_paper_csv"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
    }
    with open(paths["summary_json"], "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return summary


def write_summary_table(summaries: Sequence[dict]) -> None:
    ensure_directory(ABLATION_ROOT)

    with open(SUMMARY_CSV, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "experiment_name",
                "chunking_mode",
                "embedding_backend",
                "agentic_dynamic_k",
                "papers_evaluated",
                "pooled_precision",
                "pooled_recall",
                "macro_precision",
                "macro_recall",
                "description",
            ],
        )
        writer.writeheader()
        for summary in summaries:
            writer.writerow(
                {
                    "experiment_name": summary["experiment_name"],
                    "chunking_mode": summary["chunking_mode"],
                    "embedding_backend": summary["embedding_backend"],
                    "agentic_dynamic_k": summary["agentic_dynamic_k"],
                    "papers_evaluated": summary["papers_evaluated"],
                    "pooled_precision": summary["pooled_precision"],
                    "pooled_recall": summary["pooled_recall"],
                    "macro_precision": summary["macro_precision"],
                    "macro_recall": summary["macro_recall"],
                    "description": summary["description"],
                }
            )

    lines = [
        "# Chunking Ablation Summary",
        "",
        "| Experiment | Chunking | Embeddings | Agentic dynamic-k | Papers | Pooled Precision | Pooled Recall | Macro Precision | Macro Recall |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        lines.append(
            "| {experiment_name} | {chunking_mode} | {embedding_backend} | {agentic_dynamic_k} | {papers_evaluated} | {pooled_precision:.4f} | {pooled_recall:.4f} | {macro_precision:.4f} | {macro_recall:.4f} |".format(
                **summary
            )
        )
    with open(SUMMARY_MD, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def run_all_experiments(
    configs: Sequence[ExperimentConfig],
    rebuild_indexes: bool = False,
    model: str = OPENAI_CHAT_MODEL,
) -> List[dict]:
    summaries = []
    for config in configs:
        print(f"\n=== Running {config.name} ===")
        started = time.time()
        summary = evaluate_papers_for_experiment(
            config=config,
            rebuild_index=rebuild_indexes,
            model=model,
        )
        summaries.append(summary)
        elapsed = time.time() - started
        print(
            f"Completed {config.name} in {elapsed:.1f}s | "
            f"pooled_precision={summary['pooled_precision']:.4f} | "
            f"pooled_recall={summary['pooled_recall']:.4f}"
        )
    write_summary_table(summaries)
    return summaries
