# ============================================
# RAG for peer-reviewed papers (PDF) on macOS
# NO Docker, NO GROBID
# Uses: PyMuPDF -> heuristic sectioning -> token chunking -> ChromaDB -> retrieval (+ optional LLM extraction)
# ============================================

# ----------------------------
# 0) Install deps (run once)
# ----------------------------
# In Jupyter, run:
# !pip install pymupdf chromadb openai tiktoken

import os
import re
import math
import uuid
import json
import hashlib
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import fitz  # PyMuPDF
import tiktoken
import chromadb
from chromadb.utils import embedding_functions

from openai import OpenAI


# =========================
# 1) Config
# =========================

# ---- OpenAI ----
# In your terminal before launching Jupyter:
# export OPENAI_API_KEY="YOUR_OPENAI_API_KEY_HERE"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
if not OPENAI_API_KEY:
    print(
        "WARNING: OPENAI_API_KEY is not set. Embeddings/LLM calls will fail until you set it."
    )

EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")

# ---- Chroma ----
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_papers")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "papers_rag")

# ---- Chunking ----
TOKENIZER_NAME = "cl100k_base"
TARGET_CHUNK_TOKENS = 700
OVERLAP_TOKENS = 100

# ---- Retrieval ----
TOP_K = 6


enc = tiktoken.get_encoding(TOKENIZER_NAME)


# =========================
# 2) PDF extraction (PyMuPDF)
# =========================


@dataclass
class PageText:
    page_num: int
    text: str


def extract_pdf_pages(pdf_path: str) -> List[PageText]:
    """
    Extract per-page text from a PDF using PyMuPDF.
    Works well for selectable-text PDFs. For scanned PDFs, you'll need OCR (not included here).
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = fitz.open(pdf_path)
    pages = []
    for i in range(len(doc)):
        page = doc[i]
        # 'text' gives layout-aware text; you can also try 'blocks' for more control
        txt = page.get_text("text")
        txt = txt.replace("\u00ad", "")  # soft hyphen
        pages.append(PageText(page_num=i + 1, text=txt))
    doc.close()

    return pages


# =========================
# 3) Heuristic section detection
# =========================

CANONICAL = ["abstract", "introduction", "methods", "results", "discussion"]

# Expand synonyms aggressively for chemistry papers
SECTION_SYNONYMS = {
    "abstract": ["abstract", "summary"],
    "introduction": ["introduction", "background", "literature review", "related work"],
    "methods": [
        "methods",
        "materials and methods",
        "methodology",
        "experimental",
        "experimental section",
        "materials",
        "computational methods",
        "theoretical methods",
        "simulation details",
        "experimental details",
    ],
    "results": ["results", "findings", "evaluation", "results and discussion"],
    "discussion": [
        "discussion",
        "conclusion",
        "conclusions",
        "discussion and conclusions",
        "summary and outlook",
        "outlook",
        "future work",
        "limitations",
    ],
}


def normalize_heading(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    # remove punctuation except & and -
    s = re.sub(r"[^a-z0-9 &\-]", "", s)
    return s


def map_to_canonical(heading: str) -> Optional[str]:
    """
    Map a detected heading to a canonical bucket. Returns None if unknown.
    """
    h = normalize_heading(heading)
    if not h:
        return None

    for canon, syns in SECTION_SYNONYMS.items():
        for syn in syns:
            syn_n = normalize_heading(syn)
            if h == syn_n or h.startswith(syn_n + " ") or syn_n in h:
                # special case: "results and discussion" could be treated as results
                return canon

    return None


def looks_like_heading(line: str) -> bool:
    """
    Heuristic: does a line *look* like a section heading?
    Works on extracted PDF text lines.
    """
    raw = line.strip()
    if not raw:
        return False

    # Too long = usually not a heading
    if len(raw) > 90:
        return False

    # Remove obvious non-heading patterns
    if re.search(r"(doi:|http|www\.|@|copyright|all rights reserved)", raw.lower()):
        return False

    # Typical numbered headings: "1. Introduction", "2 Methods", "3.1 Experimental"
    if re.match(r"^\s*\d+(\.\d+)*\s*[\.\)]\s+[A-Za-z]", raw):
        return True

    # ALL CAPS short lines sometimes are headings
    letters = re.sub(r"[^A-Za-z]", "", raw)
    if letters and letters.isupper() and 4 <= len(letters) <= 30:
        return True

    # Title Case short-ish line (many capitals at starts)
    words = raw.split()
    if 1 <= len(words) <= 8:
        # fraction of words starting with uppercase
        starts_upper = sum(1 for w in words if w[:1].isupper())
        if starts_upper / max(1, len(words)) >= 0.6:
            # But avoid "Table 1" / "Figure 2" as headings
            if not re.match(r"^(table|figure)\s+\d+", raw.strip(), flags=re.I):
                return True

    return False


def clean_heading(line: str) -> str:
    """
    Remove numbering like '2.1 ' and trailing punctuation.
    """
    s = line.strip()
    s = re.sub(r"^\s*\d+(\.\d+)*\s*[\.\)]\s*", "", s)  # leading numbering
    s = s.strip(" :.-\t")
    return s.strip()


def detect_headings(pages: List[PageText]) -> List[Dict]:
    """
    Scan pages line-by-line. Return a list of detected headings with location:
    [{"page": int, "line_idx": int, "raw": str, "clean": str, "canonical": str|None}, ...]
    """
    found = []
    for p in pages:
        lines = p.text.splitlines()
        for idx, line in enumerate(lines):
            if looks_like_heading(line):
                h = clean_heading(line)
                canon = map_to_canonical(h)
                # Keep if it maps to something canonical OR looks extremely heading-like
                if canon is not None:
                    found.append(
                        {
                            "page": p.page_num,
                            "line_idx": idx,
                            "raw": line.strip(),
                            "clean": h,
                            "canonical": canon,
                        }
                    )

        # Special case: "Abstract" sometimes appears as a label near the top without special formatting
        # We'll catch it via mapping anyway.

    # De-duplicate near-identical headings that appear in TOC / headers / repeated page headers
    # Simple rule: keep first occurrence per canonical heading, and ignore repetitions close-by.
    deduped = []
    last_seen = {}
    for h in sorted(found, key=lambda x: (x["page"], x["line_idx"])):
        key = (h["canonical"], normalize_heading(h["clean"]))
        prev = last_seen.get(key)
        if prev and (h["page"] - prev["page"] <= 1):
            continue
        deduped.append(h)
        last_seen[key] = h

    return deduped


def build_canonical_sections(pages: List[PageText]) -> Dict[str, str]:
    """
    Build canonical sections by:
    1) Detect headings (best effort)
    2) Slice text ranges between headings
    3) Map to canonical buckets and concatenate

    Returns dict: {"abstract": "...", "introduction": "...", ...} only for found sections.
    """
    headings = detect_headings(pages)

    # If we found nothing, fall back to: first page = abstract-ish + intro-ish
    if not headings:
        full = "\n\n".join(p.text for p in pages)
        return {"discussion": full}  # last-resort: store everything as one bucket

    # Make a unified linear text stream with page breaks so we can slice by (page,line)
    # We'll store each page as list of lines for slicing.
    page_lines = {p.page_num: p.text.splitlines() for p in pages}

    # Sort headings and create ranges
    headings_sorted = sorted(headings, key=lambda x: (x["page"], x["line_idx"]))

    # Append an artificial "END" marker at the end
    end_marker = {
        "page": pages[-1].page_num,
        "line_idx": len(page_lines[pages[-1].page_num]),
        "clean": "__END__",
        "canonical": None,
    }
    headings_sorted.append(end_marker)

    buckets = {k: [] for k in CANONICAL}

    for i in range(len(headings_sorted) - 1):
        h = headings_sorted[i]
        nxt = headings_sorted[i + 1]

        canon = h["canonical"]
        if canon is None:
            continue

        # Extract lines from (h.page,h.line_idx+1) up to (nxt.page,nxt.line_idx)
        collected = []

        for page in range(h["page"], nxt["page"] + 1):
            lines = page_lines.get(page, [])
            if page == h["page"] and page == nxt["page"]:
                start = h["line_idx"] + 1
                end = nxt["line_idx"]
                collected.extend(lines[start:end])
            elif page == h["page"]:
                start = h["line_idx"] + 1
                collected.extend(lines[start:])
            elif page == nxt["page"]:
                end = nxt["line_idx"]
                collected.extend(lines[:end])
            else:
                collected.extend(lines)

        text = "\n".join(collected).strip()

        # Light cleanup: remove obvious page headers/footers lines that repeat a lot
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)

        if len(text) < 50:
            continue

        # Special: if heading was "Results and Discussion", you may want to also put into discussion.
        if normalize_heading(h["clean"]) == "results and discussion":
            buckets["results"].append(text)
            buckets["discussion"].append(text)
        else:
            buckets[canon].append(text)

    # If abstract bucket is empty, try to synthesize it from the top of first page
    if not buckets["abstract"]:
        first = pages[0].text
        # crude heuristic: take first 1500-2500 chars as "abstract-ish"
        guess = first[:2500].strip()
        if guess:
            buckets["abstract"].append(guess)

    # Join buckets
    out = {}
    for k, parts in buckets.items():
        joined = "\n\n".join([p.strip() for p in parts if p.strip()]).strip()
        if joined:
            out[k] = joined

    return out


# =========================
# 4) Token-based chunking with overlap (inside each section)
# =========================


def chunk_text_tokens(
    text: str,
    chunk_tokens: int = TARGET_CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> List[str]:
    """
    Chunk a section text by tokens with overlap.
    """
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    toks = enc.encode(text)
    chunks = []
    start = 0
    while start < len(toks):
        end = min(start + chunk_tokens, len(toks))
        chunk = enc.decode(toks[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(toks):
            break
        start = max(0, end - overlap_tokens)

    return chunks


# =========================
# 5) ChromaDB setup + indexing
# =========================


@dataclass
class ChunkRecord:
    chunk_id: str
    paper_id: str
    section: str
    text: str
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    source: str = "body"


def paper_id_from_file(pdf_path: str) -> str:
    st = os.stat(pdf_path)
    payload = f"{os.path.basename(pdf_path)}|{st.st_size}|{int(st.st_mtime)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def chroma_client(persist_dir: str = CHROMA_PERSIST_DIR) -> chromadb.PersistentClient:
    os.makedirs(persist_dir, exist_ok=True)
    return chromadb.PersistentClient(path=persist_dir)


def chroma_collection(
    client: chromadb.PersistentClient, name: str = CHROMA_COLLECTION_NAME
):
    ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=OPENAI_API_KEY, model_name=EMBED_MODEL
    )
    return client.get_or_create_collection(
        name=name, embedding_function=ef, metadata={"hnsw:space": "cosine"}
    )


def sanitize_metadata(md: dict) -> dict:
    """
    Chroma metadata must be JSON-serializable primitives:
    str/int/float/bool or None.
    Convert everything else to string.
    """
    clean = {}
    for k, v in md.items():
        if v is None:
            clean[k] = None
        elif isinstance(v, (str, int, float, bool)):
            clean[k] = v
        else:
            clean[k] = str(v)  # fallback
    return clean


def index_pdf(pdf_path: str, verbose: bool = True) -> str:
    """
    End-to-end: PDF -> section buckets -> chunks -> store in Chroma.
    """
    pid = paper_id_from_file(pdf_path)
    if verbose:
        print(f"PDF: {pdf_path}")
        print(f"paper_id: {pid}")

    pages = extract_pdf_pages(pdf_path)
    buckets = build_canonical_sections(pages)

    if verbose:
        print("\nCanonical sections found:")
        for k in CANONICAL:
            if k in buckets:
                print(f"  - {k}: ~{len(enc.encode(buckets[k]))} tokens")
            else:
                print(f"  - {k}: (missing)")

    # Build chunk records
    records: List[ChunkRecord] = []
    for section, text in buckets.items():
        chunks = chunk_text_tokens(text)
        for i, ch in enumerate(chunks):
            records.append(
                ChunkRecord(
                    chunk_id=f"{pid}:{section}:{i}",
                    paper_id=pid,
                    section=section,
                    text=ch,
                )
            )

    if verbose:
        print(f"\nBuilt {len(records)} chunks total.")
        if records:
            print(
                "Example chunk:",
                records[0].chunk_id,
                "tokens:",
                len(enc.encode(records[0].text)),
            )

    # Store
    client = chroma_client()
    col = chroma_collection(client)

    ids = [r.chunk_id for r in records]
    docs = [r.text for r in records]
    metas = [
        sanitize_metadata(
            {
                "paper_id": r.paper_id,
                "section": r.section,
                "source": r.source,
                # "page_start": r.page_start,
                # "page_end": r.page_end,
            }
        )
        for r in records
    ]

    # If you re-index the same paper_id, IDs will collide.
    # Quick fix: delete existing records for this paper_id before add.
    try:
        # Chroma supports delete(where=...) in recent versions
        col.delete(where={"paper_id": pid})
    except Exception:
        pass

    col.add(ids=ids, documents=docs, metadatas=metas)

    if verbose:
        print(f"Stored in Chroma collection: {CHROMA_COLLECTION_NAME}")
        print(f"Persist dir: {CHROMA_PERSIST_DIR}")

    return pid


# =========================
# 6) Retrieval
# =========================
def build_where(paper_id=None, section=None):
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


def retrieve(query: str, paper_id=None, section=None, top_k=6):
    client = chroma_client()
    col = chroma_collection(client)

    where = build_where(paper_id=paper_id, section=section)

    res = col.query(query_texts=[query], n_results=top_k, where=where)

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    ids = res.get("ids", [[]])[0]

    out = []
    for _id, doc, meta, dist in zip(ids, docs, metas, dists):
        out.append({"id": _id, "text": doc, "metadata": meta, "distance": dist})
    return out


# def retrieve(
#     query: str,
#     paper_id: Optional[str] = None,
#     section: Optional[str] = None,
#     top_k: int = TOP_K,
# ) -> List[Dict]:
#     """
#     Vector retrieval from Chroma. Optionally restrict by paper_id and/or section.
#     """
#     client = chroma_client()
#     col = chroma_collection(client)

#     where = {}
#     if paper_id:
#         where["paper_id"] = paper_id
#     if section:
#         where["section"] = section

#     res = col.query(
#         query_texts=[query], n_results=top_k, where=where if where else None
#     )

#     docs = res.get("documents", [[]])[0]
#     metas = res.get("metadatas", [[]])[0]
#     dists = res.get("distances", [[]])[0]
#     ids = res.get("ids", [[]])[0]

#     out = []
#     for _id, doc, meta, dist in zip(ids, docs, metas, dists):
#         out.append({"id": _id, "text": doc, "metadata": meta, "distance": dist})
#     return out


# =========================
# 7) Optional: LLM extraction grounded in retrieved chunks
# =========================


def answer_with_citations(query: str, hits: List[Dict], max_chars: int = 12000) -> str:
    """
    Uses an LLM to answer using ONLY the retrieved evidence.
    Outputs citations like [paper:section:i].
    """
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set.")

    client = OpenAI(api_key=OPENAI_API_KEY)

    evidence_parts = []
    used = 0
    for h in hits:
        chunk_id = h["id"]
        section = h["metadata"].get("section", "unknown")
        block = f"\n[CHUNK {chunk_id} | section={section}]\n{h['text']}\n"
        if used + len(block) > max_chars:
            break
        evidence_parts.append(block)
        used += len(block)

    evidence = "\n".join(evidence_parts).strip()

    system = (
        "You extract information from peer-reviewed chemistry papers.\n"
        "Rules:\n"
        "1) Use ONLY the provided evidence chunks.\n"
        "2) If not found, say: Not found in provided evidence.\n"
        "3) When stating a fact, cite the chunk id like [paper:section:i].\n"
        "4) Be precise about units, conditions, and numeric values.\n"
    )

    user = f"Question: {query}\n\nEvidence:\n{evidence}"

    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.0,
    )
    return resp.choices[0].message.content


# =========================
# 8) Example usage (copy into notebook cells)
# =========================

# --- Index a PDF ---
pdf_path = "/Users/muttaqialladin/Desktop/Purdue_Subjects/CS541/project/CS592-DMA/data/papers/Advanced Materials - 2025 - He - High‐Entropy Effect of Mesoporous Metal Oxides Promotes Tandem Catalysis for Efficient.pdf"
pid = index_pdf(pdf_path)

# --- Retrieve evidence ---
q = "What chemicals are mentiond"
hits = retrieve(q, paper_id=pid, section=None, top_k=6)
print("hits are ", hits)

for h in hits:
    print(h["id"], "|", h["metadata"]["section"], "| dist:", round(h["distance"], 4))
    print(h["text"][:400])
    print("-" * 80)

# --- Optional: LLM answer grounded in evidence ---
ans = answer_with_citations(q, hits)
print(ans)

# ============================================
# ADD THIS BATCH-INDEXING SECTION TO YOUR SCRIPT
# Minimal changes: reuses your existing functions:
# - index_pdf(pdf_path)
# - extract_pdf_pages(pdf_path)
# - build_canonical_sections(pages)
# - chunk_text_tokens(...)
# - paper_id_from_file(pdf_path)
# - chroma_client(), chroma_collection(...)
#
# New:
# - scan a folder for *.pdf
# - index all PDFs (persisted in Chroma)
# - write manifest CSV: paper_name, paper_id, sections_available
# ============================================

import os
import csv
from datetime import datetime
from pathlib import Path


def scan_pdfs(folder_path: str) -> list[str]:
    """
    Recursively scan a folder for PDFs.
    """
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")
    return [str(p) for p in folder.rglob("*.pdf")]


def index_folder_to_chroma(
    folder_path: str, manifest_csv_path: str = "manifest.csv", verbose: bool = True
):
    """
    Scan folder for PDFs, index them all into persistent ChromaDB,
    and generate a manifest CSV with paper_name, paper_id, sections_available.
    """
    pdf_paths = scan_pdfs(folder_path)
    if verbose:
        print(f"Found {len(pdf_paths)} PDFs under: {folder_path}")

    rows = []
    n_ok = 0
    n_fail = 0

    for i, pdf_path in enumerate(pdf_paths, start=1):
        paper_name = os.path.basename(pdf_path)
        try:
            if verbose:
                print(f"\n[{i}/{len(pdf_paths)}] Indexing: {paper_name}")

            # --- Minimal change approach ---
            # Instead of modifying index_pdf to return sections,
            # we just re-run the lightweight steps here to compute sections_available.
            # (We still call index_pdf() to store chunks in Chroma.)
            pages = extract_pdf_pages(pdf_path)
            buckets = build_canonical_sections(pages)
            sections_available = "|".join(sorted(buckets.keys()))

            # Index into Chroma (persisted)
            pid = index_pdf(pdf_path, verbose=verbose)

            rows.append(
                {
                    "paper_name": paper_name,
                    "paper_id": pid,
                    "sections_available": sections_available,
                    "pdf_path": pdf_path,
                    "indexed_at": datetime.now().isoformat(timespec="seconds"),
                }
            )
            n_ok += 1

        except Exception as e:
            n_fail += 1
            if verbose:
                print(f"FAILED: {paper_name}\n  Error: {repr(e)}")

            rows.append(
                {
                    "paper_name": paper_name,
                    "paper_id": "",
                    "sections_available": "",
                    "pdf_path": pdf_path,
                    "indexed_at": datetime.now().isoformat(timespec="seconds"),
                    "error": repr(e),
                }
            )

    # Write manifest CSV
    fieldnames = [
        "paper_name",
        "paper_id",
        "sections_available",
        "pdf_path",
        "indexed_at",
        "error",
    ]
    with open(manifest_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            # ensure all keys exist
            for k in fieldnames:
                r.setdefault(k, "")
            writer.writerow(r)

    if verbose:
        print("\n============================================")
        print(f"Done. Indexed OK: {n_ok} | Failed: {n_fail}")
        print(f"Manifest written to: {manifest_csv_path}")
        print(f"Chroma persisted at: {CHROMA_PERSIST_DIR}")
        print("============================================")


# ============================================
# Example usage (put this at the bottom)
# ============================================

if __name__ == "__main__":
    FOLDER = "/Users/muttaqialladin/Desktop/Purdue_Subjects/CS541/project/CS592-DMA/data/papers"
    index_folder_to_chroma(
        FOLDER, manifest_csv_path="papers_manifest.csv", verbose=True
    )
