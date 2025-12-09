from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from chromadb import PersistentClient
from chromadb.api.types import Documents, Embeddings, IDs, Metadatas

INDEX_META_FILENAME = "index_meta.json"
DEFAULT_HF_EMBED = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class RAGConfig:
    pdf_dir: Path
    chroma_dir: Path
    collection_name: str = "papers"
    chunk_size: int = 1200
    chunk_overlap: int = 150
    embed_model: str = DEFAULT_HF_EMBED


def load_pdfs(pdf_dir: Path):
    loader = DirectoryLoader(
        str(pdf_dir),
        glob="**/*.pdf",
        loader_cls=PyMuPDFLoader,
        show_progress=True,
        use_multithreading=True,
    )
    return loader.load()


def split_docs(docs, chunk_size: int = 1200, chunk_overlap: int = 150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)


def make_embedder(model_name: str = DEFAULT_HF_EMBED) -> Tuple[SentenceTransformer, bool]:
    """returns (embedder, normalize_flag)"""
    return SentenceTransformer(model_name), True


def _ensure_collection(chroma_dir: Path, collection_name: str):
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = PersistentClient(path=str(chroma_dir))
    try:
        col = client.get_collection(name=collection_name)
    except Exception:
        col = client.create_collection(name=collection_name)
    return client, col


def build_chroma_collection(chunks, embedder: SentenceTransformer, normalize: bool,
                            chroma_dir: Path, collection_name: str, meta: dict):
    client, col = _ensure_collection(chroma_dir, collection_name)

    BATCH = 200
    ids: IDs = []
    docs: Documents = []
    metas: Metadatas = []
    embs: Embeddings = []

    def flush():
        if not ids:
            return
        col.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
        ids.clear(); docs.clear(); metas.clear(); embs.clear()

    for i, d in enumerate(chunks):
        text = (d.page_content or "").strip()
        if not text:
            continue
        src = d.metadata.get("source", "")
        page = d.metadata.get("page", None)
        cid = f"{src}:{page}:{i}"
        ids.append(cid)
        docs.append(text)
        metas.append({"source": src, "page": page, "chunk_id": i})
        vec = embedder.encode([text], normalize_embeddings=normalize)[0].astype("float32")
        embs.append(vec.tolist())
        if len(ids) >= BATCH:
            flush()
    flush()

    (Path(chroma_dir) / INDEX_META_FILENAME).write_text(json.dumps(meta, indent=2))
    return col


def read_index_meta(chroma_dir: Path) -> dict:
    p = Path(chroma_dir) / INDEX_META_FILENAME
    return json.loads(p.read_text()) if p.exists() else {}


def get_chroma_collection(chroma_dir: Path, collection_name: str):
    _, col = _ensure_collection(chroma_dir, collection_name)
    return col


def dedup_chunks(chunks: List[str], min_len: int = 40) -> List[str]:
    """Remove near-duplicates by simple normalized string keys."""
    seen, out = set(), []
    for c in chunks:
        c = (c or "").strip()
        key = " ".join(c.split())[:400]  # normalize whitespace + truncate
        if len(key) >= min_len and key not in seen:
            seen.add(key); out.append(c)
    return out


def documents_to_context(docs: Iterable[str], pages: Iterable[int] | None = None,
                         max_chars: int = 6000) -> str:
    """Join chunks, optionally prefixed with page numbers, capped by max_chars."""
    parts: List[str] = []
    total = 0
    for i, d in enumerate(docs):
        snippet = (d or "").strip()
        if not snippet:
            continue
        prefix = ""
        if pages is not None:
            pg = pages[i]
            prefix = f"[p.{pg}] " if pg is not None else ""
        chunk = prefix + snippet + "\n---\n"
        if total + len(chunk) > max_chars:
            break
        parts.append(chunk)
        total += len(chunk)
    return "".join(parts)
