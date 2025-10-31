\
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

INDEX_META_FILENAME = "index_meta.json"
DEFAULT_HF_EMBED = "sentence-transformers/all-MiniLM-L6-v2"

@dataclass
class RAGConfig:
    pdf_dir: Path
    index_dir: Path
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


def make_embeddings(model_name: str = DEFAULT_HF_EMBED):
    return HuggingFaceEmbeddings(model_name=model_name)


def build_faiss_index(chunks, embeddings, index_dir: Path, meta: dict) -> FAISS:
    index_dir.mkdir(parents=True, exist_ok=True)
    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(str(index_dir))
    (index_dir / INDEX_META_FILENAME).write_text(json.dumps(meta, indent=2))
    return db


def read_index_meta(index_dir: Path) -> dict:
    meta_path = index_dir / INDEX_META_FILENAME
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    return {}


def load_faiss_index(index_dir: Path, embeddings) -> FAISS:
    return FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)


def documents_to_context(docs: Iterable, max_chars: int = 6000) -> str:
    parts: List[str] = []
    total = 0
    for d in docs:
        snippet = d.page_content.strip()
        meta = d.metadata or {}
        prefix = f"[{Path(meta.get('source','')).name} p.{meta.get('page', '?')}] "
        chunk = prefix + snippet + "\n"
        if total + len(chunk) > max_chars:
            break
        parts.append(chunk)
        total += len(chunk)
    return "\n".join(parts)


def make_retriever(index_dir: Path, k: int = 6):
    meta = read_index_meta(index_dir)
    model = meta.get("embed_model", DEFAULT_HF_EMBED)
    embeddings = make_embeddings(model)
    db = load_faiss_index(index_dir, embeddings)
    return db.as_retriever(search_type="mmr", search_kwargs={"k": k, "fetch_k": 20, "lambda_mult": 0.5})
