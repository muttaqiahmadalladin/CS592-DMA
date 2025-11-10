from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import numpy as np
from sentence_transformers import SentenceTransformer

from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

import chromadb
from chromadb import PersistentClient
from chromadb.api.types import Documents, Embeddings, IDs, Metadatas

# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS

INDEX_META_FILENAME = "index_meta.json"
DEFAULT_HF_EMBED = "sentence-transformers/all-MiniLM-L6-v2"

@dataclass
class RAGConfig:
    pdf_dir: Path
    # index_dir: Path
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


def make_embedder(model_name: str = DEFAULT_HF_EMBED):
    return SentenceTransformer(model_name), True


def ensure_collection(chroma_dir: Path, collection_name: str):
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = PersistentClient(path=str(chroma_dir))

    # collection = client.get_or_create_collection(
    # name=collection_name,
    # embedding_function=SentenceTransformer(DEFAULT_HF_EMBED)
    # )

    try:
        collection = client.get_collection(name=collection_name)
    except Exception:
        collection = client.create_collection(name=collection_name)

    return client, collection


def build_chroma_collection(chunks, embedder, normalize: bool, chroma_dir: Path, collection_name: str, meta: dict):
    client, collection = ensure_collection(chroma_dir, collection_name)

    BATCH_SIZE = 200

    ids: IDs = []
    docs: Documents = []
    metas: Metadatas = []
    embs: Embeddings = []

    def flush():
        if not ids:
            return
        
        collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
        ids.clear(); docs.clear(); metas.clear(); embs.clear()

    for i, d in enumerate(chunks):
        text = (d.page_content or "").strip()

        if not text:
            continue

        source = d.metadata.get("source", "")
        page = d.metadata.get("page", None)
        cid = f"{source}:{page}:{i}"
        ids.append(cid); docs.append(text)
        metas.append({"source": source, "page": page, "chunk_id": i})
        vec = embedder.encode([text], normalize_embeddings=normalize)[0].astype("float32")
        embs.append(vec.tolist())

        if len(ids) >= BATCH_SIZE:
            flush()

    flush()

    (Path(chroma_dir) / INDEX_META_FILENAME).write_text(json.dumps(meta, indent=2))

    return collection

def read_index_meta(chroma_dir: Path) -> dict:
    path  = Path(chroma_dir) / INDEX_META_FILENAME
    
    return json.loads(path.read_text()) if path.exists() else {}


def get_chroma_collection(chroma_dir: Path, collection_name: str):
    client, collection = ensure_collection(chroma_dir, collection_name)

    return client, collection


def documents_to_context(docs: Iterable, max_chars: int = 6000) -> str:
    parts: List[str] = []
    total = 0

    for d in docs:
        snippet = (d or "").strip()

        if not snippet:
            continue

        chunk = snippet + "\n"

        if total + len(chunk) > max_chars:
            break

        parts.append(chunk)
        total += len(chunk)

    return "\n".join(parts)
