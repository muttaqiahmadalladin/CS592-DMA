#!/usr/bin/env python3
"""
Reindex the existing Chroma collection into a separate RCAC-ready Chroma collection
using local sentence-transformers embeddings.

Install requirements if needed:
  pip install chromadb sentence-transformers requests
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import chromadb
from sentence_transformers import SentenceTransformer

SOURCE_CHROMA_PERSIST_DIR = os.getenv("SOURCE_CHROMA_PERSIST_DIR", "./chroma_papers")
SOURCE_CHROMA_COLLECTION_NAME = os.getenv(
    "SOURCE_CHROMA_COLLECTION_NAME", "papers_rag"
)
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_papers_rcac")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "papers_rag_rcac")
EMBED_MODEL = os.getenv(
    "EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
REINDEX_BATCH_SIZE = int(os.getenv("REINDEX_BATCH_SIZE", "128"))
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "64"))


def get_collection(client: chromadb.PersistentClient, name: str):
    try:
        return client.get_collection(name=name)
    except Exception as exc:
        raise RuntimeError(f"Collection not found: {name}") from exc


def encode_documents(
    embedder: SentenceTransformer, documents: List[str], batch_size: int
) -> List[List[float]]:
    vectors = embedder.encode(
        documents,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.astype("float32").tolist()


def write_index_meta(target_dir: str, total_rows: int, batch_size: int) -> None:
    meta_path = Path(target_dir) / "index_meta.json"
    payload = {
        "source_persist_dir": SOURCE_CHROMA_PERSIST_DIR,
        "source_collection_name": SOURCE_CHROMA_COLLECTION_NAME,
        "target_persist_dir": CHROMA_PERSIST_DIR,
        "target_collection_name": CHROMA_COLLECTION_NAME,
        "embed_model": EMBED_MODEL,
        "normalized_embeddings": True,
        "reindexed_at": datetime.now(timezone.utc).isoformat(),
        "rows_written": total_rows,
        "reindex_batch_size": batch_size,
    }
    meta_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=REINDEX_BATCH_SIZE)
    parser.add_argument("--embed-batch-size", type=int, default=EMBED_BATCH_SIZE)
    args = parser.parse_args()

    source_client = chromadb.PersistentClient(path=SOURCE_CHROMA_PERSIST_DIR)
    source_collection = get_collection(source_client, SOURCE_CHROMA_COLLECTION_NAME)

    os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
    target_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    try:
        target_client.delete_collection(name=CHROMA_COLLECTION_NAME)
    except Exception:
        pass
    target_collection = target_client.create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    embedder = SentenceTransformer(EMBED_MODEL)
    total_rows = source_collection.count()
    written = 0

    for offset in range(0, total_rows, args.batch_size):
        batch = source_collection.get(
            offset=offset,
            limit=args.batch_size,
            include=["documents", "metadatas"],
        )

        ids = list(batch.get("ids") or [])
        documents = list(batch.get("documents") or [])
        metadatas = list(batch.get("metadatas") or [])

        if not ids:
            continue
        if not (len(ids) == len(documents) == len(metadatas)):
            raise RuntimeError(
                f"Batch size mismatch at offset {offset}: "
                f"ids={len(ids)}, docs={len(documents)}, metas={len(metadatas)}"
            )

        for metadata in metadatas:
            if "paper_id" not in metadata or "section" not in metadata:
                raise RuntimeError(
                    "Source metadata missing required fields 'paper_id' and/or 'section'."
                )

        embeddings = encode_documents(embedder, documents, args.embed_batch_size)
        target_collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        written += len(ids)
        print(f"Reindexed {written}/{total_rows} rows")

    write_index_meta(CHROMA_PERSIST_DIR, written, args.batch_size)
    print("Done")
    print(f"Source: {SOURCE_CHROMA_PERSIST_DIR} / {SOURCE_CHROMA_COLLECTION_NAME}")
    print(f"Target: {CHROMA_PERSIST_DIR} / {CHROMA_COLLECTION_NAME}")
    print(f"Embedding model: {EMBED_MODEL}")
    print(f"Rows written: {written}")


if __name__ == "__main__":
    main()
