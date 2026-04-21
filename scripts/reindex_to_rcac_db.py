#!/usr/bin/env python3
"""
Clone an existing Chroma collection into a separate Chroma DB without changing the
stored chunking, metadata, or embeddings.

Install requirements if needed:
  pip install chromadb
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import chromadb

SOURCE_CHROMA_PERSIST_DIR = os.getenv("SOURCE_CHROMA_PERSIST_DIR", "./chroma_papers")
SOURCE_CHROMA_COLLECTION_NAME = os.getenv(
    "SOURCE_CHROMA_COLLECTION_NAME", "papers_rag"
)
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_papers_rcac")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "papers_rag_rcac")
REINDEX_BATCH_SIZE = int(os.getenv("REINDEX_BATCH_SIZE", "128"))


def get_collection(client: chromadb.PersistentClient, name: str):
    try:
        return client.get_collection(name=name)
    except Exception as exc:
        raise RuntimeError(f"Collection not found: {name}") from exc


def write_index_meta(target_dir: str, total_rows: int, batch_size: int) -> None:
    meta_path = Path(target_dir) / "index_meta.json"
    payload = {
        "source_persist_dir": SOURCE_CHROMA_PERSIST_DIR,
        "source_collection_name": SOURCE_CHROMA_COLLECTION_NAME,
        "target_persist_dir": CHROMA_PERSIST_DIR,
        "target_collection_name": CHROMA_COLLECTION_NAME,
        "copied_embeddings": True,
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

    total_rows = source_collection.count()
    written = 0

    for offset in range(0, total_rows, args.batch_size):
        batch = source_collection.get(
            offset=offset,
            limit=args.batch_size,
            include=["documents", "metadatas", "embeddings"],
        )

        ids = list(batch.get("ids") or [])
        documents = list(batch.get("documents") or [])
        metadatas = list(batch.get("metadatas") or [])
        embeddings = list(batch.get("embeddings") or [])

        if not ids:
            continue
        if not (
            len(ids)
            == len(documents)
            == len(metadatas)
            == len(embeddings)
        ):
            raise RuntimeError(
                f"Batch size mismatch at offset {offset}: "
                f"ids={len(ids)}, docs={len(documents)}, metas={len(metadatas)}, "
                f"embeddings={len(embeddings)}"
            )

        for metadata in metadatas:
            if "paper_id" not in metadata or "section" not in metadata:
                raise RuntimeError(
                    "Source metadata missing required fields 'paper_id' and/or 'section'."
                )

        target_collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        written += len(ids)
        print(f"Copied {written}/{total_rows} rows")

    write_index_meta(CHROMA_PERSIST_DIR, written, args.batch_size)
    print("Done")
    print(f"Source: {SOURCE_CHROMA_PERSIST_DIR} / {SOURCE_CHROMA_COLLECTION_NAME}")
    print(f"Target: {CHROMA_PERSIST_DIR} / {CHROMA_COLLECTION_NAME}")
    print(f"Rows written: {written}")


if __name__ == "__main__":
    main()
