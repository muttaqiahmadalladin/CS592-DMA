#!/usr/bin/env python3
import argparse
from pathlib import Path
from chroma_utils import (
    RAGConfig,
    load_pdfs,
    split_docs,
    make_embedder,
    build_chroma_collection,
    DEFAULT_HF_EMBED,
)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", type=Path, required=True)
    ap.add_argument("--chroma-dir", type=Path, required=True)
    ap.add_argument("--collection-name", type=str, default="papers")
    ap.add_argument("--chunk-size", type=int, default=1200)
    ap.add_argument("--chunk-overlap", type=int, default=150)
    ap.add_argument("--embed-model", type=str, default=DEFAULT_HF_EMBED)
    args = ap.parse_args()

    cfg = RAGConfig(
        pdf_dir=args.pdf_dir,
        chroma_dir=args.chroma_dir,
        collection_name=args.collection_name,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        embed_model=args.embed_model,
    )

    print(f"Loading PDFs from {cfg.pdf_dir} ...")
    docs = load_pdfs(cfg.pdf_dir)
    print(f"Loaded {len(docs)} pages")

    print("Splitting pages into chunks ...")
    chunks = split_docs(docs, cfg.chunk_size, cfg.chunk_overlap)
    print(f"Created {len(chunks)} chunks")

    print(f"Embedding with {cfg.embed_model} and upserting into Chroma ...")
    embedder, normalize = make_embedder(cfg.embed_model)
    meta = {"embed_model": cfg.embed_model, "collection_name": cfg.collection_name}
    build_chroma_collection(chunks, embedder, normalize, cfg.chroma_dir, cfg.collection_name, meta)
    print("Done.")

if __name__ == "__main__":
    main()
