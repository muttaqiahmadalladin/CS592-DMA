\
#!/usr/bin/env python3
import argparse
from pathlib import Path
from rag_utils import (
    RAGConfig,
    load_pdfs,
    split_docs,
    make_embeddings,
    build_faiss_index,
    DEFAULT_HF_EMBED,
)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", type=Path, required=True, help="Directory of PDFs")
    ap.add_argument("--index-dir", type=Path, required=True, help="FAISS index directory")
    ap.add_argument("--chunk-size", type=int, default=1200)
    ap.add_argument("--chunk-overlap", type=int, default=150)
    ap.add_argument("--embed-model", type=str, default=DEFAULT_HF_EMBED)
    args = ap.parse_args()

    cfg = RAGConfig(
        pdf_dir=args.pdf_dir,
        index_dir=args.index_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        embed_model=args.embed_model,
    )

    print(f"Loading PDFs from {cfg.pdf_dir} ...")
    docs = load_pdfs(cfg.pdf_dir)
    print(f"Loaded {len(docs)} pages")

    print("Splitting pages into chunks ...")
    chunks = split_docs(docs, cfg.chunk_size, cfg.chunk_overlap)
    print(f"Created {len(chunks)} chunks (chunk_size={cfg.chunk_size}, overlap={cfg.chunk_overlap})")

    print(f"Creating embeddings: model={cfg.embed_model} ...")
    embeddings = make_embeddings(cfg.embed_model)

    print(f"Building FAISS index at {cfg.index_dir} ...")
    meta = {"embed_provider": "hf", "embed_model": cfg.embed_model}
    build_faiss_index(chunks, embeddings, cfg.index_dir, meta)
    print("Done.")

if __name__ == "__main__":
    main()
