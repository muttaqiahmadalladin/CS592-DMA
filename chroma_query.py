import argparse
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from chroma_utils import get_chroma_collection, documents_to_context, read_index_meta, DEFAULT_HF_EMBED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroma-dir", type=Path, required=True)
    ap.add_argument("--collection-name", type=str, default="papers")
    ap.add_argument("--query", type=str, required=True)
    ap.add_argument("--k", type=int, default=6)
    args = ap.parse_args()

    _, col = get_chroma_collection(args.chroma_dir, args.collection_name)
    meta = read_index_meta(args.chroma_dir)
    model = meta.get("embed_model", DEFAULT_HF_EMBED)
    embedder = SentenceTransformer(model)

    q = args.query
    q_emb = embedder.encode([q], normalize_embeddings=True).astype("float32").tolist()
    res = col.query(query_embeddings=q_emb, n_results=args.k, include=["documents","metadatas"])

    docs = res["documents"][0] if res and res.get("documents") else []
    print(f"Top {args.k} results for: {args.query!r}\n" + "-" * 80)
    print(documents_to_context(docs, max_chars=8000))


if __name__ == "__main__":
    main()
