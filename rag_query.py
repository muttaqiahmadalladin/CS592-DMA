\
#!/usr/bin/env python3
import argparse
from pathlib import Path
from rag_utils import make_retriever, documents_to_context

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", type=Path, required=True, help="FAISS index directory")
    ap.add_argument("--query", type=str, required=True, help="Search query")
    ap.add_argument("--k", type=int, default=6, help="Top-k results to return")
    args = ap.parse_args()

    retriever = make_retriever(args.index_dir, k=args.k)
    docs = retriever.get_relevant_documents(args.query)
    # docs = retriever.invoke(args.query)

    print(f"Top {args.k} results for: {args.query!r}\n" + "-" * 80)
    ctx = documents_to_context(docs, max_chars=8000)
    print(ctx)

if __name__ == "__main__":
    main()
