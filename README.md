# RAG Starter

This uses **HuggingFace embeddings** (`sentence-transformers/all-MiniLM-L6-v2`) and **FAISS**.
PDFs are parsed with **PyMuPDF**.

## 0) Setup
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -U pip setuptools wheel
pip install -r requirements.txt
```

## 1) Build an index from PDFs
Put PDFs under `./data/papers/`, then run:
```bash
python chroma_build.py --pdf-dir ./data/papers --chroma-dir ./indexes/chroma_papers --collection-name papers --embed-model sentence-transformers/all-MiniLM-L6-v2
```

## 2) Query the index
```bash
python chroma_query.py --chroma-dir ./indexes/chroma_papers --collection-name papers --query "synthesiz* prepared grown precursors reagents amounts" --k 6
```

## 3) Use with Palimpzest
Install PZ and create a kernel:
```bash
pip install palimpzest
python -m ipykernel install --user --name pz-rag
```

To be continued...
