README.txt
==========

Project: Section-Aware RAG for Chemistry Papers (PDF → Chunks → ChromaDB → Retrieval)

This project implements a structure-aware Retrieval-Augmented Generation (RAG) pipeline
for peer-reviewed chemistry papers stored as PDFs.

It has two main phases:
  (1) Indexing / Chunk Generation (one-time per paper, persisted to disk)
  (2) Retrieval (repeatable, fast, uses persisted vectors)
Optional:
  (3) Section-wise LLM extraction + merged final answer
  (4) Agentic retry loop (LLM judges answer and adjusts retrieval strategy)

------------------------------------------------------------
1) INDEXING / CHUNK GENERATION
------------------------------------------------------------

Goal:
- Convert PDFs into section-aware chunks and store them in ChromaDB (persistent storage),
  so you do NOT need to regenerate chunks every run.

Inputs:
- A folder containing PDFs (*.pdf), scanned recursively.

Key steps:
1. PDF Text Extraction (NO GROBID / NO Docker)
   - Uses PyMuPDF (import fitz) to extract selectable text from each page.

2. Structure-Aware Section Detection (Heuristic)
   - Detects section headings by scanning page lines and applying heuristics:
       * numbered headings like "1. Introduction"
       * short Title Case headings
       * ALL CAPS headings
   - Maps detected headings into canonical buckets:
       abstract | introduction | methods | results | discussion
   - Uses synonym mapping for chemistry papers:
       methods may appear as: "Experimental", "Experimental Section", "Materials and Methods", etc.
       results may appear as: "Results and Discussion" (can be duplicated into both buckets)

3. Token Chunking with Overlap (inside each section)
   - Each section is split into chunks using token-based chunking.
   - Overlap between adjacent chunks preserves continuity (prevents boundary loss).
   - Tokenizer: tiktoken "cl100k_base"
   - Typical settings in code:
       TARGET_CHUNK_TOKENS = 700
       OVERLAP_TOKENS = 100

4. Persist chunks in ChromaDB
   - Uses chromadb.PersistentClient so embeddings and chunks persist on disk.
   - Collection name (default): papers_rag
   - Persist directory (default): ./chroma_papers
   - Each chunk is stored with metadata:
       paper_id, section, source

5. Manifest CSV generation
   - After indexing all PDFs, the pipeline writes a CSV:
       papers_manifest.csv
   - CSV columns include:
       paper_name, paper_id, sections_available, pdf_path, indexed_at
   - sections_available is stored as a pipe-delimited list:
       abstract|introduction|results|discussion

Indexing outputs:
- ./chroma_papers/          (persistent ChromaDB storage)
- ./papers_manifest.csv     (paper_name → paper_id → sections_available)

------------------------------------------------------------
2) RETRIEVAL (retrieve.py)
------------------------------------------------------------

Goal:
- Given a PDF filename and a question, retrieve the top-k relevant chunks PER SECTION.

How retrieval works:
1. You provide:
     --pdf  (exact file name that appears in papers_manifest.csv under paper_name)
     --q    (natural language question)
     --k    (top-k chunks per section; default 6)

2. retrieve.py:
   - Loads papers_manifest.csv (path hardcoded at top of retrieve.py as MANIFEST_CSV)
   - Finds matching row for the given pdf name
   - Reads paper_id and sections_available
   - For EACH available section:
       * queries ChromaDB with a filter: paper_id + section
       * returns top-k chunks for that section

Output:
- Prints section-wise retrieved chunks with:
    chunk_id, distance score, and a short preview of text.

Important:
- PDF name matching is strict (exact match) to avoid retrieving from the wrong paper.

------------------------------------------------------------
3) OPENAI USAGE (IMPORTANT)
------------------------------------------------------------

OpenAI is used in TWO places:

A) Embeddings (ChromaDB indexing + querying)
- Used by chromadb.utils.embedding_functions.OpenAIEmbeddingFunction
- Model (default): text-embedding-3-small
- Controlled via env var:
    OPENAI_EMBED_MODEL (default: text-embedding-3-small)
- Required env var:
    OPENAI_API_KEY

B) LLM answering / extraction (optional)
- Used by openai.OpenAI().chat.completions.create(...)
- Model (default): gpt-4.1-mini
- Controlled via env var:
    OPENAI_CHAT_MODEL (default: gpt-4.1-mini)

------------------------------------------------------------
4) SECTION-WISE LLM EXTRACTION (optional)
------------------------------------------------------------

Function:
- section_wise_extract_with_llm(query, results_by_section)

What it does:
- Takes the output of retrieve_topk_per_section(...)
- For each section:
    - feeds the top-k chunks + the question to an LLM
    - asks for an extracted answer with citations (chunk ids)
    - if not found in that section, returns:
        "Not found in provided evidence."

Then:
- A second LLM call merges the per-section answers:
    - de-duplicates
    - resolves conflicts (or notes them)
    - preserves citations

Output:
- per_section answers
- merged final answer

------------------------------------------------------------
5) AGENTIC RETRY LOOP (optional)
------------------------------------------------------------

Function:
- agentic_answer(pdf_name, query, max_retries, initial_top_k)

What it does:
- Runs:
    retrieve → section-wise extraction → merge → judge
- Judge model returns:
    acceptable: true/false
    next_sections: ["results"] or ["all"]
    next_top_k: increased k (e.g., 12)
    query_rewrite: optional improved query
- If not acceptable, the loop retries with updated retrieval settings until max_retries.

This is "agentic" because the model is deciding the next retrieval action
(section scope + top_k + optional query rewrite), not just repeating blindly.

------------------------------------------------------------
6) HOW TO RUN
------------------------------------------------------------

(1) Set your OpenAI key:
  export OPENAI_API_KEY="YOUR_KEY"

Optional:
  export OPENAI_EMBED_MODEL="text-embedding-3-small"
  export OPENAI_CHAT_MODEL="gpt-4.1-mini"

(2) Index all papers (one-time)
- Run your indexing script that scans a folder and generates:
    ./chroma_papers/
    ./papers_manifest.csv

(3) Retrieve top-k chunks per section
  python retrieve.py --pdf "sciadv.adx3927.pdf" --q "what are all the chemicals used in this study?" --k 6

(4) (Optional) LLM extraction
- Run your snippet:
    results = retrieve_topk_per_section(...)
    out = section_wise_extract_with_llm(...)

(5) (Optional) Agentic retry
- Run:
    out = agentic_answer(...)

------------------------------------------------------------
7) LIMITATIONS / NOTES
------------------------------------------------------------

- Section detection is heuristic (no GROBID), so some papers may miss "methods" depending on formatting.
- Chemistry-specific facts often appear in tables/figures; table extraction is not implemented yet.
- Scanned PDFs require OCR (not included here).

End.