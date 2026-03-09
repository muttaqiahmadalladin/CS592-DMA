#!/usr/bin/env python3
import os
import json
import requests
import argparse
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Tuple
from dotenv import load_dotenv
from dataclasses import dataclass
import hashlib
import time

import os
import uuid
import hashlib
from pathlib import Path
from typing import List, Dict, Any

from langchain_community.document_loaders import PDFMinerLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

from sentence_transformers import SentenceTransformer
import pypdf

# Assuming these exist in your utils
from chroma_utils import (
    get_chroma_collection,
    read_index_meta,
    documents_to_context,
    DEFAULT_HF_EMBED,
)

load_dotenv()

# -----------------------------
# CONFIGURATION
# -----------------------------
@dataclass
class AttributeConfig:
    name: str
    description: str
    queries: List[str]
    json_schema: Dict[str, Any]

# Define the attributes we want to extract separately
ATTRIBUTES = [
    AttributeConfig(
        name="product",
        description="The final material synthesized, grown, or prepared.",
        queries=[
            "target material synthesis product",
            "final compound grown synthesized prepared",
            "material phase structure description"
        ],
        json_schema={
            "name": "string|null",
            "phase_or_structure": "string|null",
            "evidence_span": "string|null"
        }
    ),
    AttributeConfig(
        name="precursors",
        description="Raw materials (chemicals) that share elements with the final product.",
        queries=[
            "starting materials precursors chemicals",
            "stoichiometric amounts sources reactants",
            "metal salts oxides used as precursors"
        ],
        json_schema=[
            {
                "name": "string",
                "amount": "string|null",
                "evidence_span": "string"
            }
        ]
    ),
    AttributeConfig(
        name="reagents",
        description="Materials that do not share elements with product (solvents, catalysts, surfactants, etc).",
        queries=[
            "solvents catalysts surfactants mineralizers",
            "reaction medium atmosphere pH adjuster",
            "reducing agent oxidizing agent"
        ],
        json_schema=[
            {
                "name": "string",
                "amount": "string|null",
                "evidence_span": "string"
            }
        ]
    ),
    AttributeConfig(
        name="metadata",
        description="Publication details like DOI, authors, and journal.",
        queries=[
            "journal doi publication details",
            "article title authors year vol",
            "copyright info"
        ],
        json_schema={
            "doi": "string|null",
            "title": "string|null",
            "authors": "[string]|[]",
            "journal": "string|null",
            "year": "string|null"
        }
    )
]

CHROMA_PATH = "./indexes/chroma_papers"
COLLECTION_NAME = "papers"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2" # Match this to your extraction script

# Hierarchical Settings
PARENT_SIZE = 1200
PARENT_OVERLAP = 200
CHILD_SIZE = 300
CHILD_OVERLAP = 50

# -----------------------------
# HELPERS
# -----------------------------
def get_file_loader(file_path: Path):
    if file_path.suffix.lower() == ".pdf":
        return PyPDFLoader(str(file_path))
    return TextLoader(str(file_path))

def generate_id(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def get_chunk_hash(text: str) -> str:
    """Create a stable ID for a chunk of text to track it across different queries."""
    # Normalize whitespace to avoid near-duplicates
    clean = " ".join(text.split())
    return hashlib.md5(clean.encode("utf-8")).hexdigest()

import re

def extract_json(text: str) -> dict:
    """Finds the first JSON-like block in a string."""
    try:
        # Look for content between first { and last }
        match = re.search(r'(\{.*\})', text, re.DOTALL)
        if match:
            return json.loads(match.group(1))
        return json.loads(text) # Fallback
    except:
        return {"value": None, "citations": []}


def make_combined_extraction_prompt(attributes: List[AttributeConfig], context_str: str) -> str:
    # Build a schema description for all attributes
    schema_dict = {attr.name: attr.json_schema for attr in attributes}
    
    return f"""
You are an expert scientific data extractor.

### TASK
Extract the following information from the numbered context chunks provided.

### ATTRIBUTES TO EXTRACT
{chr(10).join([f"- {a.name}: {a.description}" for a in attributes])}

### INPUT CONTEXT
{context_str}

### INSTRUCTIONS
1. Return a single JSON object matching the MASTER SCHEMA below.
2. **CITE SOURCES:** Use the [ID] of the chunks for the "citations" field.
3. If an attribute is not found, use null or an empty list.
4. Return ONLY strict JSON.

### MASTER SCHEMA
{{
    "attributes": {json.dumps(schema_dict, indent=2)},
    "citations": [int]  // Global list of chunk IDs that provided any relevant data
}}

### OUTPUT
"""

# -----------------------------
# LLM CALL
# -----------------------------
def call_purdue_llm(prompt: str, model: str = "llama3.1:latest",
                    temperature: float = 0.1, max_tokens: int | None = None) -> str:
    api_key = os.getenv("PURDUE_API_KEY")
    url = "https://genai.rcac.purdue.edu/api/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "stream": False,  # Explicitly disable streaming
    }
    if max_tokens: body["max_tokens"] = max_tokens
    
    try:
        print(f"--- Sending Request to RCAC ({model}) ---")
        resp = requests.post(url, headers=headers, json=body, timeout=120)
        
        # DEBUG: Print the raw status and text
        print(f"DEBUG Status: {resp.status_code}")
        print(f"DEBUG Raw Response: {resp.text}") 
        
        if resp.status_code != 200:
            return "{}"
            
        data = resp.json()
        
        # Check if choices actually exists
        if "choices" in data and len(data["choices"]) > 0:
            return data["choices"][0]["message"]["content"]
        else:
            print("DEBUG: 'choices' key missing or empty in JSON response.")
            return "{}"
            
    except Exception as e:
        print(f"Critical Failure: {e}")
        return "{}"



# -----------------------------
# PROMPT BUILDING
# -----------------------------
def make_attribute_prompt(attr: AttributeConfig, context_str: str) -> str:
    return f"""
You are an expert scientific data extractor.

### TASK
Extract the **{attr.name}** ({attr.description}) from the numbered context chunks below.

### INPUT CONTEXT
{context_str}

### INSTRUCTIONS
1. Extract the information matching the schema below.
2. **CITE SOURCES:** Identify which context chunks (by their [ID]) provided the information.
3. If the information is not found, set "value" to null (or empty list) and "citations" to [].
4. Return strict JSON.

### OUTPUT SCHEMA
{{
    "value": {json.dumps(attr.json_schema)},
    "citations": [int]  // List of chunk IDs used (e.g. [0, 2])
}}

### OUTPUT
Return **only** the JSON object.
""".strip()

# -----------------------------
# RETRIEVAL HELPER
# -----------------------------
def retrieve_hierarchical_chunks(
    collection,
    embedder: SentenceTransformer,
    source_path: str,
    queries: List[str],
    k_per_query: int = 5
) -> List[str]:
    """
    Search children, but return parents for better context.
    """
    final_parent_texts = []
    seen_parent_ids = set()

    for q in queries:
        # 1. Embed the query
        q_emb = embedder.encode([q], normalize_embeddings=True).astype("float32").tolist()
        
        # 2. Query only for 'child' type chunks to ensure high-precision matching
        results = collection.query(
            query_embeddings=q_emb,
            n_results=k_per_query,
            where={
                "$and": [
                    {"source": source_path},
                    {"type": "child"}
                ]
            },
            include=["metadatas"]
        )

        if not results or not results["metadatas"]:
            continue

        # 3. For every child found, grab its parent_id
        metas = results["metadatas"][0]
        for meta in metas:
            parent_id = meta.get("parent_id")
            
            if parent_id and parent_id not in seen_parent_ids:
                # 4. Fetch the full Parent text from the collection using the ID
                parent_data = collection.get(ids=[parent_id], include=["documents"])
                
                if parent_data["documents"]:
                    final_parent_texts.append(parent_data["documents"][0])
                    seen_parent_ids.add(parent_id)

    return final_parent_texts


def format_context_with_ids(chunks: List[str]) -> str:
    """Formats chunks as: [0] text... \n [1] text..."""
    formatted = []
    for i, chunk in enumerate(chunks):
        # Escape newlines to keep one chunk per line visually or just for cleanliness
        clean_chunk = chunk.replace("\n", " ") 
        formatted.append(f"[{i}] {clean_chunk}")
    return "\n\n".join(formatted)

def create_bitmap(num_chunks: int, cited_indices: List[int]) -> List[int]:
    """Creates a binary list [0, 1, 0...] of length num_chunks."""
    bitmap = [0] * num_chunks
    for idx in cited_indices:
        if 0 <= idx < num_chunks:
            bitmap[idx] = 1
    return bitmap

# -----------------------------
# INGESTION LOGIC
# -----------------------------
def ingest_documents(data_dir: str):
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    model = SentenceTransformer(EMBED_MODEL_NAME)

    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=PARENT_SIZE, chunk_overlap=PARENT_OVERLAP)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=CHILD_SIZE, chunk_overlap=CHILD_OVERLAP)

    files = list(Path(data_dir).glob("**/*.pdf")) + list(Path(data_dir).glob("**/*.txt"))

    for file_path in files:
        try:
            print(f"Processing: {file_path.name}")

            # Using Miner instead of PyPDFLoader to avoid decompression errors
            if file_path.suffix.lower() == ".pdf":
                loader = PDFMinerLoader(str(file_path))
            else:
                loader = TextLoader(str(file_path))
                
            raw_docs = loader.load()

            # loader = PyPDFLoader(str(file_path)) if file_path.suffix == ".pdf" else TextLoader(str(file_path))
            # raw_docs = loader.load()

            for doc_idx, doc in enumerate(raw_docs):
                page_num = doc.metadata.get("page", 0)
                parents = parent_splitter.split_text(doc.page_content)
                
                for p_idx, p_text in enumerate(parents):
                    parent_id = f"{file_path.name}_p{doc_idx}_{p_idx}"
                    p_emb = model.encode([p_text])[0].tolist()
                    
                    collection.add(
                        ids=[parent_id],
                        embeddings=[p_emb],
                        documents=[p_text],
                        metadatas=[{"source": str(file_path), "page": page_num, "type": "parent"}]
                    )

                    children = child_splitter.split_text(p_text)
                    if not children: continue
                    
                    c_ids = [f"{parent_id}_c{i}" for i in range(len(children))]
                    c_embs = model.encode(children).tolist()
                    c_metas = [{"source": str(file_path), "page": page_num, "parent_id": parent_id, "type": "child"} for _ in children]

                    collection.add(ids=c_ids, embeddings=c_embs, documents=children, metadatas=c_metas)
        
        except Exception as e:
            print(f"Skipping {file_path.name} due to error: {e}")

    print(f"Finished. Collection count: {collection.count()}")

# -----------------------------
# MAIN
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroma-dir", type=Path, default=Path("./indexes/chroma_papers"))
    ap.add_argument("--collection-name", type=str, default="papers")
    ap.add_argument("--out-file", type=Path, default=Path("./outputs/attribute_level_output.jsonl"))
    ap.add_argument("--k-per-query", type=int, default=3) # Search for 3 children per query
    ap.add_argument("--max-parents", type=int, default=4) # Feed max 4 parents to the LLM
    args = ap.parse_args()

    args.out_file.parent.mkdir(parents=True, exist_ok=True)

    # Init Resources
    col = get_chroma_collection(args.chroma_dir, args.collection_name)
    meta = read_index_meta(args.chroma_dir)
    model_name = meta.get("embed_model", DEFAULT_HF_EMBED)
    embedder = SentenceTransformer(model_name)

    # Get Sources
    all_meta = col.get(include=["metadatas"])
    unique_sources = sorted({m["source"] for m in all_meta["metadatas"] if m and "source" in m})
    print(f"Found {len(unique_sources)} papers.")

    with args.out_file.open("w", encoding="utf-8") as f_out:
        for source in unique_sources:
            clean_id = os.path.basename(source)
            paper_result = {
                "filename": clean_id,
                "attributes": {},
                "final_synthesis": None 
            }
            
            # This registry tracks which PARENTS were most useful across all attribute queries
            parent_registry = {} 

            # --- PHASE 1: Attribute Extraction ---
            for attr in ATTRIBUTES:
                # NEW: Hierarchical Retrieval
                # This finds top-k children but returns their parent chunks
                parent_chunks = retrieve_hierarchical_chunks(
                    col, 
                    embedder, 
                    source, 
                    attr.queries, 
                    k_per_query=args.k_per_query
                )
                
                # Limit number of parents to avoid context overflow
                parent_chunks = parent_chunks[:args.max_parents]
                context_str = format_context_with_ids(parent_chunks)
                
                # Ask LLM to extract data from these large chunks
                prompt = make_attribute_prompt(attr, context_str)
                raw_resp = call_purdue_llm(prompt)

                if not raw_resp or raw_resp == "{}":
                    print(f"Warning: No valid response for attribute {attr.name}")
                    parsed = {"value": None, "citations": []}
                else:
                    try:
                        # Clean the string in case the LLM wrapped it in markdown code blocks
                        clean_json = raw_resp.replace("```json", "").replace("```", "").strip()
                        parsed = json.loads(clean_json)
                    except json.JSONDecodeError:
                        print(f"Error decoding JSON for {attr.name}. Raw: {raw_resp[:100]}")
                        parsed = {"value": None, "citations": []}

                # Safely extract values
                # citations = [int(c) for c in parsed.get("citations", []) if isinstance(c, int)]
                # value = parsed.get("value")
                
                try:
                    # parsed = json.loads(raw_resp.replace("```json", "").replace("```", "").strip())
                    citations = [int(c) for c in parsed.get("citations", []) if isinstance(c, int)]
                    value = parsed.get("value")
                except:
                    citations = []
                    value = None

                # Update Registry: Which parents were actually cited?
                for idx, p_text in enumerate(parent_chunks):
                    p_hash = get_chunk_hash(p_text)
                    if p_hash not in parent_registry:
                        parent_registry[p_hash] = {"text": p_text, "score": 0}
                    
                    if idx in citations:
                        parent_registry[p_hash]["score"] += 1

                paper_result["attributes"][attr.name] = {"value": value, "citations": citations}

            # --- PHASE 2: Global Synthesis ---
            # Sort parents by how many times they were cited across all attributes
            scored_parents = list(parent_registry.values())
            scored_parents.sort(key=lambda x: x["score"], reverse=True)

            # Use the top 3 most-cited parent chunks for the final synthesis
            top_parents = [p["text"] for p in scored_parents[:3]]
            
            if top_parents:
                final_context = "\n\n".join(top_parents)
                synthesis_prompt = f"""
                You are a materials scientist. Based on the following key excerpts from a paper, 
                provide a concise summary of the synthesis procedure.
                
                CONTEXT:
                {final_context}
                """
                paper_result["final_synthesis"] = call_purdue_llm(synthesis_prompt)
            
            f_out.write(json.dumps(paper_result) + "\n")
            print(f"Processed: {clean_id}")
            time.sleep(30)  # To avoid hitting rate limits

    print(f"Done. Output saved to {args.out_file}")
if __name__ == "__main__":
    main()
    # Ensure directories exist
    # os.makedirs(CHROMA_PATH, exist_ok=True)
    
    # Point this to your folder of PDF/TXT papers
    # input_folder = "./data/papers" 
    # if not os.path.exists(input_folder):
    #     os.makedirs(input_folder)
    #     print(f"Created {input_folder}. Please drop your papers there.")
    # else:
    #     ingest_documents(input_folder)
    