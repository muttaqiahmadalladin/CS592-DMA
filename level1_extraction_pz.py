import os
import faiss
import pickle
import pandas as pd
from sentence_transformers import SentenceTransformer
import openai  # install with: pip install openai
import palimpzest as pz
import json
from pathlib import Path
from dotenv import load_dotenv
import requests



from chroma_utils import get_chroma_collection

# --------------------------------------
# 2. Embedding model
# --------------------------------------
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

client, collection = get_chroma_collection(Path("./indexes/chroma_papers"), "papers")

# --------------------------------------
# 3. Configure Cerebras API client
# --------------------------------------
# print("configure cerebras")
# openai.api_key = os.environ["CEREBRAS_API_KEY"]
# openai.api_base = "https://api.cerebras.ai/v1"

# def call_cerebras_llm(prompt: str, model: str = "cerebras-llama3.1-8b", \
#                       temperature: float = 0.3, max_tokens: int = 512) -> str:
#     resp = openai.ChatCompletion.create(
#         model=model,
#         messages=[{"role": "system", "content": "You are a materials science extraction assistant."},
#                   {"role": "user",   "content": prompt}],
#         temperature=temperature,
#         max_tokens=max_tokens
#     )
#     return resp["choices"][0]["message"]["content"]

def call_purdue_llm(prompt):
  url = "https://genai.rcac.purdue.edu/api/chat/completions"
  headers = {
      "Authorization": f"Bearer {jwt_token_or_api_key}",
      "Content-Type": "application/json"
  }
  body = {
      "model": "llama3.1:latest",
      "messages": [
      {
          "role": "user",
          "content": prompt
      }
      ],
      "stream": False
  }
  try:
    response = requests.post(url, headers=headers, json=body)
    response.raise_for_status() # Raise error for 400/500 codes
    
    # Parse the standard OpenAI-compatible JSON response
    data = response.json()
    return data['choices'][0]['message']['content']
        
  except Exception as e:
    print(f"LLM Call Failed: {e}")
    return "{}" # Return empty JSON string on failure

# --------------------------------------
# 4. Palimpzest dataset & retrieval logic
# --------------------------------------

print("starting PZ")
queries = [
    {"paper_id": "paper_001", "query": "synthesis experimental methods"},
    {"paper_id": "paper_002", "query": "crystal growth and precursors"},
]

query_ds = pz.MemoryDataset(
    id="single-paper-query",
    vals=[{"query": "extract synthesis details"}],
    schema=[
        {"name": "query", "type": str, "desc": "Retrieval query for Level 1 synthesis extraction"},
    ],
)

# def faiss_search_func(index, query_records: list[str], k: int) -> dict[str, list]:
#     """
#     1. Embed each query using your embedder
#     2. Search FAISS index
#     3. Return top-K paper IDs and texts
#     """
#     # Compute embeddings for the queries
#     query_embs = embedder.encode(query_records, normalize_embeddings=True)

#     # Perform FAISS nearest-neighbor search
#     D, I = index.search(np.array(query_embs).astype("float32"), k)

#     # Collect results
#     all_ids, all_texts = [], []
#     for ids in I:
#         paper_ids, paper_texts = [], []
#         for idx in ids:
#             if int(idx) in id_mapping:
#                 meta = id_mapping[int(idx)]
#                 paper_ids.append(meta.get("paper_id", str(idx)))
#                 paper_texts.append(meta.get("text", ""))
#         all_ids.append(paper_ids)
#         all_texts.append(paper_texts)

#     return {"paper_ids": all_ids, "paper_texts": all_texts}


def search_func(index, query_texts: list[str], k: int) -> dict[str, list]:
    results = index.query(query, n_results=k)

    # return the top-k similar paper ids and paper texts
    return {"paper_ids": results["ids"][0], "paper_texts": results["documents"][0]}


# query_ds = query_ds.retrieve(
#     index=faiss_index,
#     search_func=faiss_search_func,
#     search_attr="paper_id",
#     output_attrs=[
#         {"name": "paper_ids", "type": list, "desc": "Top-K paper IDs"},
#         {"name": "paper_texts", "type": list, "desc": "Top-K relevant chunks"},
#         {"name": "level1_json", "type": list, "desc": "Level 1 JSON from LLM"},
#     ],
#     k=3
#     )

query_ds = query_ds.sem_topk(
    index=collection,
    search_attr="query",
    output_attrs=[
        {"name": "paper_texts", "type": list[str], "desc": "Top-k relevant text chunks"},
    ],
    k=5,
)

print(query_ds)

# execute the program
retrieve_output = query_ds.run(max_quality=True)
print(retrieve_output.to_df())

# --------------------------------------
# 5. LLM extraction operator using Cerebras
# --------------------------------------
def extract_level1_llm(paper_id: str, chunk_texts: list[str]) -> dict:
    joined = "\n\n".join(chunk_texts)
    prompt = f"""
Given the following text chunks from a scientific paper, extract structured Level 1 synthesis information.

Text chunks:
{joined}

Return JSON with keys:
- Material_Entities: list of products (crystal structure, phase etc.)
- Precursors: list of raw materials/reagents
- Literature_Metadata: {{ "DOI": string|null, "Title": string|null, "Authors": list[string]|null, "Journal": string|null, "Year": string|null }}
"""
    result = call_purdue_llm(prompt)
    return {"paper_id": paper_id, "level1_json": result}

extracted = query_ds.apply(
    extract_level1_llm,
    inputs=["paper_id", "chunk_texts"],
    outputs=[{"name": "paper_id", "type": str}, {"name": "level1_json", "type": str}],
)

# --------------------------------------
# 6. Execute and save results
# --------------------------------------
output = extracted.run(max_quality=True)
df = output.to_df()
df.to_csv("synthesis_knowledge_graph.csv", index=False)
print(df.head())



