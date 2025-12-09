import os
import json
import requests
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from chroma_utils import get_chroma_collection

load_dotenv()

# --- SETUP ---
client, collection = get_chroma_collection(Path("./indexes/chroma_papers"), "papers")

# 1. Get Unique Papers (Sources)
print("Fetching list of papers...")
all_data = collection.get(include=["metadatas"])
unique_sources = list({m['source'] for m in all_data['metadatas'] if m and 'source' in m})

# 2. Define LLM Function
def call_purdue_llm(prompt: str) -> str:
    # ... (Same function as before) ...
    api_key = os.getenv("PURDUE_API_KEY") 
    url = "https://genai.rcac.purdue.edu/api/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {
        "model": "llama3.1:latest",
        "messages": [{"role": "user", "content": prompt}],
        "stream": False, 
        "temperature": 0.1 
    }
    try:
        resp = requests.post(url, headers=headers, json=body)
        resp.raise_for_status()
        return resp.json()['choices'][0]['message']['content']
    except Exception as e:
        print(f"LLM Error: {e}")
        return "{}"

# 3. Execution Loop
results_data = []
STATIC_SEARCH_VECTOR = "experimental synthesis procedure methods preparation precursors"

print(f"Starting extraction on {len(unique_sources)} papers...")

for source_path in unique_sources:
    # clean_id is just for readability in the CSV (e.g., 'sciadv.adx3927.pdf')
    clean_id = os.path.basename(source_path)
    print(f"Processing: {clean_id}")
    
    # --- QUERY CHROMA WITH SOURCE FILTER ---
    query_results = collection.query(
        query_texts=[STATIC_SEARCH_VECTOR],
        n_results=5,
        where={"source": source_path}  # <--- CRITICAL CHANGE
    )

    if query_results and query_results['documents'] and len(query_results['documents'][0]) > 0:
        chunks = query_results['documents'][0]
        context_str = "\n---\n".join(chunks)
        
        # Construct Prompt
        prompt = f"""
        Extract synthesis details from the following text (Source: {clean_id}):
        
        {context_str}
        
        Return ONLY valid JSON with keys: 
        "Material_Entities" (list), "Precursors" (list), "Literature_Metadata" (dict).
        """
        
        # Call LLM
        raw_response = call_purdue_llm(prompt)
        clean_json = raw_response.replace("```json", "").replace("```", "").strip()
        
        results_data.append({
            "source_file": source_path,
            "paper_id": clean_id,
            "extraction_raw": clean_json
        })
    else:
        print(f"  Warning: No chunks found for {clean_id}")

# 4. Save
df = pd.DataFrame(results_data)
# (Optional JSON parsing logic here)
df.to_csv("synthesis_results.csv", index=False)
print("Done.")