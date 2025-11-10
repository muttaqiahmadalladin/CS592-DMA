import argparse
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from chroma_utils import get_chroma_collection, documents_to_context, read_index_meta, DEFAULT_HF_EMBED
from cerebras.cloud.sdk import Cerebras
import os
from dotenv import load_dotenv


def main():
    load_dotenv()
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
    # print(res)

    docs = res["documents"][0] if res and res.get("documents") else []
    context = documents_to_context(docs, max_chars=8000)
    # print(f"Top {args.k} results for: {args.query!r}\n" + "-" * 80)
    # print(documents_to_context(docs, max_chars=8000))

    #### llm prompt #####
    extraction_prompt = f"""
    You are an assistant extracting structured synthesis information from full-text materials chemistry papers. 
For each request below, carefully read the provided text segment and output the required information.
Always include relevant evidence from the original text as quotes to verify accuracy.
If the information requested is not explicitly stated, clearly indicate “None” or state explicitly that you inferred it from context.


    Context:
    {context}

    Material Entities (Target Compounds)
From the provided text, clearly identify the main synthesized material or target compound(s).  
Guidelines for identifying target compounds:
- Usually described after phrases like “was synthesized,” “was prepared,” “was grown,” “resulted in,” or “obtained”.
- Usually not accompanied by specific quantities (e.g., mg, mmol).
- Typically appears prominently in synthesis, experimental sections, or abstract/conclusion.
Output format example:
- Target Material: [Chemical Name or Formula]
- Evidence sentence(s): "[exact text excerpt]"

Precursors (Raw Materials & Reagents)
List all precursors or starting materials explicitly mentioned in the provided text.  
Guidelines for identification:
- Precursors are chemicals added, mixed, or combined to obtain the target.
- Usually accompanied by quantities (e.g., mmol, g, mL).
- Often contain elements found in the target material.
Output format example:
- Precursors:
   - [Name or formula], Quantity: [value + units], Evidence: "[exact sentence excerpt]"



Literature Metadata (DOI, Journal, Year, etc.)
Extract the article’s metadata explicitly stated in the provided text segment:
Include:
- DOI (Digital Object Identifier)
- Article Title
- Authors (first author, corresponding author clearly marked if available)
- Journal Name
- Publication Year
Output format example:
- Metadata:
   - DOI: [DOI];   - Title: "[Article Title]";   - Authors: [First Author, Corresponding Author, etc.];   - Journal: [Journal Name];   
- Year: [Publication Year]


    Return the answer in **JSON** format with these fields exactly.
    """
    api_key = os.getenv('CEREBRAS_API_KEY')
    client = Cerebras(api_key=api_key)

    response = client.chat.completions.create(
      model="llama3.3-70b",
      messages = [
        {"role": "system", "content": "You are a helpful AI that extracts structured synthesis information from full-text materials chemistry papers."},
            {"role": "user", "content": extraction_prompt}

      ],
      temperature = 0.2, 
      max_tokens=1500
    )

    # --- Step 4: Print LLM output ---
    print("\n📘 Extracted Research Paper Information:")
    print(response.choices[0].message.content)







if __name__ == "__main__":
    main()
