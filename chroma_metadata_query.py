from pathlib import Path
from chroma_utils import get_chroma_collection

# 1. Connect to Collection
client, collection = get_chroma_collection(Path("./indexes/chroma_papers"), "papers")

# 2. Peek at the first 5 items
# We only ask for 'metadatas' to keep the query fast (skipping vectors)
data = collection.get(limit=5, include=["metadatas"])

print("--- Sample Metadata ---")
for meta in data["metadatas"]:
    print(meta)