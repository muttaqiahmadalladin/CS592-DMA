import json
from pathlib import Path
import argparse
import re

def norm_filename(name: str) -> str:
    s = name.strip().lower()
    s = re.sub(r"\.pdf$", "", s)
    s = re.sub(r"\s*\((?:si|supp|supplementary|si of)[^)]*\)\s*", " ", s)
    s = s.replace("_", "-").replace("–","-").replace("—","-")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    by_file = {}
    with args.inp.open() as f:
        for line in f:
            if not line.strip(): continue
            r = json.loads(line)
            key = norm_filename(r["filename"])
            g = by_file.setdefault(key, {"filename": key, "products": [], "metadata": {}})
            g["products"].append({
                "product": r.get("product"),
                "precursors": r.get("precursors") or [],
                "reagents": r.get("reagents") or [],
            })
            # metadata in your labels is mostly empty; keep first non-empty bits
            md = r.get("metadata") or {}
            for k in ["doi","title","journal","year"]:
                if md.get(k) and not g["metadata"].get(k):
                    g["metadata"][k] = md[k]
            if md.get("authors"):
                g["metadata"]["authors"] = md["authors"]

    with args.out.open("w", encoding="utf-8") as f:
        for _, rec in by_file.items():
            if "authors" not in rec["metadata"]:
                rec["metadata"]["authors"] = []
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
