#!/usr/bin/env python3
import argparse, json, re
from pathlib import Path
from typing import List, Optional
import pandas as pd

ALIASES = {
    "filename": ["filename","file","pdf","pdf_name","source","paper","paper_name"],
    "product": ["product","target","material","targetmaterial","materialentities","material_entities"],
    "precursors": ["precursors","precursor","startingmaterials","starting_materials"],
    "reagents": ["reagents","reagent"],
    "doi": ["doi","digitalobjectidentifier"],
    "title": ["title","article_title","paper_title"],
    "authors": ["authors","author_list","author"],
    "journal": ["journal","journal_name"],
    "year": ["year","publicationyear","pub_year"],
}

def find_col(df, possible: List[str]) -> Optional[str]:
    norm = {str(c).lower().replace(" ","").replace("_",""): c for c in df.columns}
    for alias in possible:
        key = alias.lower().replace(" ","").replace("_","")
        if key in norm: return norm[key]
    for k, orig in norm.items():
        for alias in possible:
            if alias.lower().replace(" ","").replace("_","") in k:
                return orig
    return None

def to_list(val):
    if val is None or (isinstance(val, float) and pd.isna(val)): return []
    s = str(val).strip()
    if not s: return []
    parts = re.split(r"[;\n,]+", s)
    return [p.strip() for p in parts if p.strip()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", type=Path, required=True)
    ap.add_argument("--sheet", type=str, default=None)
    ap.add_argument("--out", type=Path, default=Path("./labels_from_excel.jsonl"))
    args = ap.parse_args()

    df = pd.read_excel(args.xlsx, sheet_name=args.sheet) if args.sheet else pd.read_excel(args.xlsx)
    cols = {k: find_col(df, v) for k, v in ALIASES.items()}

    records = []
    for _, row in df.iterrows():
        filename = str(row.get(cols["filename"])) if cols["filename"] else None
        product  = (str(row.get(cols["product"])) if cols["product"] else None)
        prec     = to_list(row.get(cols["precursors"])) if cols["precursors"] else []
        reag     = to_list(row.get(cols["reagents"])) if cols["reagents"] else []
        doi      = (str(row.get(cols["doi"])) if cols["doi"] else None)
        title    = (str(row.get(cols["title"])) if cols["title"] else None)
        authors  = to_list(row.get(cols["authors"])) if cols["authors"] else []
        journal  = (str(row.get(cols["journal"])) if cols["journal"] else None)
        year_raw = row.get(cols["year"]) if cols["year"] else None
        if isinstance(year_raw, float) and pd.isna(year_raw):
            year = None
        elif isinstance(year_raw, (int,float)): year = str(int(year_raw))
        else: year = (str(year_raw) if year_raw is not None else None)

        rec = {
            "filename": filename,
            "product": product,
            "precursors": prec,
            "reagents": reag,
            "metadata": {
                "doi": doi, "title": title, "authors": authors, "journal": journal, "year": year
            },
        }
        records.append(rec)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} labels to {args.out}")

if __name__ == "__main__":
    main()
