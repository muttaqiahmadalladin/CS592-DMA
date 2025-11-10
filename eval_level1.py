import json, re, argparse, difflib
from pathlib import Path
import pandas as pd

def norm_text(s):
    if s is None: return ""
    s = str(s).lower().strip()
    s = s.replace("–","-").replace("—","-")
    s = re.sub(r"\s+", " ", s)
    return s

def norm_filename(name: str) -> str:
    s = name.strip().lower()
    s = re.sub(r"\.pdf$", "", s)
    s = re.sub(r"\s*\((?:si|supp|supplementary|si of)[^)]*\)\s*", " ", s)
    s = s.replace("_", "-").replace("–","-").replace("—","-")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def load_jsonl(p: Path):
    out = []
    with p.open() as f:
        for line in f:
            line=line.strip()
            if line:
                out.append(json.loads(line))
    return out

def f1_set(pred, gold):
    pset = {norm_text(x) for x in (pred or []) if norm_text(x)}
    gset = {norm_text(x) for x in (gold or []) if norm_text(x)}
    tp = len(pset & gset)
    fp = len(pset - gset)
    fn = len(gset - pset)
    prec = tp/(tp+fp) if (tp+fp)>0 else 0.0
    rec  = tp/(tp+fn) if (tp+fn)>0 else 0.0
    f1   = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0.0
    return prec, rec, f1

def best_greedy_matching(pred_products, gold_products, threshold=0.80):
    """
    pred_products: list[{"product": str, "precursors": [...], "reagents": [...]}]
    gold_products: same structure
    Return list of (pred_idx, gold_idx, sim)
    """
    sims = []
    for i, p in enumerate(pred_products):
        p_name = norm_text(p.get("product"))
        for j, g in enumerate(gold_products):
            g_name = norm_text(g.get("product"))
            sim = difflib.SequenceMatcher(None, p_name, g_name).ratio() if p_name and g_name else 0.0
            sims.append((sim, i, j))
    sims.sort(reverse=True)
    matched = []
    used_p, used_g = set(), set()
    for sim, i, j in sims:
        if sim < threshold: break
        if i in used_p or j in used_g: continue
        used_p.add(i); used_g.add(j)
        matched.append((i,j,sim))
    return matched, used_p, used_g

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True, help="multi-product predictions JSONL")
    ap.add_argument("--labels", type=Path, required=True, help="grouped multi-product labels JSONL")
    ap.add_argument("--sim_threshold", type=float, default=0.80)
    args = ap.parse_args()

    preds = load_jsonl(args.pred)
    golds = load_jsonl(args.labels)
    print(f"Loaded {len(preds)} predictions and {len(golds)} label papers")

    gold_by_file = {norm_filename(g["filename"]): g for g in golds}
    rows = []
    macro_rows = []
    unmatched_pred_files = []

    for p in preds:
        key = norm_filename(p["filename"])
        g = gold_by_file.get(key)
        if not g:
            unmatched_pred_files.append(p["filename"])
            continue

        pred_products = p.get("products") or []
        gold_products = g.get("products") or []

        matches, used_p, used_g = best_greedy_matching(pred_products, gold_products, threshold=args.sim_threshold)

        # per-match metrics
        per_pairs = []
        for i, j, sim in matches:
            pp = pred_products[i]; gg = gold_products[j]
            prod_em = int(norm_text(pp.get("product")) == norm_text(gg.get("product")))
            prec_p, prec_r, prec_f1 = f1_set(pp.get("precursors"), gg.get("precursors"))
            reag_p, reag_r, reag_f1 = f1_set(pp.get("reagents"), gg.get("reagents"))
            per_pairs.append({
                "filename": p["filename"],
                "pred_product": pp.get("product"),
                "gold_product": gg.get("product"),
                "name_sim": sim,
                "product_EM": prod_em,
                "prec_P": prec_p, "prec_R": prec_r, "prec_F1": prec_f1,
                "reag_P": reag_p, "reag_R": reag_r, "reag_F1": reag_f1,
            })

        # macro average for this paper (only over matched pairs)
        if per_pairs:
            dfp = pd.DataFrame(per_pairs)
            macro = {
                "filename": p["filename"],
                "n_pred": len(pred_products),
                "n_gold": len(gold_products),
                "n_matched": len(per_pairs),
                "macro_product_EM": float(dfp["product_EM"].mean()),
                "macro_prec_F1": float(dfp["prec_F1"].mean()),
                "macro_reag_F1": float(dfp["reag_F1"].mean()),
            }
            macro_rows.append(macro)

        rows.extend(per_pairs)

    if unmatched_pred_files:
        print("\nPred files with no label match (normalized mismatch):")
        for x in unmatched_pred_files[:20]:
            print("  -", x)

    if not rows:
        print("\nNo overlapping papers or no matched product pairs at the given threshold.")
        print("Try lowering --sim_threshold (e.g., 0.70) or inspect filename normalization.")
        return

    df = pd.DataFrame(rows)
    print("\nPer-product matched pairs (first 20):")
    print(df.head(20).to_string(index=False))

    # overall (micro) across all matched pairs
    overall = {
        "pairs": int(len(df)),
        "product_EM": float(df["product_EM"].mean()),
        "prec_F1": float(df["prec_F1"].mean()),
        "reag_F1": float(df["reag_F1"].mean()),
    }
    print("\nOverall (matched pairs):", json.dumps(overall, indent=2))

    if macro_rows:
        dmacro = pd.DataFrame(macro_rows)
        macro_summary = {
            "papers": int(len(dmacro)),
            "macro_product_EM": float(dmacro["macro_product_EM"].mean()),
            "macro_prec_F1": float(dmacro["macro_prec_F1"].mean()),
            "macro_reag_F1": float(dmacro["macro_reag_F1"].mean()),
        }
        print("\nMacro per-paper (avg over papers):", json.dumps(macro_summary, indent=2))

if __name__ == "__main__":
    main()
    