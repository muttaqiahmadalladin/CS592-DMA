#!/usr/bin/env python3
"""
Evaluate the safe 2-stage RCAC pipeline in gated and ungated modes.

Install requirements if needed:
  pip install chromadb sentence-transformers requests
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import os
import re
import unicodedata
from typing import Dict, Iterable, List, Sequence, Tuple

import retrieve_2stage_rcac_safe as pipeline

DEFAULT_MANIFEST_CSV = os.getenv("MANIFEST_CSV", "./papers_manifest.csv")
DEFAULT_GT_CSV = os.getenv("GT_CSV", "./New Microsoft Excel Worksheet.xlsx - Sheet1.csv")
DEFAULT_OUT_CSV = os.getenv("EVAL_OUT_CSV", "./eval_results_2stage_safe.csv")
DEFAULT_TOP_K = int(os.getenv("TOP_K", "6"))
DEFAULT_MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "18000"))
USE_LLM_JUDGE_BY_DEFAULT = os.getenv("USE_LLM_JUDGE", "1").lower() not in {
    "0",
    "false",
    "no",
}

SUBSCRIPT_TRANSLATION = str.maketrans(
    {
        "₀": "0",
        "₁": "1",
        "₂": "2",
        "₃": "3",
        "₄": "4",
        "₅": "5",
        "₆": "6",
        "₇": "7",
        "₈": "8",
        "₉": "9",
        "₊": "+",
        "₋": "-",
        "₍": "(",
        "₎": ")",
    }
)
SUPERSCRIPT_TRANSLATION = str.maketrans(
    {
        "⁰": "0",
        "¹": "1",
        "²": "2",
        "³": "3",
        "⁴": "4",
        "⁵": "5",
        "⁶": "6",
        "⁷": "7",
        "⁸": "8",
        "⁹": "9",
        "⁺": "+",
        "⁻": "-",
        "⁽": "(",
        "⁾": ")",
    }
)
SYNONYM_MAP = {
    "ipa": "isopropyl alcohol",
    "isopropyl alcohol": "isopropyl alcohol",
    "di water": "deionized water",
    "deionized water": "deionized water",
}

SOLVENT_TERMS = [
    "water",
    "deionized water",
    "di water",
    "ultrapure water",
    "ethanol",
    "absolute ethanol",
    "methanol",
    "isopropyl alcohol",
    "ipa",
    "dmf",
    "dmac",
    "dma",
    "nmp",
    "acetone",
    "butanol",
    "acetonitrile",
    "toluene",
    "chloroform",
]

REACTION_CACHE: Dict[str, Tuple[List[dict], str]] = {}
JUDGE_CACHE: Dict[str, dict] = {}


def sniff_delimiter(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        sample = handle.read(4096)
    if sample.count("\t") > sample.count(","):
        return "\t"
    return ","


def load_csv_rows(path: str) -> List[Dict[str, str]]:
    delimiter = sniff_delimiter(path)
    with open(path, "r", encoding="utf-8", errors="ignore", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def normalize_filename_key(name: str) -> str:
    text = unicodedata.normalize("NFKC", str(name or "").strip().lower())
    text = re.sub(r"\.(pdf|docx|doc|txt|csv)$", "", text)
    while re.search(r"\s*\([^)]*\)\s*$", text):
        text = re.sub(r"\s*\([^)]*\)\s*$", "", text).strip()
    text = text.replace("_", " ")
    text = text.replace("–", "-").replace("—", "-")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def filename_matches(gt_filename: str, pdf_name: str) -> bool:
    gt_key = normalize_filename_key(gt_filename)
    pdf_key = normalize_filename_key(pdf_name)
    if not gt_key or not pdf_key:
        return False
    return gt_key == pdf_key or gt_key in pdf_key or pdf_key in gt_key


def normalize_name(name: str) -> str:
    text = unicodedata.normalize("NFKC", str(name or ""))
    text = text.translate(SUBSCRIPT_TRANSLATION).translate(SUPERSCRIPT_TRANSLATION)
    text = text.replace("·", ".").replace("⋅", ".").replace("•", ".")
    text = text.replace("–", "-").replace("—", "-")
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return SYNONYM_MAP.get(text, text)


def split_simple_list(value: str) -> List[str]:
    if not value:
        return []
    text = str(value).strip().strip('"')
    text = text.replace("\n", " ")
    text = re.sub(r"^\((.*)\)$", r"\1", text)
    parts = re.split(r"\s*[,;]\s*", text)
    cleaned = []
    for part in parts:
        item = re.sub(r"^(and|or)\s+", "", part.strip(), flags=re.IGNORECASE)
        if item:
            cleaned.append(item)
    return cleaned


def dedupe_items(items: Iterable[dict]) -> List[dict]:
    seen = set()
    deduped = []
    for item in items:
        name = str(item.get("name") or "").strip()
        tag = str(item.get("tag") or "").strip()
        key = (normalize_name(name), tag)
        if not key[0] or not tag or key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def heuristic_extract_reaction_items(text: str) -> List[dict]:
    lowered = text.lower()
    items = []

    for term in SOLVENT_TERMS:
        pattern = r"\b" + re.escape(term.lower()) + r"\b"
        if re.search(pattern, lowered):
            items.append(
                {"name": term, "tag": "solvent", "source": "gt_reaction_conditions"}
            )

    formula_matches = re.findall(
        r"\b(?:[A-Z][a-z]?\d*(?:[A-Z][a-z]?\d*)*(?:[\.\-·][A-Za-z0-9\(\)\[\]]+)*)\b",
        text,
    )
    for match in formula_matches:
        candidate = match.strip()
        if len(candidate) < 2:
            continue
        if not any(char.isalpha() for char in candidate):
            continue
        normalized = normalize_name(candidate)
        tag = "solvent" if normalized in SYNONYM_MAP.values() else "reagent"
        items.append(
            {"name": candidate, "tag": tag, "source": "gt_reaction_conditions"}
        )

    return dedupe_items(items)


def llm_extract_reaction_items(text: str) -> Tuple[List[dict], str]:
    cached = REACTION_CACHE.get(text)
    if cached is not None:
        return cached

    if not text or not text.strip():
        REACTION_CACHE[text] = ([], "")
        return REACTION_CACHE[text]

    system_prompt = (
        "You are a strict extraction system for chemistry procedure text. Output valid "
        "JSON only. Extract ONLY explicit chemical substances/materials from the text "
        "and tag each as solvent or reagent. solvent: liquid medium. reagent: "
        "acids/bases/catalysts/ligands/oxidants/reductants/buffers/additives/salts/"
        "binders/gases/other chemicals used in the procedure. "
        'Schema: {"items":[{"name":"...","tag":"solvent|reagent"}]}. '
        'If none, return {"items":[]}.'
    )
    user_prompt = f"TEXT:\n{text}\n"

    try:
        response = pipeline.get_rcac_client().chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=900,
        )
        parsed = pipeline.parse_json_object(response["content"])
        items = []
        for item in parsed.get("items") or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            tag = str(item.get("tag") or "").strip()
            if not name or tag not in {"solvent", "reagent"}:
                continue
            items.append(
                {"name": name, "tag": tag, "source": "gt_reaction_conditions"}
            )
        items = dedupe_items(items)
        REACTION_CACHE[text] = (items, "gt_reaction_conditions:llm")
        return REACTION_CACHE[text]
    except Exception:
        heuristic_items = heuristic_extract_reaction_items(text)
        REACTION_CACHE[text] = (heuristic_items, "gt_reaction_conditions:heuristic")
        return REACTION_CACHE[text]


def build_gt_tagged_for_pdf(
    gt_rows: Sequence[Dict[str, str]], pdf_name: str
) -> Tuple[dict, List[str]]:
    matched_rows = [
        row for row in gt_rows if filename_matches(row.get("filename", ""), pdf_name)
    ]
    if not matched_rows:
        return {
            "items": [],
            "by_tag": {"product": [], "precursor": [], "solvent": [], "reagent": []},
        }, []

    items = []
    notes = []
    for row in matched_rows:
        for name in split_simple_list(row.get("material_entity", "")):
            items.append(
                {"name": name, "tag": "product", "source": "gt_material_entity"}
            )
        for name in split_simple_list(row.get("precursors", "")):
            items.append({"name": name, "tag": "precursor", "source": "gt_precursors"})
        reaction_text = row.get("reaction_conditions", "") or ""
        reaction_items, note = llm_extract_reaction_items(reaction_text)
        items.extend(reaction_items)
        if note:
            notes.append(note)

    items = dedupe_items(items)
    by_tag = {"product": [], "precursor": [], "solvent": [], "reagent": []}
    for item in items:
        if item["tag"] in by_tag:
            by_tag[item["tag"]].append(item["name"])

    for tag in by_tag:
        unique_names = []
        seen = set()
        for name in by_tag[tag]:
            key = normalize_name(name)
            if key and key not in seen:
                seen.add(key)
                unique_names.append(name)
        by_tag[tag] = unique_names

    return {"items": items, "by_tag": by_tag}, notes


def products_gt_json(gt_tagged: dict) -> dict:
    return {
        "products": [
            {"name": name, "evidence_chunks": []}
            for name in gt_tagged.get("by_tag", {}).get("product", [])
        ]
    }


def stage_b_pred_to_tagged(stage_b: dict) -> dict:
    items = []
    for key, tag in [
        ("precursors", "precursor"),
        ("solvents", "solvent"),
        ("reagents", "reagent"),
    ]:
        for entry in stage_b.get(key) or []:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or "").strip()
            if not name:
                continue
            items.append({"name": name, "tag": tag})
    items = dedupe_items(items)
    by_tag = {"precursor": [], "solvent": [], "reagent": []}
    for item in items:
        by_tag[item["tag"]].append(item["name"])
    return {"items": items, "by_tag": by_tag}


def unique_name_lookup(names: Sequence[str]) -> Dict[str, str]:
    lookup = {}
    for name in names:
        key = normalize_name(name)
        if key and key not in lookup:
            lookup[key] = name
    return lookup


def is_borderline_candidate(pred_name: str, gold_name: str) -> bool:
    pred_norm = normalize_name(pred_name)
    gold_norm = normalize_name(gold_name)
    if not pred_norm or not gold_norm or pred_norm == gold_norm:
        return False
    if pred_norm in gold_norm or gold_norm in pred_norm:
        return True
    score = difflib.SequenceMatcher(None, pred_norm, gold_norm).ratio()
    return score >= 0.74


def llm_judge_leftovers(
    tag: str,
    pred_leftovers: Sequence[str],
    gt_leftovers: Sequence[str],
    enabled: bool,
) -> dict:
    if not enabled or not pred_leftovers or not gt_leftovers:
        return {
            "matches": [],
            "missing": list(gt_leftovers),
            "extras": list(pred_leftovers),
            "comments": "",
        }

    if not any(
        is_borderline_candidate(pred_name, gold_name)
        for pred_name in pred_leftovers
        for gold_name in gt_leftovers
    ):
        return {
            "matches": [],
            "missing": list(gt_leftovers),
            "extras": list(pred_leftovers),
            "comments": "",
        }

    cache_key = json.dumps(
        {"tag": tag, "pred": list(pred_leftovers), "gt": list(gt_leftovers)},
        ensure_ascii=False,
        sort_keys=True,
    )
    if cache_key in JUDGE_CACHE:
        return JUDGE_CACHE[cache_key]

    system_prompt = (
        "You are judging borderline chemical-name equivalence for extraction metrics. "
        "Output valid JSON only. Match only chemically equivalent names or obvious "
        "aliases/formatting variants. Do NOT match different stoichiometries, broader "
        "classes, or related but distinct chemicals. Treat unicode subscripts vs ascii, "
        "hydrate dot variants, whitespace differences, IPA vs isopropyl alcohol, and "
        "DI water vs deionized water as equivalent when appropriate. "
        'Schema: {"matches":[{"pred":"...","gold":"..."}],"missing":[...],"extras":[...],"comments":"..."}.'
    )
    user_prompt = (
        f"TAG: {tag}\n"
        f"PREDICTED LEFTOVERS: {json.dumps(list(pred_leftovers), ensure_ascii=False)}\n"
        f"GT LEFTOVERS: {json.dumps(list(gt_leftovers), ensure_ascii=False)}\n"
    )

    try:
        response = pipeline.get_rcac_client().chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=1000,
        )
        parsed = pipeline.parse_json_object(response["content"])
    except Exception:
        parsed = {}

    valid_pred = {name: normalize_name(name) for name in pred_leftovers}
    valid_gt = {name: normalize_name(name) for name in gt_leftovers}
    used_pred = set()
    used_gt = set()
    matches = []
    for match in parsed.get("matches") or []:
        if not isinstance(match, dict):
            continue
        pred_name = str(match.get("pred") or "").strip()
        gold_name = str(match.get("gold") or "").strip()
        if pred_name not in valid_pred or gold_name not in valid_gt:
            continue
        pred_key = valid_pred[pred_name]
        gold_key = valid_gt[gold_name]
        if pred_key in used_pred or gold_key in used_gt:
            continue
        used_pred.add(pred_key)
        used_gt.add(gold_key)
        matches.append({"pred": pred_name, "gold": gold_name})

    unmatched_pred = [
        name for name in pred_leftovers if normalize_name(name) not in used_pred
    ]
    unmatched_gt = [
        name for name in gt_leftovers if normalize_name(name) not in used_gt
    ]
    result = {
        "matches": matches,
        "missing": unmatched_gt,
        "extras": unmatched_pred,
        "comments": str(parsed.get("comments") or "").strip(),
    }
    JUDGE_CACHE[cache_key] = result
    return result


def compute_tag_metrics(
    pred_names: Sequence[str],
    gt_names: Sequence[str],
    tag: str,
    use_llm_judge: bool,
) -> Tuple[dict, str]:
    pred_lookup = unique_name_lookup(pred_names)
    gt_lookup = unique_name_lookup(gt_names)

    pred_norms = set(pred_lookup.keys())
    gt_norms = set(gt_lookup.keys())
    exact_matches = pred_norms & gt_norms

    pred_leftovers = [pred_lookup[key] for key in pred_norms - exact_matches]
    gt_leftovers = [gt_lookup[key] for key in gt_norms - exact_matches]

    judge_result = llm_judge_leftovers(
        tag=tag,
        pred_leftovers=sorted(pred_leftovers, key=normalize_name),
        gt_leftovers=sorted(gt_leftovers, key=normalize_name),
        enabled=use_llm_judge,
    )

    matched_pred = set(exact_matches)
    matched_gt = set(exact_matches)
    for match in judge_result.get("matches", []):
        matched_pred.add(normalize_name(match["pred"]))
        matched_gt.add(normalize_name(match["gold"]))

    extras = [pred_lookup[key] for key in pred_norms if key not in matched_pred]
    missing = [gt_lookup[key] for key in gt_norms if key not in matched_gt]

    tp = len(matched_pred)
    fp = len(extras)
    fn = len(missing)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    metrics = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "missing": sorted(missing, key=normalize_name),
        "extras": sorted(extras, key=normalize_name),
    }
    return metrics, judge_result.get("comments", "")


def gated_metrics(
    pred_names: Sequence[str], gt_names: Sequence[str], product_correct: bool
) -> dict:
    pred_lookup = unique_name_lookup(pred_names)
    gt_lookup = unique_name_lookup(gt_names)
    if product_correct:
        return {}
    return {
        "tp": 0,
        "fp": len(pred_lookup),
        "fn": len(gt_lookup),
        "precision": 0.0,
        "recall": 0.0,
        "missing": sorted(gt_lookup.values(), key=normalize_name),
        "extras": sorted(pred_lookup.values(), key=normalize_name),
    }


def micro_metrics(per_tag_metrics: Dict[str, dict]) -> dict:
    tp = sum(metric.get("tp", 0) for metric in per_tag_metrics.values())
    fp = sum(metric.get("fp", 0) for metric in per_tag_metrics.values())
    fn = sum(metric.get("fn", 0) for metric in per_tag_metrics.values())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST_CSV)
    parser.add_argument("--gt-csv", default=DEFAULT_GT_CSV)
    parser.add_argument("--k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--out", default=DEFAULT_OUT_CSV)
    parser.add_argument("--model", default=pipeline.RCAC_MODEL)
    parser.add_argument("--max-context-chars", type=int, default=DEFAULT_MAX_CONTEXT_CHARS)
    parser.add_argument(
        "--disable-llm-judge",
        action="store_true",
        help="Disable the optional LLM judge fallback for borderline matches.",
    )
    args = parser.parse_args()

    use_llm_judge = USE_LLM_JUDGE_BY_DEFAULT and not args.disable_llm_judge
    manifest_rows = pipeline.load_manifest_rows(manifest_csv=args.manifest)
    gt_rows = load_csv_rows(args.gt_csv)

    output_rows = []
    for manifest_row in manifest_rows:
        pdf_name = (manifest_row.get("paper_name") or "").strip()
        if not pdf_name:
            continue

        gt_tagged, gt_notes = build_gt_tagged_for_pdf(gt_rows, pdf_name)
        if not gt_tagged.get("items"):
            continue

        stage_a = {"products": []}
        stage_b = pipeline.empty_stage_b()
        llm_notes = list(gt_notes)

        try:
            result = pipeline.run_two_stage(
                pdf_name=pdf_name,
                top_k=args.k,
                model=args.model,
                max_context_chars=args.max_context_chars,
                manifest_csv=args.manifest,
            )
            stage_a = result["stage_a"]
            stage_b = result["stage_b"]
        except Exception as exc:
            llm_notes.append(f"pipeline_error:{exc}")

        pred_products = [
            item.get("name")
            for item in stage_a.get("products", [])
            if item.get("name")
        ]
        gt_products = gt_tagged.get("by_tag", {}).get("product", [])

        product_metrics, product_judge_comment = compute_tag_metrics(
            pred_names=pred_products,
            gt_names=gt_products,
            tag="product",
            use_llm_judge=use_llm_judge,
        )
        if product_judge_comment:
            llm_notes.append(f"product_judge:{product_judge_comment}")

        product_correct = (
            product_metrics["tp"] == len(unique_name_lookup(pred_products))
            and product_metrics["tp"] == len(unique_name_lookup(gt_products))
        )

        stage_b_tagged = stage_b_pred_to_tagged(stage_b)
        ungated_per_tag = {}
        gated_per_tag = {}

        for tag in ["precursor", "solvent", "reagent"]:
            pred_names = stage_b_tagged.get("by_tag", {}).get(tag, [])
            gt_names = gt_tagged.get("by_tag", {}).get(tag, [])
            metrics, judge_comment = compute_tag_metrics(
                pred_names=pred_names,
                gt_names=gt_names,
                tag=tag,
                use_llm_judge=use_llm_judge,
            )
            ungated_per_tag[tag] = metrics
            gated_per_tag[tag] = metrics if product_correct else gated_metrics(
                pred_names, gt_names, product_correct=False
            )
            if judge_comment:
                llm_notes.append(f"{tag}_judge:{judge_comment}")

        ungated_micro = micro_metrics(ungated_per_tag)
        gated_micro = micro_metrics(gated_per_tag)
        if stage_b.get("comments"):
            llm_notes.append(f"stageB:{stage_b['comments']}")

        output_rows.append(
            {
                "pdf_name": pdf_name,
                "products_pred_json": json.dumps(stage_a, ensure_ascii=False),
                "products_gt_json": json.dumps(
                    products_gt_json(gt_tagged), ensure_ascii=False
                ),
                "stageB_pred_json": json.dumps(stage_b, ensure_ascii=False),
                "gt_tagged_json": json.dumps(gt_tagged, ensure_ascii=False),
                "product_precision": product_metrics["precision"],
                "product_recall": product_metrics["recall"],
                "product_correct": product_correct,
                "gated_overall_precision": gated_micro["precision"],
                "gated_overall_recall": gated_micro["recall"],
                "ungated_overall_precision": ungated_micro["precision"],
                "ungated_overall_recall": ungated_micro["recall"],
                "per_tag_metrics_json_gated": json.dumps(
                    gated_per_tag, ensure_ascii=False
                ),
                "per_tag_metrics_json_ungated": json.dumps(
                    ungated_per_tag, ensure_ascii=False
                ),
                "llm_comments": " | ".join(note for note in llm_notes if note),
            }
        )

    fieldnames = [
        "pdf_name",
        "products_pred_json",
        "products_gt_json",
        "stageB_pred_json",
        "gt_tagged_json",
        "product_precision",
        "product_recall",
        "product_correct",
        "gated_overall_precision",
        "gated_overall_recall",
        "ungated_overall_precision",
        "ungated_overall_recall",
        "per_tag_metrics_json_gated",
        "per_tag_metrics_json_ungated",
        "llm_comments",
    ]

    with open(args.out, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in output_rows:
            writer.writerow(row)

    print(f"Wrote {args.out} ({len(output_rows)} rows)")


if __name__ == "__main__":
    main()
