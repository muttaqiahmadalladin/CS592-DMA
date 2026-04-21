# #!/usr/bin/env python
# """
# retrieve.py

# Usage:
#   python retrieve.py --pdf "some_paper.pdf" --q "your question" --k 6

# What it does:
# - Loads a manifest CSV from a path defined in this file (MANIFEST_CSV).
# - Finds the row matching --pdf (exact match on paper_name).
# - For EACH available section in that paper, retrieves top-k chunks from Chroma.
# - Prints them (chunk_id, distance, short preview).

# Assumes:
# - You already indexed papers into persistent Chroma at CHROMA_PERSIST_DIR.
# - OPENAI_API_KEY is exported in your environment.
# """

# import os
# import csv
# import argparse
# from typing import Dict, List, Optional

# import chromadb
# from chromadb.utils import embedding_functions


# # =========================
# # EDIT THESE TWO PATHS
# # =========================
# MANIFEST_CSV = "./papers_manifest.csv"  # <--- put your manifest here
# CHROMA_PERSIST_DIR = "./chroma_papers"  # <--- same as your indexer
# CHROMA_COLLECTION_NAME = "papers_rag"  # <--- same as your indexer


# # =========================
# # OpenAI embedding config
# # =========================
# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
# if not OPENAI_API_KEY:
#     raise RuntimeError("OPENAI_API_KEY is not set. Run: export OPENAI_API_KEY='...'")

# EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")


# # =========================
# # Chroma helpers
# # =========================
# def chroma_client() -> chromadb.PersistentClient:
#     os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
#     return chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)


# def chroma_collection(client: chromadb.PersistentClient):
#     ef = embedding_functions.OpenAIEmbeddingFunction(
#         api_key=OPENAI_API_KEY, model_name=EMBED_MODEL
#     )
#     return client.get_or_create_collection(
#         name=CHROMA_COLLECTION_NAME,
#         embedding_function=ef,
#         metadata={"hnsw:space": "cosine"},
#     )


# def build_where(
#     paper_id: Optional[str] = None, section: Optional[str] = None
# ) -> Optional[dict]:
#     """
#     Your Chroma version expects a single top-level operator in 'where'.
#     We use {'$and': [...]} when filtering on more than one field.
#     """
#     clauses = []
#     if paper_id:
#         clauses.append({"paper_id": paper_id})
#     if section:
#         clauses.append({"section": section})

#     if not clauses:
#         return None
#     if len(clauses) == 1:
#         return clauses[0]
#     return {"$and": clauses}


# # =========================
# # Manifest helpers
# # =========================
# def load_manifest_rows() -> List[Dict]:
#     if not os.path.exists(MANIFEST_CSV):
#         raise FileNotFoundError(f"Manifest not found: {MANIFEST_CSV}")
#     with open(MANIFEST_CSV, "r", encoding="utf-8") as f:
#         return list(csv.DictReader(f))


# def find_manifest_row(pdf_name: str, rows: List[Dict]) -> Dict:
#     """
#     Exact match on paper_name. Keep it strict to avoid wrong-paper retrieval.
#     """
#     pdf_name = pdf_name.strip()
#     for r in rows:
#         if (r.get("paper_name") or "").strip() == pdf_name:
#             return r
#     raise ValueError(f"PDF name not found in manifest: {pdf_name}")


# def parse_sections(sections_available: str) -> List[str]:
#     parts = [p.strip() for p in (sections_available or "").split("|") if p.strip()]
#     # canonical ordering if present
#     order = ["abstract", "introduction", "methods", "results", "discussion"]
#     ordered = [s for s in order if s in parts]
#     extras = [s for s in parts if s not in ordered]
#     return ordered + extras


# # =========================
# # Retrieval core
# # =========================
# def retrieve_topk_per_section(
#     pdf_name: str, question: str, top_k: int = 6
# ) -> Dict[str, List[Dict]]:
#     rows = load_manifest_rows()
#     row = find_manifest_row(pdf_name, rows)

#     paper_id = (row.get("paper_id") or "").strip()
#     if not paper_id:
#         raise ValueError(f"paper_id missing in manifest for: {pdf_name}")

#     sections = parse_sections(row.get("sections_available", ""))

#     client = chroma_client()
#     col = chroma_collection(client)

#     results: Dict[str, List[Dict]] = {}

#     for sec in sections:
#         where = build_where(paper_id=paper_id, section=sec)
#         res = col.query(query_texts=[question], n_results=top_k, where=where)

#         docs = res.get("documents", [[]])[0]
#         metas = res.get("metadatas", [[]])[0]
#         dists = res.get("distances", [[]])[0]
#         ids = res.get("ids", [[]])[0]

#         hits = []
#         for _id, doc, meta, dist in zip(ids, docs, metas, dists):
#             hits.append({"id": _id, "distance": dist, "text": doc, "metadata": meta})

#         results[sec] = hits

#     return results


# from openai import OpenAI
# import os

# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
# CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")


# def section_wise_extract_with_llm(
#     query: str,
#     results_by_section: dict,
#     per_section_max_chars: int = 12000,
#     model: str = CHAT_MODEL,
# ) -> dict:
#     """
#     Takes:
#       - query: user question
#       - results_by_section: output of retrieve_topk_per_section(...)
#         { section_name: [ {id, distance, text, metadata}, ... ], ... }

#     Returns:
#       dict with per-section LLM outputs + a merged summary.
#       {
#         "per_section": { "abstract": "...", "results": "...", ... },
#         "merged": "..."
#       }

#     Behavior:
#       - LLM processes each section independently
#       - Each per-section response must cite chunk_ids like [paper:section:i]
#       - If section doesn't contain answer: "Not found in provided evidence."
#     """

#     if not OPENAI_API_KEY:
#         raise RuntimeError(
#             "OPENAI_API_KEY is not set. Export it before calling this function."
#         )

#     client = OpenAI(api_key=OPENAI_API_KEY)

#     per_section_outputs = {}

#     # 1) Per-section extraction
#     for section, hits in results_by_section.items():
#         if not hits:
#             per_section_outputs[section] = "Not found in provided evidence."
#             continue

#         # Build evidence text (cap size)
#         evidence_parts = []
#         used = 0
#         for h in hits:
#             cid = h["id"]
#             txt = (h["text"] or "").strip()
#             block = f"\n[CHUNK {cid}]\n{txt}\n"
#             if used + len(block) > per_section_max_chars:
#                 break
#             evidence_parts.append(block)
#             used += len(block)

#         evidence = "\n".join(evidence_parts).strip()

#         system = (
#             "You are a precise information extraction assistant for peer-reviewed chemistry papers.\n"
#             "You will be given ONE paper section worth of retrieved chunks.\n"
#             "Rules:\n"
#             "1) Use ONLY the provided chunks as evidence.\n"
#             "2) If the answer is not in this section's chunks, output exactly: Not found in provided evidence.\n"
#             "3) When you state any fact, cite the chunk id in brackets like [paper:section:i].\n"
#             "4) Prefer exhaustive extraction if the question asks for 'all' items.\n"
#             "5) Preserve units, conditions, and chemical names exactly as written.\n"
#         )

#         user = (
#             f"SECTION: {section}\n"
#             f"QUESTION: {query}\n\n"
#             f"EVIDENCE CHUNKS:\n{evidence}\n\n"
#             "Task: Answer the QUESTION using only these chunks."
#         )

#         resp = client.chat.completions.create(
#             model=model,
#             messages=[
#                 {"role": "system", "content": system},
#                 {"role": "user", "content": user},
#             ],
#             temperature=0.0,
#         )
#         per_section_outputs[section] = resp.choices[0].message.content.strip()

#     # 2) Merge across sections (optional but usually helpful)
#     #    This step consolidates + de-duplicates + resolves conflicts.
#     merge_system = (
#         "You are consolidating section-wise extracted answers from a chemistry paper.\n"
#         "Rules:\n"
#         "1) Merge into ONE final answer.\n"
#         "2) De-duplicate items.\n"
#         "3) If multiple sections disagree, keep both and note the conflict.\n"
#         "4) Keep citations from the section-wise answers.\n"
#         "5) If everything is 'Not found', output: Not found in provided evidence.\n"
#     )

#     merge_user = (
#         f"QUESTION: {query}\n\n"
#         "SECTION-WISE ANSWERS:\n"
#         + "\n\n".join([f"[{sec}]\n{txt}" for sec, txt in per_section_outputs.items()])
#         + "\n\nNow produce the final merged answer."
#     )

#     merge_resp = client.chat.completions.create(
#         model=model,
#         messages=[
#             {"role": "system", "content": merge_system},
#             {"role": "user", "content": merge_user},
#         ],
#         temperature=0.0,
#     )

#     merged = merge_resp.choices[0].message.content.strip()

#     return {"per_section": per_section_outputs, "merged": merged}


# # results = retrieve_topk_per_section(
# #     "sciadv.adx3927.pdf", "what are all the chemicals used in this study?", top_k=6
# # )
# # for sec, hits in results.items():
# #     print(f"### SECTION: {sec} (hits={len(hits)})")
# #     if not hits:
# #         print("  (no hits)\n")
# #         continue

# #     for h in hits:
# #         cid = h["id"]
# #         dist = h["distance"]
# #         preview = (h["text"] or "")[:450].replace("\n", " ")
# #         print(f"- {cid} | dist={dist:.4f}")
# #         print(f"  {preview}")
# #     print()

# results = retrieve_topk_per_section(
#     "sciadv.adx3927.pdf", "what are all the chemicals used in this study?", top_k=6
# )

# out = section_wise_extract_with_llm(
#     query="what are all the chemicals used in this study?", results_by_section=results
# )

# print("\n=== PER SECTION ===")
# for sec, ans in out["per_section"].items():
#     print(f"\n--- {sec} ---\n{ans}")

# print("\n=== MERGED FINAL ===\n")
# print(out["merged"])


# # =========================
# # CLI
# # =========================
# # def main():
# #     ap = argparse.ArgumentParser()
# #     ap.add_argument(
# #         "--pdf", required=True, help="Exact PDF filename as in manifest (paper_name)"
# #     )
# #     ap.add_argument("--q", required=True, help="Question")
# #     ap.add_argument("--k", type=int, default=6, help="Top-k per section")
# #     ap.add_argument(
# #         "--preview", type=int, default=450, help="Preview characters per chunk"
# #     )
# #     args = ap.parse_args()

# #     results = retrieve_topk_per_section(args.pdf, args.q, top_k=args.k)

# #     print("\n====================================================")
# #     print(f"MANIFEST: {MANIFEST_CSV}")
# #     print(f"PDF     : {args.pdf}")
# #     print(f"Q       : {args.q}")
# #     print("====================================================\n")

# #     for sec, hits in results.items():
# #         print(f"### SECTION: {sec} (hits={len(hits)})")
# #         if not hits:
# #             print("  (no hits)\n")
# #             continue

# #         for h in hits:
# #             cid = h["id"]
# #             dist = h["distance"]
# #             preview = (h["text"] or "")[: args.preview].replace("\n", " ")
# #             print(f"- {cid} | dist={dist:.4f}")
# #             print(f"  {preview}")
# #         print()


# # if __name__ == "__main__":
# #     main()
# """
# Agentic retry loop for your section-wise RAG.

# You already have:
# - retrieve_topk_per_section(pdf_name, question, top_k=6) -> dict[section] = hits[]
# - section_wise_extract_with_llm(query, results_by_section) -> {"per_section":..., "merged":...}

# This adds:
# - agentic_answer(...) that:
#   1) retrieves
#   2) extracts section-wise + merges
#   3) asks an LLM judge if answer is acceptable
#   4) if not, judge returns which sections to re-search + what top_k to use (+ optional rewritten query)
#   5) loops until acceptable or max_retries

# NOTE: You must have OPENAI_API_KEY set in env.
# """

# import os
# import json
# from typing import Dict, List, Optional, Tuple
# from openai import OpenAI

# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
# CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")

# if not OPENAI_API_KEY:
#     raise RuntimeError("OPENAI_API_KEY not set. Export it before running.")

# _client = OpenAI(api_key=OPENAI_API_KEY)


# # -----------------------------
# # Helper: keep only selected sections from a full retrieve_topk_per_section() dict
# # -----------------------------
# def filter_sections(
#     results_by_section: Dict[str, List[dict]], sections: Optional[List[str]]
# ) -> Dict[str, List[dict]]:
#     """
#     If sections is None or ['all'], return unchanged.
#     Else return dict with only requested sections that exist.
#     """
#     if not sections:
#         return results_by_section
#     if len(sections) == 1 and sections[0].lower() == "all":
#         return results_by_section
#     wanted = set(s.lower() for s in sections)
#     return {
#         sec: hits for sec, hits in results_by_section.items() if sec.lower() in wanted
#     }


# # -----------------------------
# # LLM Judge: decide accept vs retry + next retrieval parameters
# # -----------------------------
# def judge_answer_and_plan_retry(
#     query: str,
#     merged_answer: str,
#     per_section_answers: Dict[str, str],
#     available_sections: List[str],
#     current_top_k: int,
#     attempt: int,
#     max_top_k: int = 30,
#     model: str = CHAT_MODEL,
# ) -> Dict:
#     """
#     Returns a dict:
#     {
#       "acceptable": bool,
#       "reason": str,
#       "next_sections": ["methods","results"] | ["all"],
#       "next_top_k": int,
#       "query_rewrite": str | null
#     }

#     The judge is instructed to:
#     - require citations for factual claims
#     - detect when question asks for exhaustive extraction ("all chemicals")
#     - decide which section(s) likely contain missing info
#     - increase top_k if needed
#     - optionally rewrite query to improve retrieval
#     """
#     sys = (
#         "You are a strict QA judge for a retrieval-augmented system over scientific papers.\n"
#         "You will be given: the user question, section-wise extracted answers, and a merged answer.\n"
#         "Your job:\n"
#         "1) Decide if the merged answer is acceptable.\n"
#         "2) If not acceptable, plan the NEXT retrieval attempt by specifying which section(s) to search and what top_k to use.\n"
#         "Rules:\n"
#         "- If the question asks for 'all' items, the answer must be a reasonably comprehensive LIST, not a vague paragraph.\n"
#         "- Any factual claim should have at least one citation like [paper:section:i].\n"
#         "- If the answer is 'Not found in provided evidence.' but it's plausible evidence exists, recommend retry.\n"
#         "- Choose next_sections only from the available sections list you are given, or use ['all'].\n"
#         "- next_top_k must be between 4 and max_top_k.\n"
#         "- If retrying, prefer changing something: broaden sections, increase top_k, or rewrite the query.\n"
#         "Output MUST be valid JSON with keys: acceptable, reason, next_sections, next_top_k, query_rewrite.\n"
#     )

#     # Provide section-wise answers compactly
#     sections_blob = "\n\n".join(
#         [f"[{sec}]\n{ans}" for sec, ans in per_section_answers.items()]
#     )

#     user = (
#         f"Question: {query}\n\n"
#         f"Attempt: {attempt}\n"
#         f"Current top_k: {current_top_k}\n"
#         f"Available sections: {available_sections}\n"
#         f"max_top_k: {max_top_k}\n\n"
#         f"Section-wise answers:\n{sections_blob}\n\n"
#         f"Merged answer:\n{merged_answer}\n\n"
#         "Return JSON now."
#     )

#     resp = _client.chat.completions.create(
#         model=model,
#         messages=[
#             {"role": "system", "content": sys},
#             {"role": "user", "content": user},
#         ],
#         temperature=0.0,
#     )
#     raw = resp.choices[0].message.content.strip()

#     # Robust JSON parse (handle accidental code fences)
#     raw = raw.strip()
#     if raw.startswith("```"):
#         raw = raw.strip("`")
#         # try to remove leading 'json' label
#         raw = raw.replace("json", "", 1).strip()

#     try:
#         plan = json.loads(raw)
#     except Exception:
#         # fallback: if model output isn't valid JSON, force a safe retry plan
#         plan = {
#             "acceptable": False,
#             "reason": "Judge returned invalid JSON; retrying with broader retrieval.",
#             "next_sections": ["all"],
#             "next_top_k": min(max_top_k, max(current_top_k + 6, 12)),
#             "query_rewrite": None,
#         }

#     # Validate / clamp
#     plan.setdefault("acceptable", False)
#     plan.setdefault("reason", "")
#     plan.setdefault("next_sections", ["all"])
#     plan.setdefault("next_top_k", min(max_top_k, max(current_top_k + 6, 12)))
#     plan.setdefault("query_rewrite", None)

#     # Clamp top_k
#     try:
#         k = int(plan["next_top_k"])
#     except Exception:
#         k = min(max_top_k, max(current_top_k + 6, 12))
#     k = max(4, min(max_top_k, k))
#     plan["next_top_k"] = k

#     # Sanitize next_sections
#     secs = plan.get("next_sections", ["all"])
#     if not isinstance(secs, list) or not secs:
#         secs = ["all"]
#     secs_norm = [str(s).lower().strip() for s in secs if str(s).strip()]
#     if secs_norm != ["all"]:
#         avail_norm = set(s.lower() for s in available_sections)
#         secs_norm = [s for s in secs_norm if s in avail_norm]
#         if not secs_norm:
#             secs_norm = ["all"]
#     plan["next_sections"] = secs_norm

#     # query rewrite
#     qr = plan.get("query_rewrite", None)
#     if qr is not None:
#         qr = str(qr).strip()
#         if qr == "" or qr.lower() in ("null", "none"):
#             qr = None
#     plan["query_rewrite"] = qr

#     return plan


# # -----------------------------
# # Agentic loop: retrieval -> extraction -> judge -> retry
# # -----------------------------
# def agentic_answer(
#     pdf_name: str,
#     query: str,
#     max_retries: int = 2,
#     initial_top_k: int = 6,
#     max_top_k: int = 30,
#     model: str = CHAT_MODEL,
# ):
#     """
#     Returns a dict with:
#     {
#       "final_answer": str,
#       "accepted": bool,
#       "attempts": [
#          {
#            "attempt": int,
#            "top_k": int,
#            "sections": ["all"] or [...]
#            "used_query": str,
#            "merged_answer": str,
#            "per_section": {...},
#            "judge": {...}
#          }, ...
#       ]
#     }
#     """
#     attempts = []

#     # We need a list of available sections for the paper.
#     # Easiest: call retrieve_topk_per_section once, then use its keys.
#     # (This assumes your retrieve_topk_per_section uses the manifest internally.)
#     current_top_k = initial_top_k
#     current_query = query
#     current_sections = ["all"]

#     for attempt in range(1, max_retries + 2):  # includes first attempt + retries
#         # 1) retrieve section-wise
#         all_sections_results = retrieve_topk_per_section(
#             pdf_name, current_query, top_k=current_top_k
#         )
#         available_sections = list(all_sections_results.keys())

#         # optionally filter to judge-specified sections
#         results = filter_sections(all_sections_results, current_sections)

#         # 2) extract per-section + merge (your existing function)
#         extracted = section_wise_extract_with_llm(
#             query=current_query,
#             results_by_section=results,
#             per_section_max_chars=12000,
#             model=model,
#         )
#         per_section = extracted["per_section"]
#         merged = extracted["merged"]

#         # 3) judge + plan retry
#         judge = judge_answer_and_plan_retry(
#             query=query,  # judge against ORIGINAL user intent
#             merged_answer=merged,
#             per_section_answers=per_section,
#             available_sections=available_sections,
#             current_top_k=current_top_k,
#             attempt=attempt,
#             max_top_k=max_top_k,
#             model=model,
#         )

#         attempts.append(
#             {
#                 "attempt": attempt,
#                 "top_k": current_top_k,
#                 "sections": current_sections,
#                 "used_query": current_query,
#                 "merged_answer": merged,
#                 "per_section": per_section,
#                 "judge": judge,
#             }
#         )

#         if judge.get("acceptable", False):
#             return {"final_answer": merged, "accepted": True, "attempts": attempts}

#         # If we're out of retries, stop
#         if attempt >= (max_retries + 1):
#             break

#         # 4) apply judge plan for next iteration
#         current_sections = judge.get("next_sections", ["all"])
#         current_top_k = judge.get("next_top_k", min(max_top_k, current_top_k + 6))
#         current_query = judge.get("query_rewrite") or current_query

#     # If never accepted:
#     return {
#         "final_answer": attempts[-1]["merged_answer"]
#         if attempts
#         else "Not found in provided evidence.",
#         "accepted": False,
#         "attempts": attempts,
#     }


# # -----------------------------
# # Example usage
# # -----------------------------
# out = agentic_answer(
#     pdf_name="sciadv.adx3927.pdf",
#     query="what are all the chemicals used in this study?",
#     max_retries=2,
#     initial_top_k=6,
# )
# print("ACCEPTED:", out["accepted"])
# print(out["final_answer"])
# print("Attempts:", len(out["attempts"]))

# # ============================================================
# # EVAL SCRIPT (ADD THIS TO YOUR EXISTING FILE)
# # Hard-coded paths + uses your existing functions:
# #   - retrieve_topk_per_section(...)
# #   - section_wise_extract_with_llm(...)
# #   - agentic_answer(...)
# #
# # Output: eval_results.csv with 8 columns:
# #   pdf_name,
# #   q1_material_entities_output,
# #   q2_precursors_output,
# #   q3_reagents_output,
# #   q4_metadata_output,
# #   ground_truth_compiled,
# #   recall,
# #   llm_missing_and_comments
# # ============================================================

# import csv
# import re
# import json
# from typing import List, Dict

# # ---- HARD CODE THESE PATHS ----
# GT_PATH = "./New Microsoft Excel Worksheet.xlsx - Sheet1.csv"  # <-- save your pasted GT table here (tsv or csv)
# EVAL_OUT_CSV = "./eval_results.csv"  # <-- output
# # Uses your existing MANIFEST_CSV constant already set above: "./papers_manifest.csv"

# # ---- 4 QUERIES (PROMPTS) ----
# Q1_MATERIAL = (
#     "Extract the MATERIAL ENTITIES (final product / target compound(s) / synthesized materials) "
#     "reported in this paper. Return chemical names/formulas exactly as written."
# )

# Q2_PRECURSORS = (
#     "Extract the PRECURSORS (raw materials / metal salts / oxides / powders) that contribute elements "
#     "to the final product. Return chemical names/formulas exactly as written."
# )

# Q3_REAGENTS = (
#     "Extract the REAGENTS (solvents, acids/bases, catalysts, ligands, buffers, additives, oxidants/reductants) "
#     "used in the synthesis or experiments. Return chemical names/formulas exactly as written."
# )

# Q4_METADATA = (
#     "Extract LITERATURE METADATA / PROVENANCE: DOI, article title, authors, journal name, year of publication, "
#     "and publisher (AAAS / Nature Publication Group / ACS / RSC / Wiley-VCH / Elsevier)."
# )


# # ------------------------------------------------------------
# # Ground Truth loading + compiling GT chemicals per PDF
# # ------------------------------------------------------------
# def _sniff_delimiter(path: str) -> str:
#     with open(path, "r", encoding="utf-8", errors="ignore") as f:
#         sample = f.read(4096)
#     if "\t" in sample and sample.count("\t") > sample.count(","):
#         return "\t"
#     return ","


# def load_gt_rows(gt_path: str) -> List[Dict]:
#     delim = _sniff_delimiter(gt_path)
#     with open(gt_path, "r", encoding="utf-8", errors="ignore") as f:
#         return list(csv.DictReader(f, delimiter=delim))


# def _loose_match(gt_filename: str, pdf_name: str) -> bool:
#     """
#     Loose match: handles cases like
#       GT filename = sciadv.adx3927
#       manifest/pdf_name = sciadv.adx3927.pdf
#     """
#     a = (gt_filename or "").strip()
#     b = (pdf_name or "").strip()
#     if not a or not b:
#         return False
#     return a == b or a in b or b in a or a.replace(".pdf", "") in b.replace(".pdf", "")


# def _split_tokens(s: str) -> List[str]:
#     """
#     Very light splitter for GT chemicals; we keep it simple.
#     """
#     if not s:
#         return []
#     s = s.strip().strip('"')
#     s = re.sub(r"^\((.*)\)$", r"\1", s)  # remove surrounding parentheses
#     # split on comma/semicolon; keep "·" etc intact
#     parts = re.split(r"\s*[,;]\s*", s)
#     parts = [p.strip().strip('"') for p in parts if p.strip()]
#     return parts


# def compile_gt_for_pdf(gt_rows: List[Dict], pdf_name: str) -> Dict:
#     """
#     Build a GT chemical set from:
#       - material_entity
#       - precursors
#       - reaction_conditions  (often contains solvents/reagents)
#     Return:
#       { "gt_list": [...], "gt_text": "A;B;C", "matched_rows": [...] }
#     """
#     matched = [r for r in gt_rows if _loose_match(r.get("filename", ""), pdf_name)]

#     gt_items: List[str] = []
#     for r in matched:
#         gt_items += _split_tokens(r.get("material_entity", ""))
#         gt_items += _split_tokens(r.get("precursors", ""))
#         gt_items += _split_tokens(r.get("reaction_conditions", ""))

#     # de-dup (case-insensitive)
#     seen = set()
#     uniq = []
#     for x in gt_items:
#         k = x.lower()
#         if k not in seen:
#             seen.add(k)
#             uniq.append(x)

#     return {"gt_list": uniq, "gt_text": "; ".join(uniq), "matched_rows": matched}


# # ------------------------------------------------------------
# # LLM recall scorer: only cares about GT items missed
# # ------------------------------------------------------------
# def llm_score_recall_missing(
#     pdf_name: str,
#     gt_list: List[str],
#     q1_out: str,
#     q2_out: str,
#     q3_out: str,
#     model: str = CHAT_MODEL,
# ) -> Dict:
#     """
#     Returns dict:
#       { "recall": float, "missing": [..], "comment": str }
#     Extra detections do NOT hurt.
#     """
#     system = (
#         "You are evaluating an extraction system for chemistry papers.\n"
#         "We ONLY care about RECALL: which GT items were found.\n"
#         "Extra predicted chemicals do NOT hurt.\n"
#         "Treat common formatting variants as the same (Li₂CO₃ == Li2CO3, hydrate dot variants, etc.).\n"
#         "Output MUST be valid JSON with keys: recall, missing, comment.\n"
#         "recall is between 0 and 1.\n"
#     )
#     user = (
#         f"PDF: {pdf_name}\n\n"
#         f"GROUND TRUTH ITEMS (list):\n{gt_list}\n\n"
#         "SYSTEM OUTPUTS:\n"
#         f"[Q1 MATERIAL ENTITIES OUTPUT]\n{q1_out}\n\n"
#         f"[Q2 PRECURSORS OUTPUT]\n{q2_out}\n\n"
#         f"[Q3 REAGENTS OUTPUT]\n{q3_out}\n\n"
#         "Task:\n"
#         "1) Determine which GT items are present in the outputs (Q1-Q3).\n"
#         "2) Compute recall = matched/total.\n"
#         "3) Return missing GT items and a short comment explaining likely why they were missed.\n"
#         "Return JSON only."
#     )

#     resp = _client.chat.completions.create(
#         model=model,
#         messages=[
#             {"role": "system", "content": system},
#             {"role": "user", "content": user},
#         ],
#         temperature=0.0,
#     )
#     raw = resp.choices[0].message.content.strip()

#     cleaned = raw.strip()
#     if cleaned.startswith("```"):
#         cleaned = cleaned.strip("`")
#         cleaned = cleaned.replace("json", "", 1).strip()

#     try:
#         parsed = json.loads(cleaned)
#     except Exception:
#         parsed = {
#             "recall": None,
#             "missing": [],
#             "comment": f"Invalid JSON from judge. Raw: {raw[:200]}...",
#         }

#     parsed.setdefault("recall", None)
#     parsed.setdefault("missing", [])
#     parsed.setdefault("comment", "")
#     return parsed


# # ------------------------------------------------------------
# # Main eval runner
# # ------------------------------------------------------------
# def run_eval_on_manifest_subset():
#     # Load GT + manifest
#     gt_rows = load_gt_rows(GT_PATH)
#     manifest_rows = load_manifest_rows()

#     # For v1: only evaluate PDFs that have GT matches
#     eval_rows = []

#     for m in manifest_rows:
#         pdf_name = (m.get("paper_name") or "").strip()
#         if not pdf_name:
#             continue

#         gt_bundle = compile_gt_for_pdf(gt_rows, pdf_name)
#         gt_list = gt_bundle["gt_list"]
#         gt_text = gt_bundle["gt_text"]

#         # Skip if no GT rows found for this file
#         if not gt_list:
#             continue

#         print(f"\n=== EVAL: {pdf_name} | GT items={len(gt_list)} ===")

#         # ---- Run 4 queries (agentic loop enabled) ----
#         # You can set max_retries=0 if you want to disable agentic retries.
#         out1 = agentic_answer(
#             pdf_name=pdf_name, query=Q1_MATERIAL, max_retries=1, initial_top_k=6
#         )
#         out2 = agentic_answer(
#             pdf_name=pdf_name, query=Q2_PRECURSORS, max_retries=1, initial_top_k=6
#         )
#         out3 = agentic_answer(
#             pdf_name=pdf_name, query=Q3_REAGENTS, max_retries=1, initial_top_k=6
#         )
#         out4 = agentic_answer(
#             pdf_name=pdf_name, query=Q4_METADATA, max_retries=1, initial_top_k=6
#         )

#         q1_text = out1["final_answer"]
#         q2_text = out2["final_answer"]
#         q3_text = out3["final_answer"]
#         q4_text = out4["final_answer"]

#         # ---- LLM recall scorer (recall-only + missing list) ----
#         score = llm_score_recall_missing(
#             pdf_name=pdf_name,
#             gt_list=gt_list,
#             q1_out=q1_text,
#             q2_out=q2_text,
#             q3_out=q3_text,
#             model=CHAT_MODEL,
#         )

#         recall = score.get("recall", "")
#         missing = score.get("missing", [])
#         comment = score.get("comment", "")

#         missing_str = "; ".join(missing) if isinstance(missing, list) else str(missing)
#         comments_str = f"Missing: {missing_str} | Comment: {comment}".strip()

#         eval_rows.append(
#             {
#                 "pdf_name": pdf_name,
#                 "q1_material_entities_output": q1_text,
#                 "q2_precursors_output": q2_text,
#                 "q3_reagents_output": q3_text,
#                 "q4_metadata_output": q4_text,
#                 "ground_truth_compiled": gt_text,
#                 "recall": recall,
#                 "llm_missing_and_comments": comments_str,
#             }
#         )

#     # Write eval CSV
#     fieldnames = [
#         "pdf_name",
#         "q1_material_entities_output",
#         "q2_precursors_output",
#         "q3_reagents_output",
#         "q4_metadata_output",
#         "ground_truth_compiled",
#         "recall",
#         "llm_missing_and_comments",
#     ]
#     with open(EVAL_OUT_CSV, "w", newline="", encoding="utf-8") as f:
#         w = csv.DictWriter(f, fieldnames=fieldnames)
#         w.writeheader()
#         for r in eval_rows:
#             w.writerow(r)

#     print("\n====================================")
#     print(f"Eval complete. Rows written: {len(eval_rows)}")
#     print(f"Output CSV: {EVAL_OUT_CSV}")
#     print(f"OpenAI embedding model (Chroma): {EMBED_MODEL}")
#     print(f"OpenAI chat model (LLM): {CHAT_MODEL}")
#     print("====================================\n")


# # ------------------------------------------------------------
# # Run eval (uncomment to execute)
# # ------------------------------------------------------------
# run_eval_on_manifest_subset()
#!/usr/bin/env python
"""
retrieve_and_eval_tagged.py

- Retrieval: same as your retrieve.py (manifest -> per-section top-k from Chroma)
- Extraction: NEW tagged JSON extraction: product / precursor / solvent / reagent / other
- GT tagging: build GT tagged items from CSV:
    material_entity -> product
    precursors -> precursor
    reaction_conditions -> LLM tags solvent vs reagent vs other (extract chemicals only)
- Evaluation: precision + recall (LLM match, tag-sensitive)
- Output: eval_results_tagged.csv

Assumes:
- You already indexed papers into persistent Chroma at CHROMA_PERSIST_DIR.
- OPENAI_API_KEY is exported.

Models used:
- Embeddings via Chroma OpenAIEmbeddingFunction: OPENAI_EMBED_MODEL (default text-embedding-3-small)
- Chat for extraction + scoring: OPENAI_CHAT_MODEL (default gpt-4.1-mini)
"""

import os
import csv
import json
import re
from typing import Dict, List, Optional

import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI


# =========================
# EDIT THESE PATHS
# =========================
MANIFEST_CSV = "./papers_manifest.csv"
CHROMA_PERSIST_DIR = "./chroma_papers"
CHROMA_COLLECTION_NAME = "papers_rag"

GT_PATH = "./New Microsoft Excel Worksheet.xlsx - Sheet1.csv"  # your GT CSV
EVAL_OUT_CSV = "./eval_results_tagged.csv"  # output CSV


# =========================
# OpenAI config
# =========================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set. Run: export OPENAI_API_KEY='...'")

EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")

llm_client = OpenAI(api_key=OPENAI_API_KEY)


# =========================
# Chroma helpers
# =========================
def chroma_client() -> chromadb.PersistentClient:
    os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)


def chroma_collection(client: chromadb.PersistentClient):
    ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=OPENAI_API_KEY, model_name=EMBED_MODEL
    )
    return client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )


def build_where(
    paper_id: Optional[str] = None, section: Optional[str] = None
) -> Optional[dict]:
    """
    Your Chroma version expects a single top-level operator in 'where'.
    Use {'$and': [...]} when filtering on more than one field.
    """
    clauses = []
    if paper_id:
        clauses.append({"paper_id": paper_id})
    if section:
        clauses.append({"section": section})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


# =========================
# Manifest helpers
# =========================
def load_manifest_rows() -> List[Dict]:
    if not os.path.exists(MANIFEST_CSV):
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_CSV}")
    with open(MANIFEST_CSV, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_manifest_row(pdf_name: str, rows: List[Dict]) -> Dict:
    pdf_name = pdf_name.strip()
    for r in rows:
        if (r.get("paper_name") or "").strip() == pdf_name:
            return r
    raise ValueError(f"PDF name not found in manifest: {pdf_name}")


def parse_sections(sections_available: str) -> List[str]:
    parts = [p.strip() for p in (sections_available or "").split("|") if p.strip()]
    order = ["abstract", "introduction", "methods", "results", "discussion"]
    ordered = [s for s in order if s in parts]
    extras = [s for s in parts if s not in ordered]
    return ordered + extras


# =========================
# Retrieval core (UNCHANGED)
# =========================
def retrieve_topk_per_section(
    pdf_name: str, question: str, top_k: int = 6
) -> Dict[str, List[Dict]]:
    rows = load_manifest_rows()
    row = find_manifest_row(pdf_name, rows)

    paper_id = (row.get("paper_id") or "").strip()
    if not paper_id:
        raise ValueError(f"paper_id missing in manifest for: {pdf_name}")

    sections = parse_sections(row.get("sections_available", ""))

    client = chroma_client()
    col = chroma_collection(client)

    results: Dict[str, List[Dict]] = {}
    for sec in sections:
        where = build_where(paper_id=paper_id, section=sec)
        res = col.query(query_texts=[question], n_results=top_k, where=where)

        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        ids = res.get("ids", [[]])[0]

        hits = []
        for _id, doc, meta, dist in zip(ids, docs, metas, dists):
            hits.append({"id": _id, "distance": dist, "text": doc, "metadata": meta})

        results[sec] = hits

    return results


# ============================================================
# NEW: Tagged extraction (JSON-only)
# ============================================================
TAGGED_QUERY = (
    "Extract ALL chemicals used or synthesized in this paper and classify each as "
    "product, precursor, solvent, or reagent. If unclear, classify as other."
)


def _evidence_blob(hits: List[Dict], max_chars: int = 12000) -> str:
    parts = []
    used = 0
    for h in hits:
        cid = h["id"]
        txt = (h["text"] or "").strip()
        block = f"\n[CHUNK {cid}]\n{txt}\n"
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n".join(parts).strip()


def _parse_json_strict(raw: str) -> dict:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.replace("json", "", 1).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        return {}


def section_wise_tagged_extract_with_llm(
    results_by_section: Dict[str, List[Dict]],
    per_section_max_chars: int = 12000,
    model: str = CHAT_MODEL,
) -> Dict:
    """
    Returns:
      {
        "per_section": { section: {section, items:[...]} },
        "merged": { items:[...] }   # paper-level merged list
      }
    """
    per_section_json: Dict[str, dict] = {}

    system = (
        "You are a strict information extraction system for chemistry papers.\n"
        "You MUST output valid JSON and NOTHING else.\n"
        "Use ONLY the provided evidence chunks. Do NOT guess.\n"
        "Every extracted item must have:\n"
        "  - name: exact string as written\n"
        '  - tag: one of {"product","precursor","solvent","reagent","other"}\n'
        "  - evidence_chunks: list of chunk ids supporting the item\n"
        'If uncertain about tag, use "other".\n'
        "Deduplicate identical chemicals within the section.\n"
    )

    for section, hits in results_by_section.items():
        if not hits:
            per_section_json[section] = {"section": section, "items": []}
            continue

        evidence = _evidence_blob(hits, max_chars=per_section_max_chars)

        user = (
            f"SECTION: {section}\n"
            "TASK:\n"
            "Extract ALL chemicals mentioned in the evidence and classify each as:\n"
            "- product: final synthesized target material(s)\n"
            "- precursor: starting material that contributes elements to product (metal salts/oxides/carbonates etc.)\n"
            "- solvent: liquids used as solvent (e.g., water, ethanol, DMF, IPA)\n"
            "- reagent: additives, acids/bases, catalysts, ligands, buffers, oxidants/reductants, binders, gases, etc.\n"
            "- other: chemical mentioned but role is unclear\n\n"
            "Return JSON exactly in this schema:\n"
            "{\n"
            f'  "section": "{section}",\n'
            '  "items": [\n'
            '    {"name": "<string>", "tag": "<product|precursor|solvent|reagent|other>", "evidence_chunks": ["<chunk_id>", ...]}\n'
            "  ]\n"
            "}\n\n"
            f"EVIDENCE:\n{evidence}\n"
        )

        resp = llm_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
        )
        raw = resp.choices[0].message.content.strip()
        parsed = _parse_json_strict(raw)
        if not parsed or "items" not in parsed:
            parsed = {"section": section, "items": []}
        per_section_json[section] = parsed

    # ---- Merge across sections (JSON-only) ----
    merge_system = (
        "You consolidate extraction results from multiple paper sections.\n"
        "Output valid JSON only.\n"
        "Rules:\n"
        "- Merge items across sections.\n"
        "- Deduplicate by chemical name (normalize unicode subscripts, whitespace, dot symbols).\n"
        "- If same chemical appears with different tags, choose the best-supported tag.\n"
        '  If ambiguous, tag="other" and keep all evidence_chunks.\n'
        "- Do NOT invent items.\n"
        "Schema:\n"
        '{ "items": [ {"name":"...","tag":"...","evidence_chunks":["..."]} ] }\n'
    )

    merge_user = (
        "SECTION JSON OUTPUTS:\n"
        + "\n\n".join(
            [
                f"[{sec}]\n{json.dumps(obj, ensure_ascii=False)}"
                for sec, obj in per_section_json.items()
            ]
        )
        + "\n\nReturn merged JSON now."
    )

    merge_resp = llm_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": merge_system},
            {"role": "user", "content": merge_user},
        ],
        temperature=0.0,
    )
    merged_raw = merge_resp.choices[0].message.content.strip()
    merged = _parse_json_strict(merged_raw)
    if not merged or "items" not in merged:
        merged = {"items": []}

    return {"per_section": per_section_json, "merged": merged}


# ============================================================
# GT loading + GT tagging into product/precursor/solvent/reagent
# ============================================================
def _sniff_delimiter(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        sample = f.read(4096)
    if "\t" in sample and sample.count("\t") > sample.count(","):
        return "\t"
    return ","


def load_gt_rows(gt_path: str) -> List[Dict]:
    delim = _sniff_delimiter(gt_path)
    with open(gt_path, "r", encoding="utf-8", errors="ignore") as f:
        return list(csv.DictReader(f, delimiter=delim))


def _loose_match(gt_filename: str, pdf_name: str) -> bool:
    a = (gt_filename or "").strip()
    b = (pdf_name or "").strip()
    if not a or not b:
        return False
    a2 = a.replace(".pdf", "")
    b2 = b.replace(".pdf", "")
    return a == b or a2 == b2 or a2 in b2 or b2 in a2


def _split_tokens_basic(s: str) -> List[str]:
    """
    Lightweight splitting for GT columns that are supposed to be just chemical strings.
    """
    if not s:
        return []
    s = s.strip().strip('"')
    s = re.sub(r"^\((.*)\)$", r"\1", s)
    parts = re.split(r"\s*[,;]\s*", s)
    parts = [p.strip().strip('"') for p in parts if p.strip()]
    return parts


def llm_tag_chemicals_from_text(text: str, model: str = CHAT_MODEL) -> List[dict]:
    """
    Turns reaction_conditions procedural text into labeled chemical items.
    Returns list of dicts: {name, tag, evidence:"GT_text"}
    """
    if not text or not text.strip():
        return []

    system = (
        "You are extracting chemicals from a chemistry methods/procedure text.\n"
        "Output JSON only.\n"
        "Extract ONLY chemical substances/materials (not temperatures, times, instruments).\n"
        "Classify each as one of: solvent, reagent, other.\n"
        "Rules:\n"
        "- solvent: liquids used as solvent (water, ethanol, IPA, DMF, DMSO, etc.)\n"
        "- reagent: acids/bases, catalysts, ligands, buffers, gases, additives, oxidants/reductants, binders, salts used in procedure\n"
        "- other: chemical mentioned but unclear role\n"
        "Deduplicate.\n"
        "Schema:\n"
        '{ "items": [ {"name":"...","tag":"solvent|reagent|other"} ] }\n'
    )

    user = f"TEXT:\n{text}\n\nReturn JSON now."

    resp = llm_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.0,
    )
    parsed = _parse_json_strict(resp.choices[0].message.content.strip())
    items = parsed.get("items", []) if isinstance(parsed, dict) else []
    out = []
    for it in items:
        if isinstance(it, dict) and it.get("name") and it.get("tag"):
            out.append(
                {
                    "name": str(it["name"]),
                    "tag": str(it["tag"]),
                    "source": "gt_reaction_conditions",
                }
            )
    return out


def build_gt_tagged_for_pdf(gt_rows: List[Dict], pdf_name: str) -> Dict:
    """
    GT mapping:
      material_entity -> product
      precursors -> precursor
      reaction_conditions -> LLM extracts solvents/reagents/other (chemicals only)
    """
    matched = [r for r in gt_rows if _loose_match(r.get("filename", ""), pdf_name)]
    if not matched:
        return {"items": []}

    items: List[dict] = []

    for r in matched:
        # products
        for x in _split_tokens_basic(r.get("material_entity", "")):
            items.append({"name": x, "tag": "product", "source": "gt_material_entity"})

        # precursors
        for x in _split_tokens_basic(r.get("precursors", "")):
            items.append({"name": x, "tag": "precursor", "source": "gt_precursors"})

        # reaction_conditions -> LLM
        rc = r.get("reaction_conditions", "") or ""
        items.extend(llm_tag_chemicals_from_text(rc, model=CHAT_MODEL))

    # de-dup by (normalized name, tag)
    def norm(s: str) -> str:
        s = s.lower().strip()
        s = s.replace("·", ".")
        s = re.sub(r"\s+", " ", s)
        return s

    seen = set()
    uniq = []
    for it in items:
        key = (norm(it["name"]), it["tag"])
        if key not in seen:
            seen.add(key)
            uniq.append(it)

    return {"items": uniq}


# ============================================================
# LLM Scoring: precision + recall, tag-sensitive
# ============================================================
def llm_score_precision_recall(
    pdf_name: str, gt_items: Dict, pred_items: Dict, model: str = CHAT_MODEL
) -> Dict:
    """
    Returns:
      {
        per_tag: { product: {...}, precursor: {...}, solvent: {...}, reagent: {...} },
        overall_micro: {precision, recall, tp, fp, fn},
        comments: str
      }
    Matching is name+tag. Name equivalence allows formatting variants.
    """
    system = (
        "You are evaluating a chemistry extraction system.\n"
        "Output valid JSON only.\n\n"
        "We have ground truth labeled items and predicted labeled items.\n"
        "Compute precision and recall for each tag:\n"
        "- product\n- precursor\n- solvent\n- reagent\n\n"
        "Matching rules:\n"
        "- Consider formatting variants equivalent: Li₂CO₃ == Li2CO3, hydrate dot variants (· vs .), whitespace.\n"
        "- Treat obvious abbreviations as equivalent when clear (IPA == isopropyl alcohol).\n"
        "- A prediction counts as correct only if BOTH chemical matches AND tag matches.\n\n"
        "Output schema:\n"
        "{\n"
        '  "per_tag": {\n'
        '    "product":  {"precision":0.xx,"recall":0.xx,"tp":n,"fp":n,"fn":n,"missing":[...],"extras":[...]},\n'
        '    "precursor":{...},\n'
        '    "solvent":  {...},\n'
        '    "reagent":  {...}\n'
        "  },\n"
        '  "overall_micro": {"precision":0.xx,"recall":0.xx,"tp":n,"fp":n,"fn":n},\n'
        '  "comments": "short diagnostic"\n'
        "}\n"
    )

    user = (
        f"PDF: {pdf_name}\n\n"
        f"GROUND TRUTH (labeled JSON):\n{json.dumps(gt_items, ensure_ascii=False)}\n\n"
        f"PREDICTED (labeled JSON):\n{json.dumps(pred_items, ensure_ascii=False)}\n\n"
        "Compute metrics and return JSON only."
    )

    resp = llm_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.0,
    )
    parsed = _parse_json_strict(resp.choices[0].message.content.strip())
    if not parsed:
        parsed = {
            "per_tag": {},
            "overall_micro": {
                "precision": None,
                "recall": None,
                "tp": None,
                "fp": None,
                "fn": None,
            },
            "comments": "Invalid JSON from scorer.",
        }
    return parsed


# ============================================================
# MAIN EVAL RUNNER (hard-coded)
# ============================================================
def run_eval_precision_recall(top_k: int = 6):
    gt_rows = load_gt_rows(GT_PATH)
    manifest_rows = load_manifest_rows()

    out_rows = []

    for m in manifest_rows:
        pdf_name = (m.get("paper_name") or "").strip()
        if not pdf_name:
            continue

        # Build GT tagged
        gt_tagged = build_gt_tagged_for_pdf(gt_rows, pdf_name)
        if not gt_tagged.get("items"):
            # skip papers not in GT subset
            continue

        print(
            f"\n=== EVAL (tagged): {pdf_name} | GT items={len(gt_tagged['items'])} ==="
        )

        # Retrieve once with the unified tagged query
        retrieved = retrieve_topk_per_section(pdf_name, TAGGED_QUERY, top_k=top_k)

        # Tagged extraction (per section + merged)
        extracted = section_wise_tagged_extract_with_llm(retrieved, model=CHAT_MODEL)
        pred_tagged = extracted["merged"]  # {"items":[...]}

        # Score precision + recall
        score = llm_score_precision_recall(
            pdf_name, gt_tagged, pred_tagged, model=CHAT_MODEL
        )

        overall = score.get("overall_micro", {})
        precision = overall.get("precision", "")
        recall = overall.get("recall", "")
        comments = score.get("comments", "")
        per_tag = score.get("per_tag", {})

        out_rows.append(
            {
                "pdf_name": pdf_name,
                "pred_items_json": json.dumps(pred_tagged, ensure_ascii=False),
                "gt_items_json": json.dumps(gt_tagged, ensure_ascii=False),
                "precision_micro": precision,
                "recall_micro": recall,
                "per_tag_metrics_json": json.dumps(per_tag, ensure_ascii=False),
                "llm_comments": comments,
            }
        )

    # Write CSV
    fieldnames = [
        "pdf_name",
        "pred_items_json",
        "gt_items_json",
        "precision_micro",
        "recall_micro",
        "per_tag_metrics_json",
        "llm_comments",
    ]

    with open(EVAL_OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)

    print("\n====================================")
    print(f"Wrote: {EVAL_OUT_CSV} | rows={len(out_rows)}")
    print(f"OpenAI embedding model (Chroma): {EMBED_MODEL}")
    print(f"OpenAI chat model (LLM): {CHAT_MODEL}")
    print("====================================\n")


# ------------------------------------------------------------
# RUN
# ------------------------------------------------------------
if __name__ == "__main__":
    run_eval_precision_recall(top_k=6)
