#!/usr/bin/env python3
"""
Generate refusal questions:
- Pick from small templates with {drug}, {biomarker}, {population}, {endpoint}
- Keep only if ALL chosen terms are ABSENT from the entire SPL (full.jsonl)
- Optionally paraphrase each kept question with the LLM for surface diversity
- Output: answer="", citations=[], question_type="refusal"
- Optional: attach a random real chunk as context (off by default)

Usage:
  export OPENAI_API_KEY=sk-...              # or Azure envs; llm_client auto-detects
  export OPENAI_MODEL=gpt-4o-mini           # optional

  python src/generate_triplets_refusal.py \
    --full data/dff10e66/full.jsonl \
    --out  data/dff10e66/refusal_selfinst.qca.jsonl \
    --n 30 --paraphrase 1
"""

from __future__ import annotations
import argparse, json, re, random
from pathlib import Path
from typing import List, Dict, Optional

from llm_client import call_llm, extract_json_block  # universal client

# Small templates & pools
TEMPLATES = [
  "How should {biomarker} be monitored in {population} taking {drug}?",
  "What is the indication of {drug} for treating {endpoint} in {population}?",
  "Does the label recommend dose adjustments of {drug} when {endpoint} is abnormal in {population}?",
  "How should {biomarker} be managed in {population} receiving {drug}?",
  "What is the threshold value of {biomarker} for initiating {drug} therapy in {population}?",
  "How should {drug} dosing be adjusted when {endpoint} exceeds normal limits?",
  "What monitoring frequency is recommended for {biomarker} in {population} treated with {drug}?"
]

BIOMARKERS = [
  "troponin", "c-reactive protein", "HbA1c", "BNP", "QTc interval",
  "procalcitonin", "INR", "PaO2/FiO2 ratio", "D-dimer"
]

POPULATIONS = [
  "pregnant women", "patients on hemodialysis",
  "patients with severe hepatic impairment", "geriatric patients", "pediatric patients",
  "patients with G6PD deficiency"
]

ENDPOINTS = [
  "liver function tests", "renal function", "ECG QTc prolongation",
  "inflammatory markers", "platelet count", "thyroid function"
]

# Paraphrase prompt (simple)
PARA_SYSTEM = "You paraphrase biomedical questions while preserving meaning and domain specificity."
PARA_USER_TMPL = """Paraphrase the question below into {k} distinct variants (concise, fluent, biomedical).
Return ONLY a JSON array like: [{{"q":"..."}},{{"q":"..."}}]

Question:
{q}"""

# Helpers
def load_jsonl(p: Path) -> List[Dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

def build_doc_text_cf(rows: List[Dict]) -> str:
    parts = [(r.get("text") or "") for r in rows]
    return "\n".join(parts).casefold()

def present(all_text_cf: str, term: str) -> bool:
    t = (term or "").casefold().strip()
    if not t:
        return False
    if " " in t:
        t2 = re.sub(r"\s+", " ", t)
        return t in all_text_cf or t2 in all_text_cf
    return re.search(rf"\b{re.escape(t)}\b", all_text_cf) is not None

def all_absent(all_text_cf: str, *terms: str) -> bool:
    return all(not present(all_text_cf, t) for t in terms if t)

def paraphrase(q: str, k: int) -> List[str]:
    if k <= 0:
        return []
    raw = call_llm(PARA_SYSTEM, PARA_USER_TMPL.format(q=q, k=k), max_tokens=200)
    arr = extract_json_block(raw, expect_array=True) or []
    outs = []
    for item in arr:
        cand = (item.get("q") or "").strip()
        if cand and cand.lower() != q.lower():
            outs.append(cand)
        if len(outs) >= k: break
    return outs

def main():
    ap = argparse.ArgumentParser(description="Generate refusal (unanswerable) questions with doc-wide absence check.")
    ap.add_argument("--full", required=True, help="Path to data/<drug_id>/full.jsonl")
    ap.add_argument("--out", required=True, help="Output JSONL path")
    ap.add_argument("--n", type=int, default=30, help="Number of questions to produce")
    ap.add_argument("--paraphrase", type=int, default=1, help="# paraphrases per kept question (0 to disable)")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--attach_context", action="store_true",
                    help="If set, attach a random chunk as context (default: no context).")
    args = ap.parse_args()
    random.seed(args.seed)

    rows = load_jsonl(Path(args.full))
    if not rows:
        raise SystemExit("empty full.jsonl")

    drug_name = rows[0].get("drug_name", "the drug")
    set_id = rows[0].get("set_id", "")
    drug_id = drug_name.lower().replace(" ", "_")

    all_text_cf = build_doc_text_cf(rows)

    out = []
    seen = set()
    tries = 0
    max_tries = args.n * 20

    while len(out) < args.n and tries < max_tries:
        tries += 1
        tpl = random.choice(TEMPLATES)
        bio = random.choice(BIOMARKERS)
        pop = random.choice(POPULATIONS)
        endp = random.choice(ENDPOINTS)

        if not all_absent(all_text_cf, bio, pop, endp):
            continue

        base_q = tpl.format(biomarker=bio, population=pop, endpoint=endp, drug=drug_name).strip()

        # Generate paraphrases but keep only the last one (if any)
        paras = paraphrase(base_q, args.paraphrase)
        q = paras[-1].strip() if paras else base_q  # fallback to base_q if no paraphrases
        if not q or q.lower() in seen:
            continue
        seen.add(q.lower())

        context_block = []
        if args.attach_context:
            r = random.choice(rows)
            context_block = [{
                "doc_id": f"{drug_id}:{r.get('section_label','')}:{r.get('chunk_index',0)}",
                "section_label": r.get("section_label",""),
                "section_title": r.get("section_title",""),
                "text": (r.get("text") or "").strip()
            }]

        out.append({
            "task": "refusal",
            "source": "section_selfinst",
            "set_id": set_id,
            "question": q,
            "answer": "Information not found!",             # keep empty for refusal targets
            "references": [context_block[0]["section_title"]] if context_block else [],
            "citations": [],
            "drug_name": drug_name,
            "question_type": "refusal",
            "context": context_block  # [] unless --attach_context
        })
        if len(out) >= args.n:
            break

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out).open("w", encoding="utf-8") as w:
        for r in out:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[refusal] wrote {len(out)} items (tries={tries}) -> {args.out}")

if __name__ == "__main__":
    main()
