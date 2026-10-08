#!/usr/bin/env python3
"""
Generate self-instruct factual Q/A from full.jsonl, chunk-by-chunk.

Default behavior (recommended):
- Iterate every row (chunk) in full.jsonl (optionally filtered by --sections)
- For each chunk, call LLM and produce --per_chunk Q/A items (default: 1)
- We set citations = [section_label] from that chunk
- Each output keeps provenance (doc_id, section_label, chunk_index)

Examples:
  export AZURE_OPENAI_API_KEY=...
  export AZURE_OPENAI_API_VERSION=2024-02-01
  export AZURE_OPENAI_ENDPOINT=https://<your-endpoint>.openai.azure.com/
  export AZURE_OPENAI_DEPLOYMENT=gpt-4o

  # All chunks, 1 item per chunk
  python src/generate_triplets_self_instruct.py \
    --full data/dff10e66/full.jsonl \
    --out  data/dff10e66/sections_selfinst.qca.jsonl

  # Filter to certain sections, 2 items per chunk
  python src/generate_triplets_self_instruct.py \
    --full data/dff10e66/full.jsonl \
    --out  data/dff10e66/sections_selfinst.qca.jsonl \
    --sections "indications and usage" "dosage and administration" \
    --per_chunk 2
"""

from __future__ import annotations
import argparse, json, re, random
from pathlib import Path
from collections import Counter
from typing import List, Dict, Any

from llm_client import call_llm, extract_json_block

# Few-shot examples
# FEWSHOT = """
# EXAMPLES (format to imitate):
# [
#   {"question":"What is the recommended dosing frequency for the drug?","answer":"Twice daily.","type":"factual"},
#   {"question":"List common adverse reactions mentioned in this section.","answer":"Nausea; headache; dizziness.","type":"list"},
#   {"question":"What tablet strength is specified?","answer":"25 mg film-coated tablets.","type":"numeric"}
# ]
# """

FEWSHOT = """
EXAMPLES (format and question-style to imitate):
[
  {"question":"What are the available strengths and forms of ZORVOLEX capsules?","answer":"Hard gelatin capsules in 18 mg and 35 mg strengths.","type":"numeric"},
  {"question":"What effect does taking ZORVOLEX with food have on systemic absorption?","answer":Taking ZORVOLEX with food decreases the rate of absorption, resulting in about 60% lower peak concentration (Cmax), 11% lower overall exposure (AUC), and a delay in time to peak concentration by ~2.3 hours compared to fasting.","type":"factual"},
  {"question":"What dose-dependent adverse reactions were observed in patients treated with XELJANZ 10 mg vs 5 mg?","answer":"Compared with 5 mg twice daily, patients receiving XELJANZ 10 mg twice daily had higher risks of serious infections (including opportunistic herpes zoster), increased mortality, higher rates of malignancies (including lymphomas and lung cancers), increased major adverse cardiovascular events, and higher incidence of thrombosis (pulmonary embolism and deep vein thrombosis).","type":"factual"}
  {"question":"What are the potential serious gastrointestinal adverse events associated with NSAID therapy, particularly ZORVOLEX?","answer":"Inflammation, bleeding, ulceration, and perforation of the esophagus, stomach, small intestine, or large intestine.","type":"list"}
]
"""

# Prompts
SYSTEM = (
    "You are a biomedical expert. Use ONLY the provided CONTEXT (a single chunk from an FDA drug label section). "
    "Should be directly relevant to regulatory review of generic drug submissions. Core to bioequivalence (BE), labeling, dosage, safety, and formulation."
    "Return a JSON array of objects with keys: question, answer, type. "
    "Do not include citations or any other fields. Be concise and specific."
    "Always include the drug name in the question."
)

USER_TMPL = """{fewshot}

Generate {k} grounded Q/A items from the CONTEXT below. Requirements:
- Use ONLY facts in CONTEXT.
- Keep answers concise (≤ 2 sentences or a compact list).
- Questions and answers should be concrete and clearly useful for bioequivalence or product-specific guidances development.
- Output a JSON array ONLY with objects: {{"question":"...","answer":"...","type":"factual|list|numeric"}}
- Do NOT include citations or any extra fields.

CONTEXT (section: "{title}" / label: {label} / chunk_index: {chunk_index}):
{context}
"""

# Utils
def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

def save_jsonl(rows: List[Dict[str, Any]], p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as w:
        for r in rows:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")

def simp(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower().strip())

def tok(s: str):
    return re.findall(r"[a-z0-9]+", (s or "").lower())

def overlap(a: str, b: str) -> float:
    from math import sqrt
    A = Counter(tok(a)); B = Counter(tok(b))
    if not A or not B: return 0.0
    common = sum((A & B).values())
    return common / (sqrt(sum(A.values())) * sqrt(sum(B.values())))

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())

def should_skip_title(title: str, skip_list: List[str]) -> bool:
    t = _norm(title)
    return any(_norm(pat) in t for pat in skip_list if pat.strip())

def main():
    ap = argparse.ArgumentParser(description="Self-instruct factual Q/A from full.jsonl (chunk-wise).")
    ap.add_argument("--full", required=True, help="Path to data/<drug_id>/full.jsonl")
    ap.add_argument("--out", required=True, help="Output path for JSONL (sections_selfinst.qca.jsonl)")
    ap.add_argument("--sections", nargs="*", default=None,
                    help="Optional lowercase substrings of section titles to include (else all chunks).")
    ap.add_argument("--per_chunk", type=int, default=1, help="Q/A items to request per chunk")
    ap.add_argument("--max_tokens", type=int, default=600)
    ap.add_argument("--min_overlap", type=float, default=0.18, help="Answer-context cosine threshold")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--skip_titles", nargs="*", default=["supply", "storage", "handling", "package", "labeling", "counseling", "manufacture", "distribute"],
                    help="Case-insensitive substrings; if any appear in section_title, skip calling the LLM.")
    args = ap.parse_args()
    random.seed(args.seed)
    
    skip_list = list(args.skip_titles or [])
    seen = set(); skip_list = [x for x in skip_list if not (x.lower() in seen or seen.add(x.lower()))]

    rows = load_jsonl(Path(args.full))
    if not rows:
        raise SystemExit("empty full.jsonl")

    drug_name = rows[0].get("drug_name", "the drug")
    set_id = rows[0].get("set_id", "")
    drug_id = drug_name.lower().replace(" ", "_")

    # Filter rows by section substring if provided
    if args.sections:
        wanted = [simp(s) for s in args.sections]
        def keep(r):
            title = simp(r.get("section_title",""))
            return any(w in title for w in wanted)
        rows = [r for r in rows if keep(r)]

    out_rows: List[Dict[str, Any]] = []
    for r in rows:
        title = r.get("section_title","") or ""
        if should_skip_title(title, skip_list):
            continue
        label = r.get("section_label","") or ""
        chunk_index = int(r.get("chunk_index", 0))
        context = (r.get("text") or "").strip()
        if not (context):
            continue

        user = USER_TMPL.format(
            fewshot=FEWSHOT.strip(),
            title=title,
            label=label,
            chunk_index=chunk_index,
            context=context,
            k=args.per_chunk
        )
        raw = call_llm(SYSTEM, user, max_tokens=args.max_tokens)
        items = extract_json_block(raw, expect_array=True)
        if not isinstance(items, list):
            continue

        base_context = [{
            "doc_id": f"{drug_id}:{label}:{chunk_index}",
            "section_label": label,
            "section_title": title,
            "text": context
        }]

        for it in items:
            q = (it.get("question") or "").strip()
            a = (it.get("answer") or "").strip()
            qtype = (it.get("type") or "factual").lower()

            # Basic validation
            if not q or not a:
                continue
            if len(q) < 8 or len(q) > 180 or len(a) < 5 or len(a) > 600:
                continue
            if overlap(a, context) < args.min_overlap:
                continue

            out_rows.append({
                "task": "factual",
                "source": "section_selfinst",
                "set_id": set_id,
                "question": q,
                "answer": a,
                "references": [title],
                "citations": [label],  # set from this chunk's section_label
                "drug_name": drug_name,
                "question_type": "list" if qtype.startswith("list") else ("numeric" if "num" in qtype else "factual"),
                "context": base_context
            })

    save_jsonl(out_rows, Path(args.out))
    print(f"[selfinst-factual:chunk] wrote {len(out_rows)} items from {len(rows)} chunks -> {args.out}")

if __name__ == "__main__":
    main()
