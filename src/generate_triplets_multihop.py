#!/usr/bin/env python3
"""
Generate self-instruct multi-hop Q/A from TWO sections (full.jsonl).

Features
- Provide explicit pairs via --pairs "TITLE A||TITLE B"
- Or use --auto_pairs to build pairs from a targeted seed + random pairs
- LLM returns only question/answer/type; we set citations to [label_a, label_b]
- Validates answer overlap with BOTH contexts

Examples
  export OPENAI_API_KEY=sk-...
  export OPENAI_MODEL=gpt-4o-mini  # or gpt-4o

  # explicit pairs
  python src/generate_triplets_multihop.py \
    --full data/dff10e66/full.jsonl \
    --out  data/dff10e66/multihop_selfinst.qca.jsonl \
    --pairs "2 DOSAGE AND ADMINISTRATION||12 CLINICAL PHARMACOLOGY" \
            "5 WARNINGS AND PRECAUTIONS||7 DRUG INTERACTIONS" \
    --per_pair 2

  # auto pairs (mix targeted + random)
  python src/generate_triplets_multihop.py \
    --full data/dff10e66/full.jsonl \
    --out  data/dff10e66/multihop_selfinst.qca.jsonl \
    --auto_pairs --num_random_pairs 4 --per_pair 2
"""

from __future__ import annotations
import argparse, json, re, random
from pathlib import Path
from typing import List, Dict, Any, Tuple
from collections import Counter

from llm_client import call_llm, extract_json_block

SYSTEM = """
You are a biomedical expert. Use ONLY the two provided CONTEXTS (A and B) to generate ONE Q/A that truly REQUIRES BOTH sections.
Neither A nor B alone should be sufficient. Focus on dosing vs. populations, interactions vs. PK, indications vs. contraindications, etc.
The question must be natural, single-clause (no " and "), product-specific when reasonable, and express ONE clinical/label decision.
Answer concisely (≤2 sentences), grounded in A and B.
Always include the drug name in the question.
Return EXACTLY one JSON object: {"question", "answer", "type": "multihop"}.
"""

FEWSHOT = """
EXAMPLES (format and question-style to imitate):
[
  {"question":"What are the available strengths and forms of ZORVOLEX capsules?","answer":"Hard gelatin capsules in 18 mg and 35 mg strengths.","type":"numeric"},
  {"question":"What effect does taking ZORVOLEX with food have on systemic absorption?","answer":Taking ZORVOLEX with food decreases the rate of absorption, resulting in about 60% lower peak concentration (Cmax), 11% lower overall exposure (AUC), and a delay in time to peak concentration by ~2.3 hours compared to fasting.","type":"factual"},
  {"question":"What dose-dependent adverse reactions were observed in patients treated with XELJANZ 10 mg vs 5 mg?","answer":"Compared with 5 mg twice daily, patients receiving XELJANZ 10 mg twice daily had higher risks of serious infections (including opportunistic herpes zoster), increased mortality, higher rates of malignancies (including lymphomas and lung cancers), increased major adverse cardiovascular events, and higher incidence of thrombosis (pulmonary embolism and deep vein thrombosis).","type":"factual"}
  {"question":"What are the potential serious gastrointestinal adverse events associated with NSAID therapy, particularly ZORVOLEX?","answer":"Inflammation, bleeding, ulceration, and perforation of the esophagus, stomach, small intestine, or large intestine.","type":"list"}
]
"""

USER_TMPL = """
Create ONE multi-hop item that needs BOTH contexts.

Rules:
- Single-clause; avoid " and ".
- One decision, not two unrelated facts.
- Each section must contribute a distinct needed fact.

Positive examples (style):
- (Dosage + Hepatic impairment) → “What starting dose is recommended for patients with mild hepatic impairment treated for angina?”
- (Indication + Contraindication) → “Although indicated for postmenopausal osteoporosis, why must the drug not be used during pregnancy?”

Anti-examples (reject internally):
- Storage temperature + adult max dose (two independent instructions).
- “Why is it important to use this drug for bacterial infections, and what is the active ingredient?” (double ask).
- Items answerable from only one section.

{fewshot}

CONTEXT A (section: "{title_a}" / label: {label_a}):
{ctx_a}

CONTEXT B (section: "{title_b}" / label: {label_b}):
{ctx_b}
"""

def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

def save_jsonl(rows: List[Dict[str, Any]], p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as w:
        for r in rows: w.write(json.dumps(r, ensure_ascii=False) + "\n")

def tok(s: str): return re.findall(r"[a-z0-9]+", (s or "").lower())
def overlap(a: str, b: str) -> float:
    A, B = Counter(tok(a)), Counter(tok(b))
    if not A or not B: return 0.0
    common = sum((A & B).values())
    denom = (sum(A.values())**0.5) * (sum(B.values())**0.5)
    return common/denom if denom else 0.0

def get_section_text(rows: List[Dict[str,Any]], title_exact: str, max_chars=1200, max_chunks=2) -> Tuple[str,str,str,List[Dict[str,Any]]]:
    """Return (context_text, title, label, chosen_rows) for exact title."""
    cand = [r for r in rows if (r.get("section_title","") or "").strip() == title_exact]
    if not cand: return "", "", "", []
    cand = sorted(cand, key=lambda r:(str(r.get("section_label","")), int(r.get("chunk_index",0))))
    title = cand[0].get("section_title",""); label = cand[0].get("section_label","")
    parts, chosen, total = [], [], 0
    for r in cand[:max_chunks]:
        t=(r.get("text") or "").strip()
        if not t: continue
        chosen.append(r); parts.append(t); total += len(t)
        if total >= max_chars: break
    return ("\n\n".join(parts)[:max_chars]).strip(), title, label, chosen

def auto_pairs_from_titles(rows: List[Dict[str,Any]], targeted: List[Tuple[str,str]], num_random: int, seed: int):
    random.seed(seed)
    titles = sorted(list({(r.get("section_title","") or "").strip() for r in rows if r.get("section_title")}))
    have = set()
    out = []
    # targeted first if titles exist
    for a,b in targeted:
        if a in titles and b in titles:
            out.append((a,b)); have.add(tuple(sorted((a,b))))
    # random non-duplicate pairs
    tries = 0
    while len(out) < len(out)+num_random and tries < 200:
        a,b = random.sample(titles, 2)
        key = tuple(sorted((a,b)))
        if key not in have:
            out.append((a,b)); have.add(key)
        tries += 1
    return out

def main():
    ap = argparse.ArgumentParser(description="Self-instruct multi-hop generation from two sections.")
    ap.add_argument("--full", required=True, help="Path to data/<drug_id>/full.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", nargs="*", default=None,
                    help='Explicit pairs as exact titles: "TITLE A||TITLE B"')
    ap.add_argument("--auto_pairs", action="store_true", help="Derive pairs from titles (targeted + random)")
    ap.add_argument("--num_random_pairs", type=int, default=4)
    ap.add_argument("--per_pair", type=int, default=2)
    ap.add_argument("--max_tokens", type=int, default=700)
    ap.add_argument("--min_overlap", type=float, default=0.12, help="Answer must overlap BOTH contexts by at least this")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args(); random.seed(args.seed)

    rows = load_jsonl(Path(args.full))
    if not rows: raise SystemExit("empty full.jsonl")
    drug_name = rows[0].get("drug_name","the drug"); set_id = rows[0].get("set_id","")
    drug_id = drug_name.lower().replace(" ","_")

    # Build pairs
    pairs: List[Tuple[str,str]] = []
    if args.pairs:
        for p in args.pairs:
            if "||" not in p: continue
            a,b = [x.strip() for x in p.split("||",1)]
            pairs.append((a,b))
    if args.auto_pairs:
        targeted = [
            ("1 INDICATIONS AND USAGE", "3 DOSAGE FORMS AND STRENGTHS"),
            ("1 INDICATIONS AND USAGE", "7 DRUG INTERACTIONS"),
            ("1 INDICATIONS AND USAGE", "12.3 Pharmacokinetics"),
            ("3 DOSAGE FORMS AND STRENGTHS", "6 ADVERSE REACTIONS"),
            ("3 DOSAGE FORMS AND STRENGTHS", "7 DRUG INTERACTIONS"),
            ("4 CONTRAINDICATIONS", "7 DRUG INTERACTIONS"),
            ("6 ADVERSE REACTIONS", "7 DRUG INTERACTIONS"),
            ("6 ADVERSE REACTIONS", "12.3 Pharmacokinetics"),
            ("7 DRUG INTERACTIONS", "12.3 Pharmacokinetics"),
        ]

        pairs.extend(auto_pairs_from_titles(rows, targeted, args.num_random_pairs, args.seed))

    if not pairs:
        raise SystemExit("No pairs provided and --auto_pairs not set, or no valid titles found.")

    out=[]
    for title_a, title_b in pairs:
        ctx_a, ta, la, ra = get_section_text(rows, title_a)
        ctx_b, tb, lb, rb = get_section_text(rows, title_b)
        if not (ctx_a and ctx_b): continue

        user = USER_TMPL.format(title_a=ta, label_a=la, ctx_a=ctx_a,
                                title_b=tb, label_b=lb, ctx_b=ctx_b,
                                fewshot=FEWSHOT)
        for _ in range(args.per_pair):
            raw = call_llm(SYSTEM, user, max_tokens=args.max_tokens)
            obj = extract_json_block(raw, expect_array=False) or {}
            q = (obj.get("question") or "").strip()
            a = (obj.get("answer") or "").strip()
            # validate
            if not q or not a: continue
            if overlap(a, ctx_a) < args.min_overlap or overlap(a, ctx_b) < args.min_overlap:
                continue

            out.append({
                "task": "multihop",
                "source": "section_selfinst",
                "set_id": set_id,
                "question": q,
                "answer": a,
                "references": [ta, tb],
                "citations": [la, lb],  # we set these
                "drug_name": drug_name, 
                "question_type": "multihop",
                "context": [
                    {"doc_id": f"{drug_id}:{la}:{ra[0].get('chunk_index',0)}",
                     "section_label": la, "section_title": ta, "text": ctx_a},
                    {"doc_id": f"{drug_id}:{lb}:{rb[0].get('chunk_index',0)}",
                     "section_label": lb, "section_title": tb, "text": ctx_b},
                ]
            })

    save_jsonl(out, Path(args.out))
    print(f"[selfinst-multihop] wrote {len(out)} items -> {args.out}")

if __name__ == "__main__":
    main()
