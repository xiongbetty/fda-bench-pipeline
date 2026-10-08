#!/usr/bin/env python3
"""
Align QCA context passages to full_idx.jsonl passages using set_id, so each
context entry gets real doc_chunk_index / section_chunk_index / section metadata.

Assumes:
- QCA JSONL has a top-level "set_id" field.
- Each per-drug folder under --root_full contains a full_idx.jsonl with records
  that share the same "set_id".

Input QCA example:
{
  "set_id": "ea5d0e55-2191-4094-b082-24b317f95752",
  "drug_name": "12HR Allergy Relief",
  "context": [
    {
      "doc_id": "12hr_allergy_relief:None:0",
      "section_title": "Uses",
      "text": "temporarily relieves these symptoms..."
    },
    {
      "doc_id": "12hr_allergy_relief:None:3",
      "section_title": "When using this product",
      "text": "- do not take more than directed..."
    }
  ],
  ...
}

Output:
Same schema, but each context entry has extra keys:
  - doc_chunk_index
  - section_label
  - section_code
  - section_chunk_index

Usage:
  python align_qca_to_full_idx.py \
    --qca data/qca_train.jsonl \
    --root_full fda-data/test \
    --out data/qca_aligned.jsonl
"""

from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Dict, Any, List, Tuple
from tqdm import tqdm


def load_jsonl(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                yield json.loads(s)
            except Exception:
                # skip malformed lines quietly
                continue


def load_full_idx_by_set_id(root_full: Path) -> Dict[str, List[Dict[str, Any]]]:
    """
    Scan root_full for full_idx.jsonl files.
    For each file:
      - read all records
      - grab set_id from the first record
      - store the list of records keyed by that set_id
    """
    by_set_id: Dict[str, List[Dict[str, Any]]] = {}

    for drug_dir in root_full.iterdir():
        if not drug_dir.is_dir():
            continue

        full_idx_path = drug_dir / "full_idx.jsonl"
        if not full_idx_path.exists():
            continue

        recs: List[Dict[str, Any]] = []
        for rec in load_jsonl(full_idx_path):
            recs.append(rec)

        if not recs:
            continue

        set_id = (recs[0].get("set_id") or "").strip()
        if not set_id:
            continue

        by_set_id[set_id] = recs

    return by_set_id


def tokenize(s: str) -> List[str]:
    return s.lower().split()


def passage_score(q_text: str, passage_text: str) -> float:
    """
    Simple fallback scoring: Jaccard over token sets.
    """
    q_tokens = set(tokenize(q_text))
    p_tokens = set(tokenize(passage_text))
    if not q_tokens or not p_tokens:
        return 0.0
    inter = len(q_tokens & p_tokens)
    union = len(q_tokens | p_tokens)
    return inter / union


def find_best_passage(
    ctx_text: str,
    passages: List[Dict[str, Any]],
    section_title: str | None = None,
) -> Tuple[int | None, Dict[str, Any] | None]:
    """
    Find the best matching passage in 'passages' for the given context text.

    Strategy:
      1) If any passage.text *contains* ctx_text as a substring, prefer those.
      2) Otherwise, use token-overlap Jaccard score.
    Optionally restrict to passages with matching section_title if provided.

    Returns (index_in_passages, passage_rec).
    """
    ctx_text_norm = (ctx_text or "").strip()
    if not ctx_text_norm:
        return None, None

    candidates = list(enumerate(passages))

    # If section_title is given, try to restrict to matching section titles
    if section_title:
        st = section_title.strip().lower()
        filtered = [
            (i, p)
            for (i, p) in candidates
            if (p.get("section_title") or "").strip().lower() == st
        ]
        if filtered:
            candidates = filtered

    # 1) substring containment
    substring_hits: List[Tuple[int, Dict[str, Any]]] = []
    for i, p in candidates:
        p_text = (p.get("text") or "")
        if ctx_text_norm in p_text:
            substring_hits.append((i, p))
    if substring_hits:
        return substring_hits[0]

    # 2) Jaccard score fallback
    best_i = None
    best_p = None
    best_score = 0.0
    for i, p in candidates:
        score = passage_score(ctx_text_norm, p.get("text") or "")
        if score > best_score:
            best_score = score
            best_i = i
            best_p = p

    if best_i is None:
        return None, None
    return best_i, best_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qca", required=True, help="Path to QCA JSONL with context passages")
    ap.add_argument("--root_full", required=True, help="Root folder containing per-drug full_idx.jsonl dirs")
    ap.add_argument("--out", required=True, help="Path to write aligned QCA JSONL")
    args = ap.parse_args()

    qca_path = Path(args.qca)
    root_full = Path(args.root_full)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load passages keyed by set_id (robust to directory naming)
    full_by_set_id = load_full_idx_by_set_id(root_full)

    n_total = 0
    n_aligned = 0
    n_missing_set = 0
    n_unmatched = 0

    with qca_path.open("r", encoding="utf-8") as fin, \
         out_path.open("w", encoding="utf-8") as fout:

        for line in tqdm(fin, desc="Aligning QCA to full_idx via set_id"):
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except Exception:
                continue

            n_total += 1
            set_id = (rec.get("set_id") or "").strip()
            if not set_id:
                n_missing_set += 1
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue

            passages = full_by_set_id.get(set_id)
            if not passages:
                n_missing_set += 1
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue

            ctx_list = rec.get("context") or []
            for ctx in ctx_list:
                section_title = ctx.get("section_title")
                ctx_text = ctx.get("text") or ""

                best_i, best_p = find_best_passage(ctx_text, passages, section_title=section_title)
                if best_p is None:
                    n_unmatched += 1
                    continue

                # Copy indices + section metadata into the context entry
                ctx["doc_chunk_index"] = best_p.get("doc_chunk_index")
                ctx["section_label"] = best_p.get("section_label")
                ctx["section_code"] = best_p.get("section_code")
                ctx["section_chunk_index"] = best_p.get("section_chunk_index")

                n_aligned += 1

            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[align_qca_to_full_idx] processed {n_total} QCA records")
    print(f"  aligned context passages: {n_aligned}")
    print(f"  missing/unknown set_id:   {n_missing_set}")
    print(f"  unmatched passages:       {n_unmatched}")
    print(f"[OK] wrote {out_path}")


if __name__ == "__main__":
    main()
