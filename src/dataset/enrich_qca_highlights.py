#!/usr/bin/env python3
"""
Enrich QCA records with passage metadata from full_idx.jsonl, focusing on
highlights questions that currently have empty context.

For each QCA record:
- Use set_id to find the corresponding full_idx.jsonl.
- If source == "highlights" AND context is empty:
    1) Use `references` and `citations` to select all chunks from the referenced sections.
       * If a label like "8" is referenced, include 8, 8.1, 8.2, ...
       * If a label like "8.3" is referenced, include only 8.3 (and 8.3.x), NOT 8.1, 8.2, etc.
    2) Tag which of those chunks contain the answer text (`has_answer`).
    3) Replace the empty `context` with a list of passages, each containing:
        - text
        - doc_chunk_index
        - section_label
        - section_code
        - section_chunk_index
        - has_answer (bool)
- All other records are passed through unchanged.
"""

from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from typing import Dict, Any, List, Set
from tqdm import tqdm


def load_jsonl(path: Path):
    """Yield JSON objects from a JSONL file, skipping malformed lines."""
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
                continue


def load_full_idx_by_set_id(root_full: Path) -> Dict[str, List[Dict[str, Any]]]:
    """
    Scan root_full for full_idx.jsonl files.
    For each file:
      - read all records
      - grab set_id from the first record
      - store the list of records keyed by that set_id.
    Directory names (drug_name, etc.) do NOT matter.
    """
    by_set_id: Dict[str, List[Dict[str, Any]]] = {}

    for drug_dir in root_full.iterdir():
        if not drug_dir.is_dir():
            continue

        full_idx_path = drug_dir / "full_idx.jsonl"
        if not full_idx_path.exists():
            continue

        recs = list(load_jsonl(full_idx_path))
        if not recs:
            continue

        set_id = (recs[0].get("set_id") or "").strip()
        if not set_id:
            continue

        by_set_id[set_id] = recs

    return by_set_id


# ---------- Reference / citation parsing ----------

_SECTION_LABEL_RE = re.compile(r"^\d+(?:\.\d+)*$")


def parse_reference_sections(ref: Any) -> (List[str], List[str]):
    """
    From references like:
        "1 INDICATIONS AND USAGE"
        "8.3 USE IN SPECIFIC POPULATIONS"
        ["10 WARNINGS", "10.1 Something"]
    extract:
      - labels: ["1"], ["8.3"], ["10", "10.1"], ...
      - titles: full strings.
    """
    labels: List[str] = []
    titles: List[str] = []

    if isinstance(ref, str):
        ref = [ref]
    if not isinstance(ref, list):
        return labels, titles

    for r in ref:
        if not isinstance(r, str):
            continue
        s = r.strip()
        if not s:
            continue
        titles.append(s)
        parts = s.split()
        if not parts:
            continue
        first = parts[0].rstrip(".")
        if _SECTION_LABEL_RE.match(first):
            labels.append(first)

    return labels, titles


def parse_citation_labels(citations: Any) -> List[str]:
    """
    From citations like ["1", "14", "8.3", "8.4"], extract section labels as strings:
      -> ["1", "14", "8.3", "8.4"].
    """
    labels: List[str] = []
    if not isinstance(citations, list):
        return labels
    for c in citations:
        s = str(c).strip().rstrip(".")
        if _SECTION_LABEL_RE.match(s):
            labels.append(s)
    return labels


def _refine_candidate_labels(candidate_labels: Set[str]) -> Set[str]:
    """
    Adjust candidate_labels so that:
      - If ONLY '8' is present -> keep '8' and treat it as 8 + all 8.x.
      - If '8' AND '8.3', '8.4' are present -> keep only '8.3', '8.4'
        (i.e., explicit subsections override the coarse label).

    More generally:
      - Any label with a dot (like "8.3") is considered "fine".
      - Coarse labels (no dot, e.g. "8") are dropped if they are the prefix
        of any fine label.
    """
    if not candidate_labels:
        return candidate_labels

    fine_labels = {lab for lab in candidate_labels if "." in lab}
    coarse_prefixes = {lab.split(".")[0] for lab in fine_labels}

    effective: Set[str] = set()
    for lab in candidate_labels:
        if "." in lab:
            # always keep fine labels
            effective.add(lab)
        else:
            # keep coarse label only if no fine label starts with it
            if lab not in coarse_prefixes:
                effective.add(lab)

    return effective


def select_passages_by_refs(
    passages: List[Dict[str, Any]],
    references: Any,
    citations: Any,
) -> List[Dict[str, Any]]:
    """
    Given all passages for a label and the QCA references/citations fields,
    select all chunks (passages) from the referenced sections.

    Matching heuristics:
    - references like "10 INDICATIONS AND USAGE":
        -> label "10" => match section_label == "10" or startswith "10."
           so "10", "10.1", "10.2", etc. are all included.
    - references like "8.3 USE IN SPECIFIC POPULATIONS":
        -> label "8.3" => match section_label == "8.3" or startswith "8.3."
           (but NOT "8.1" or "8.2").
    - citations like ["8.3", "8.4"]:
        -> labels "8.3", "8.4" => only those and their sub-subsections.
    """
    ref_labels, ref_titles = parse_reference_sections(references)
    cit_labels = parse_citation_labels(citations)

    candidate_labels: Set[str] = set(ref_labels) | set(cit_labels)
    candidate_labels = _refine_candidate_labels(candidate_labels)

    candidate_titles: Set[str] = set(t.lower() for t in ref_titles)

    selected: List[Dict[str, Any]] = []

    for p in passages:
        sec_label = (p.get("section_label") or "").strip()
        sec_title = (p.get("section_title") or "").strip()
        sec_title_lower = sec_title.lower()

        match = False

        # --- Match by section_label with hierarchy semantics ---
        # If lab is "8"  -> sec_label == "8" or sec_label startswith "8."
        # If lab is "8.3"-> sec_label == "8.3" or sec_label startswith "8.3."
        if sec_label and candidate_labels:
            for lab in candidate_labels:
                if sec_label == lab or sec_label.startswith(lab + "."):
                    match = True
                    break

        # --- Match by full title (case-insensitive) or title prefix ---
        if not match and candidate_titles:
            if sec_title_lower in candidate_titles:
                match = True
            else:
                for t in candidate_titles:
                    if sec_title_lower.startswith(t):
                        match = True
                        break

        # --- Match by "N " or "N." prefix in the title (e.g., "10 WARNINGS", "8.3 Something") ---
        if not match and candidate_labels and sec_title:
            for lab in candidate_labels:
                if sec_title.startswith(lab + " ") or sec_title.startswith(lab + "."):
                    match = True
                    break

        if match:
            selected.append(p)

    # Sort deterministically by doc_chunk_index if present
    selected.sort(key=lambda p: int(p.get("doc_chunk_index", 0)))
    return selected


# ---------- Answer-aware tagging ----------

def normalize_for_match(s: str) -> str:
    """Simple normalization: lowercase, collapse whitespace."""
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tag_answer_passages(passages: List[Dict[str, Any]], answer_text: str):
    """
    Given a list of passages (each with 'text') and an answer string,
    add a boolean 'has_answer' field to each passage.

    Strategy:
      1) If the normalized answer is a substring of the normalized passage text,
         mark has_answer = True.
      2) If none match by substring, optionally tag the best-overlap passage.
    """
    if not answer_text:
        for p in passages:
            p["has_answer"] = False
        return

    ans_norm = normalize_for_match(answer_text)

    # First pass: substring matches
    any_hit = False
    for p in passages:
        p_text = p.get("text") or ""
        p_norm = normalize_for_match(p_text)
        has_ans = ans_norm in p_norm
        p["has_answer"] = has_ans
        if has_ans:
            any_hit = True

    if any_hit:
        return

    # Optional fallback: Jaccard token overlap to tag a best guess
    def toks(s: str):
        return set(normalize_for_match(s).split())

    ans_tokens = toks(answer_text)
    best_p = None
    best_score = 0.0

    for p in passages:
        p_tokens = toks(p.get("text") or "")
        if not ans_tokens or not p_tokens:
            continue
        inter = len(ans_tokens & p_tokens)
        union = len(ans_tokens | p_tokens)
        score = inter / union
        if score > best_score:
            best_score = score
            best_p = p

    if best_p is not None and best_score > 0.0:
        best_p["has_answer"] = True
    # others remain False (default from substring pass)


# ---------- Main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qca", required=True, help="Path to original QCA JSONL")
    ap.add_argument("--root_full", required=True, help="Root folder with per-drug full_idx.jsonl dirs")
    ap.add_argument("--out", required=True, help="Path to write enriched QCA JSONL")
    args = ap.parse_args()

    qca_path = Path(args.qca)
    root_full = Path(args.root_full)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load full_idx passages keyed by set_id
    full_by_set_id = load_full_idx_by_set_id(root_full)

    n_total = 0
    n_highlights_empty = 0
    n_highlights_filled = 0

    with qca_path.open("r", encoding="utf-8") as fin, \
         out_path.open("w", encoding="utf-8") as fout:

        for line in tqdm(fin, desc="Enriching highlights with passages"):
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except Exception:
                continue

            n_total += 1
            set_id = (rec.get("set_id") or "").strip()
            source = rec.get("source") or ""
            ctx = rec.get("context")

            # Normalize context into a list
            if ctx == "" or ctx is None:
                ctx_list: List[Dict[str, Any]] = []
            else:
                ctx_list = ctx

            passages = full_by_set_id.get(set_id)

            # Only handle highlights with empty context here
            if source == "highlights" and not ctx_list and passages:
                n_highlights_empty += 1
                refs = rec.get("references")
                cits = rec.get("citations")
                answer = rec.get("answer") or ""

                # 1) select all relevant chunks from referenced sections
                selected = select_passages_by_refs(passages, refs, cits)

                # 2) tag which of these contain the answer
                tag_answer_passages(selected, answer)

                # 3) build new context entries
                new_ctx: List[Dict[str, Any]] = []
                for p in selected:
                    new_ctx.append({
                        "doc_id": None,  # optional; you can define a format later
                        "section_title": p.get("section_title"),
                        "text": p.get("text"),
                        "doc_chunk_index": p.get("doc_chunk_index"),
                        "section_label": p.get("section_label"),
                        "section_code": p.get("section_code"),
                        "section_chunk_index": p.get("section_chunk_index"),
                        "has_answer": bool(p.get("has_answer", False)),
                    })

                rec["context"] = new_ctx
                if new_ctx:
                    n_highlights_filled += 1

            # All other records (non-highlights or already-contextful) are written unchanged
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[enrich_qca_highlights] processed {n_total} QCA records")
    print(f"  highlights with empty context seen:  {n_highlights_empty}")
    print(f"  highlights where context was filled: {n_highlights_filled}")
    print(f"[OK] wrote {out_path}")


if __name__ == "__main__":
    main()
