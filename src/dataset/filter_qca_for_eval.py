#!/usr/bin/env python3
"""
Filter an enriched/aligned QCA file down to examples that are usable for eval.

Assumes input QCA has already been:
  - aligned to full_idx.jsonl (so non-highlights context entries *may* have
    doc_chunk_index / section_label / section_code / section_chunk_index), and/or
  - enriched for highlights (so highlights context entries *may* have
    doc_chunk_index / has_answer, etc.).

This script:
  - DROPS records that are unusable for eval, such as:
      * missing or empty set_id
      * context is empty or not a list
      * no context entries with doc_chunk_index
      * (optionally) highlights with no answer-bearing passages
  - Keeps everything else, and (optionally) prunes context entries
    that lack doc_chunk_index.

Usage:
  python filter_qca_for_eval.py \
    --in  data/qca_enriched.jsonl \
    --out data/qca_eval.jsonl \
    --require_has_answer_for_highlights
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List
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
                continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True, help="Path to enriched/aligned QCA JSONL")
    ap.add_argument("--out", dest="out_path", required=True, help="Path to write filtered QCA JSONL")
    ap.add_argument(
        "--require_has_answer_for_highlights",
        action="store_true",
        help="If set, keep only highlights questions that have at least one context "
             "passage with has_answer == True.",
    )
    args = ap.parse_args()

    in_p = Path(args.in_path)
    out_p = Path(args.out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    n_total = 0
    n_kept = 0
    n_dropped_missing_set = 0
    n_dropped_empty_context = 0
    n_dropped_no_docidx = 0
    n_dropped_highlights_no_answer = 0

    with in_p.open("r", encoding="utf-8") as fin, \
         out_p.open("w", encoding="utf-8") as fout:

        for line in tqdm(fin, desc="Filtering QCA for eval"):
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
                n_dropped_missing_set += 1
                continue

            source = rec.get("source") or ""
            ctx = rec.get("context")
            task = rec.get("task") or ""

            # Normalize context into a list
            if ctx == "" or ctx is None:
                ctx_list: List[Dict[str, Any]] = []
            elif isinstance(ctx, list):
                ctx_list = ctx
            else:
                # weird type, treat as unusable
                ctx_list = []

            if not ctx_list and task != "refusal":
                n_dropped_empty_context += 1
                continue

            # Keep only context entries that have a doc_chunk_index
            good_ctx: List[Dict[str, Any]] = []
            for c in ctx_list:
                if "doc_chunk_index" in c and c["doc_chunk_index"] is not None:
                    good_ctx.append(c)

            if not good_ctx and task != "refusal":
                n_dropped_no_docidx += 1
                continue

            # For highlights, optionally require at least one answer-bearing passage
            if source == "highlights" and args.require_has_answer_for_highlights:
                good_ctx_ans = [c for c in good_ctx if c.get("has_answer")]
                if not good_ctx_ans:
                    n_dropped_highlights_no_answer += 1
                    continue
                # If you want to restrict to only answer-bearing passages, uncomment:
                # good_ctx = good_ctx_ans

            # Write the filtered context back
            rec["context"] = good_ctx
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_kept += 1

    print(f"[filter_qca_for_eval] processed {n_total} records")
    print(f"  kept:                        {n_kept}")
    print(f"  dropped missing set_id:      {n_dropped_missing_set}")
    print(f"  dropped empty/invalid ctx:   {n_dropped_empty_context}")
    print(f"  dropped ctx with no doc_idx: {n_dropped_no_docidx}")
    print(f"  dropped highlights (no ans): {n_dropped_highlights_no_answer}")
    print(f"[OK] wrote {out_p}")


if __name__ == "__main__":
    main()
