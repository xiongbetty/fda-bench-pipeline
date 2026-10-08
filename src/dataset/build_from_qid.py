#!/usr/bin/env python3
"""
Filter a QCA JSONL using a list of QIDs with category/relevance metadata,
and optionally sample a specified number of examples per question type.

Inputs:
  --qid_meta_txt   TXT file with 3 logical columns:
                   qid, category, relevance
                   e.g.
                   6665ec8ea3f6e708  Dosage Forms & Strengths & Formulation  relevant

                   Category can contain spaces. We parse:
                     first token  -> qid
                     last token   -> relevance
                     middle tokens -> category string

  --in_qca_jsonl   Full QCA JSONL (e.g. full_test_qid.qca.jsonl)
  --out_jsonl      Output filtered JSONL

Optional sampling args:
  --n_highlights   Number to sample from highlights (by source containing "highlight")
  --n_factual      Number to sample from factual (task == 'factual')
  --n_multihop     Number to sample from multihop (task == 'multihop')
  --n_refusal      Number to sample from refusal (task == 'refusal')
  --seed           Random seed (default: 17)

Behavior:
  1) Filters QCA rows to qids present in the TXT.
  2) Attaches qfilter_category and qfilter_relevance from the TXT.
  3) If any of the --n_* sampling args are provided, samples per group.
     Otherwise, returns the full filtered dataset.
"""

import argparse
import json
import random
from pathlib import Path

def read_qid_meta(path: Path):
    """
    Returns dict: qid -> (category, relevance)
    """
    meta = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                # malformed line, skip
                continue
            qid = parts[0]
            relevance = parts[-1]
            category = " ".join(parts[1:-1])
            meta[qid] = (category, relevance)
    return meta

def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                yield json.loads(s)
            except Exception:
                continue

def write_jsonl(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def sample_group(rows, n):
    """
    Sample up to n rows from list. If n is None, return all rows.
    If n <= 0, return empty list.
    """
    if n is None:
        return list(rows)
    if n <= 0:
        return []
    if len(rows) <= n:
        return list(rows)
    return random.sample(rows, n)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qid_meta_txt", required=True, help="TXT with qid, category, relevance")
    ap.add_argument("--in_qca_jsonl", required=True, help="Full QCA JSONL")
    ap.add_argument("--out_jsonl", required=True, help="Output filtered JSONL")

    ap.add_argument("--n_highlights", type=int, default=None, help="Number to sample from highlights")
    ap.add_argument("--n_factual", type=int, default=None, help="Number to sample from factual")
    ap.add_argument("--n_multihop", type=int, default=None, help="Number to sample from multihop")
    ap.add_argument("--n_refusal", type=int, default=None, help="Number to sample from refusal")
    ap.add_argument("--seed", type=int, default=17, help="Random seed for sampling")

    args = ap.parse_args()
    random.seed(args.seed)

    qid_meta_path = Path(args.qid_meta_txt)
    qca_path = Path(args.in_qca_jsonl)
    out_path = Path(args.out_jsonl)

    # 1) Load qid -> (category, relevance)
    meta = read_qid_meta(qid_meta_path)
    print(f"[meta] loaded {len(meta)} qids from {qid_meta_path}")

    # 2) Filter QCA JSONL and attach metadata
    kept = []
    total = 0
    matched = 0
    matched_lines = 0
    seen_qids = set()

    for r in read_jsonl(qca_path):
        total += 1
        qid = (r.get("qid") or "").strip()
        if not qid:
            continue
        if qid not in meta:
            continue
        if qid in seen_qids:
            # already kept one record for this qid; skip duplicates
            continue
        seen_qids.add(qid)
        cat, rel = meta[qid]
        r["qfilter_category"] = cat
        r["qfilter_relevance"] = rel
        kept.append(r)
        matched_lines += 1

    print(f"[filter] scanned {total} QCA rows, matched {matched} qids")

    # 3) Decide if we are sampling or returning full filtered dataset
    sampling_requested = any(
        x is not None
        for x in [args.n_highlights, args.n_factual, args.n_multihop, args.n_refusal]
    )

    if not sampling_requested:
        # No sampling args provided → return full filtered dataset
        write_jsonl(kept, out_path)
        print(f"[done] no sampling requested; wrote all {len(kept)} rows → {out_path}")
        return

    # 4) Group rows into highlights / factual / multihop / refusal
    groups = {
        "highlights": [],
        "factual": [],
        "multihop": [],
        "refusal": [],
    }

    others = []

    for r in kept:
        task = (r.get("task") or "").strip().lower()
        source = (r.get("source") or "").strip().lower()

        if "highlight" in source:
            groups["highlights"].append(r)
        elif task in groups:
            groups[task].append(r)
        else:
            others.append(r)

    print("[groups] counts before sampling:")
    for gname, glist in groups.items():
        print(f"  {gname:10s}: {len(glist)}")
    if others:
        print(f"  others    : {len(others)} (not sampled, not in highlights/factual/multihop/refusal)")

    # 5) Sample per group according to requested numbers
    sampled = []
    sampled.extend(sample_group(groups["highlights"], args.n_highlights))
    sampled.extend(sample_group(groups["factual"], args.n_factual))
    sampled.extend(sample_group(groups["multihop"], args.n_multihop))
    sampled.extend(sample_group(groups["refusal"], args.n_refusal))

    print("[sample] after sampling:")
    print(f"  highlights: {len(sample_group(groups['highlights'], args.n_highlights))}")
    print(f"  factual   : {len(sample_group(groups['factual'], args.n_factual))}")
    print(f"  multihop  : {len(sample_group(groups['multihop'], args.n_multihop))}")
    print(f"  refusal   : {len(sample_group(groups['refusal'], args.n_refusal))}")
    print(f"  total sampled: {len(sampled)}")

    # 6) Write sampled rows
    write_jsonl(sampled, out_path)
    print(f"[done] wrote sampled toy set ({len(sampled)} rows) → {out_path}")

if __name__ == "__main__":
    main()
