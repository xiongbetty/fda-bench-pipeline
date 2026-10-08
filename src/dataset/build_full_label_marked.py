#!/usr/bin/env python3
"""
Build marker-annotated label_marked.txt files for all drugs under a root directory.

For each per-drug folder under --root:
- Prefer full_idx.jsonl if it exists, else fall back to full.jsonl.
- Concatenate passages with explicit markers and (non-repeated) section headers.

Each passage block looks like (only for the first chunk in a section):

||PASSAGE_0000||
3    DOSAGE FORMS AND STRENGTHS
• 5 mEq tablets are uncoated...

For subsequent chunks in the same section, we do:

||PASSAGE_0001||
<text only, no repeated heading>

Rules:
- Marker: ||PASSAGE_{doc_chunk_index}||
  - If doc_chunk_index is missing, we fall back to a running index (0,1,2,...).
- Section heading is written ONLY when chunk_index == 0 and section_title is present,
  mirroring build_full_label.py.
- Separator between passages is configurable via --sep.

Usage:
  python build_marked_labels_dir.py \
    --root fda-data/test \
    --sep $'\n\n'
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Iterator, Dict, Any
from tqdm import tqdm
import re


def load_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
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


def build_marked_label(in_path: Path, out_path: Path, sep: str = "\n\n") -> None:
    """
    Build a single label_marked.txt from full_idx.jsonl or full.jsonl.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wrote_any = False
    fallback_idx = 0  # used if doc_chunk_index is missing

    with out_path.open("w", encoding="utf-8") as w:
        for rec in load_jsonl(in_path):
            text = (rec.get("text") or "").rstrip()
            if not text:
                continue

            section_label = (rec.get("section_label") or "").strip()
            section_title = (rec.get("section_title") or "").strip()

            # Prefer doc_chunk_index if present, else fall back to running index
            raw_idx = rec.get("doc_chunk_index", fallback_idx)
            try:
                doc_idx = int(raw_idx)
            except Exception:
                doc_idx = fallback_idx
            fallback_idx = doc_idx + 1

            # Normalized chunk_index, mirroring build_full_label.py
            try:
                chunk_index = int(rec.get("chunk_index", 0))
            except Exception:
                chunk_index = 0

            # marker line: zero-based index, padded for readability
            marker_line = f"||PASSAGE_{doc_idx:04d}||"

            # Only write the section heading when chunk_index == 0,
            # just like in the original build_full_label.py
            header_line = ""
            if chunk_index == 0 and section_title:
                header_pieces = []
                if not re.match(r'^[0-9]', section_title) and section_label:
                    header_pieces.append(section_label)
                header_pieces.append(section_title)
                header_line = "\t".join(header_pieces)

            if wrote_any:
                # separator between passages
                w.write(sep)

            w.write(marker_line + "\n")
            if header_line:
                w.write(header_line + "\n")
            w.write(text)
            wrote_any = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        required=True,
        help="Root folder containing per-drug subfolders (like aggregate_labels.py)",
    )
    ap.add_argument(
        "--sep",
        default="\n\n",
        help="Separator between passages (default: blank line between passages)",
    )
    args = ap.parse_args()

    root = Path(args.root)
    drug_dirs = sorted([p for p in root.iterdir() if p.is_dir()])

    n_written = 0

    for drug_dir in tqdm(drug_dirs, desc="Building label_marked.txt"):
        full_idx = drug_dir / "full_idx.jsonl"
        full_jsonl = drug_dir / "full.jsonl"

        if full_idx.exists():
            in_path = full_idx
        elif full_jsonl.exists():
            in_path = full_jsonl
        else:
            # nothing to do for this drug
            continue

        out_path = drug_dir / "label_marked.txt"
        build_marked_label(in_path, out_path, sep=args.sep)
        n_written += 1

    print(f"[build_marked_labels_dir] wrote {n_written} label_marked.txt files under {root}")


if __name__ == "__main__":
    main()
