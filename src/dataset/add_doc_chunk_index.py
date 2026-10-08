#!/usr/bin/env python3
"""
Create full_idx.jsonl per drug with extra indices.

For each per-drug folder under --root:
- Read full.jsonl
- Keep all original fields, INCLUDING `chunk_index`
- Add:
    - section_chunk_index: 0..M-1 within (section_label, section_code)
    - doc_chunk_index: 0..N-1 within the entire document (file order)
- Write to full_idx.jsonl in the same folder.
- Does NOT modify full.jsonl.

Usage:
  python add_doc_chunk_index.py \
    --root fda-data/test
"""

from __future__ import annotations
import argparse, json
from pathlib import Path
from collections import defaultdict
from typing import Iterator, Dict, Any
from tqdm import tqdm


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
                # skip malformed lines
                continue


def write_full_idx(full_path: Path, out_path: Path) -> None:
    """
    Read full.jsonl, add section_chunk_index + doc_chunk_index,
    and write to full_idx.jsonl.
    """
    if not full_path.exists():
        return

    section_counts = defaultdict(int)   # (section_label, section_code) -> next local idx
    doc_idx = 0

    with full_path.open("r", encoding="utf-8") as fin, \
         out_path.open("w", encoding="utf-8") as fout:

        for line in fin:
            s = line.strip()
            if not s:
                continue

            try:
                obj = json.loads(s)
            except Exception:
                # If it's malformed, just skip it (or you could write as-is)
                continue

            # Compute per-section local chunk index
            section_key = (obj.get("section_label"), obj.get("section_code"))
            local_idx = section_counts[section_key]
            section_counts[section_key] += 1

            # IMPORTANT: do NOT modify original chunk_index
            obj["section_chunk_index"] = local_idx
            obj["doc_chunk_index"] = doc_idx
            doc_idx += 1

            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        required=True,
        help="Root folder containing per-drug subfolders (same as aggregate_labels.py)",
    )
    args = ap.parse_args()

    root = Path(args.root)
    drug_dirs = sorted([p for p in root.iterdir() if p.is_dir()])

    for drug_dir in tqdm(drug_dirs, desc="Writing full_idx.jsonl"):
        full_jsonl = drug_dir / "full.jsonl"
        full_idx_jsonl = drug_dir / "full_idx.jsonl"
        if full_jsonl.exists():
            write_full_idx(full_jsonl, full_idx_jsonl)

    print("[add_doc_chunk_index] done.")


if __name__ == "__main__":
    main()
