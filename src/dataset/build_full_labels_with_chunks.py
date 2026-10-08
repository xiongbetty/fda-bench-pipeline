#!/usr/bin/env python3
"""
Convert concatenated label text with ||PASSAGE_XXXX|| markers into
per-label JSONL with a list of chunks whose indices match doc_chunk_index.

Input JSONL (one line per drug label), e.g.:
{
  "drug_name": "12HR Allergy Relief",
  "set_id": "ea5d0e55-2191-4094-b082-24b317f95752",
  "drug_id": "12hr_allergy_relief",
  "label": "||PASSAGE_0000||\\nUses\\n..."
}

Output JSONL (one line per drug label), e.g.:
{
  "set_id": "ea5d0e55-2191-4094-b082-24b317f95752",
  "drug_name": "12HR Allergy Relief",
  "drug_id": "12hr_allergy_relief",
  "chunks": [
    "Uses\\ntemporarily relieves these s...",
    "... chunk 1 ...",
    ""
  ],
  "label_raw": "||PASSAGE_0000||\\nUses\\n..."
}

Usage:
  python build_full_labels_with_chunks.py \
    --in_labels data/labels_raw.jsonl \
    --out_labels data/labels_with_chunks.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Any, List

from tqdm import tqdm

# Matches markers like: ||PASSAGE_0000||
PASSAGE_PATTERN = re.compile(r"\|\|PASSAGE_(\d{4})\|\|")


def parse_chunks(label_text: str) -> List[str]:
    """
    Parse the raw label text with ||PASSAGE_XXXX|| markers into a list of chunks.

    The returned list is indexed so that:
        chunks[doc_chunk_index] == text for that chunk (or "" if missing).

    If no markers are found, the entire label becomes chunk 0.
    """
    if not label_text:
        return []

    parts = PASSAGE_PATTERN.split(label_text)

    # No markers: treat whole text as a single chunk 0
    if len(parts) == 1:
        text = label_text.strip()
        return [text] if text else []

    # parts structure:
    #   [prefix, idx0, chunk0, idx1, chunk1, ...]
    # prefix before the first marker is usually empty or ignorable
    idx_to_text: Dict[int, str] = {}

    for i in range(1, len(parts), 2):
        idx_str = parts[i]
        if i + 1 >= len(parts):
            break
        chunk_text = parts[i + 1].strip()
        if not chunk_text:
            continue
        try:
            idx = int(idx_str)
        except ValueError:
            # If something weird happens, skip this chunk
            continue
        idx_to_text[idx] = chunk_text

    if not idx_to_text:
        # Fallback: treat entire thing as one chunk
        text = label_text.strip()
        return [text] if text else []

    max_idx = max(idx_to_text.keys())
    chunks = ["" for _ in range(max_idx + 1)]
    for idx, text in idx_to_text.items():
        if 0 <= idx <= max_idx:
            chunks[idx] = text

    return chunks


def convert_labels(in_path: Path, out_path: Path) -> None:
    with in_path.open("r", encoding="utf-8") as fin, \
         out_path.open("w", encoding="utf-8") as fout:
        for line in tqdm(fin, desc="Converting labels to chunked format"):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)

            set_id = rec["set_id"]
            drug_name = rec.get("drug_name")
            drug_id = rec.get("drug_id")
            label_text = rec.get("label", "")

            chunks = parse_chunks(label_text)

            out_rec = {
                "set_id": set_id,
                "drug_name": drug_name,
                "drug_id": drug_id,
                # keep original raw label around in case we need it later
                "label_raw": label_text,
                "chunks": chunks,
            }

            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build per-label JSONL with chunks list from PASSAGE markers."
    )
    p.add_argument(
        "--in_labels",
        type=str,
        required=True,
        help="Input labels JSONL with 'label' field containing ||PASSAGE_XXXX|| markers.",
    )
    p.add_argument(
        "--out_labels",
        type=str,
        required=True,
        help="Output JSONL path for chunked labels.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    convert_labels(Path(args.in_labels), Path(args.out_labels))


if __name__ == "__main__":
    main()
