#!/usr/bin/env python3
"""
Aggregate per-drug label text into one JSONL.

For each folder under --root:
- If label.txt exists, read it.
- Else, if full.jsonl exists, build label text by concatenating chunks and
  only printing section_title when chunk_index == 0.
- Optionally write missing label.txt (if built).
- Emit one JSONL line per drug: {"drug_name","set_id","drug_id","label"}.

Usage:
  python aggregate_labels.py \
    --root fda-data/test \
    --out fda-data/all/labels.jsonl \
    --write_missing_labels
"""

from __future__ import annotations
import argparse, json
from pathlib import Path
from tqdm import tqdm

from typing import Iterator, Dict, Any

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

def build_label_from_full(full_path: Path, sep: str = "\n") -> str:
    """
    Concatenate label text from full.jsonl, printing section_title only
    when chunk_index == 0.
    """
    parts = []
    wrote_any = False
    for rec in load_jsonl(full_path) or []:
        section_title = (rec.get("section_title") or "").strip()
        text = (rec.get("text") or "").rstrip()
        try:
            chunk_index = int(rec.get("chunk_index", 0))
        except Exception:
            chunk_index = 0
        if not text:
            continue
        if chunk_index == 0 and section_title:
            if wrote_any:
                parts.append("")  # blank line between sections
            parts.append(section_title)
        parts.append(text)
        wrote_any = True
    return sep.join(parts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Root folder containing per-drug subfolders")
    ap.add_argument("--out", required=True, help="Path to write labels.jsonl")
    ap.add_argument("--write_missing_labels", action="store_true",
                    help="If label.txt is missing but full.jsonl exists, write the built text to label.txt")
    ap.add_argument("--sep", default="\n", help="Separator between chunks (default: newline)")
    args = ap.parse_args()

    root = Path(args.root)
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)

    n_written = 0
    with outp.open("w", encoding="utf-8") as w:
        # iterate immediate subdirectories as drug folders
        for drug_dir in tqdm(sorted([p for p in root.iterdir() if p.is_dir()]), desc="Aggregating labels"):

            drug_id = drug_dir.name
            label_txt = drug_dir / "label_marked.txt"
            full_jsonl = drug_dir / "full_idx.jsonl"

            # try to read drug_name/set_id from full.jsonl (first line)
            drug_name = ""
            set_id = ""
            first = None
            for first in load_jsonl(full_jsonl) or []:
                break
            if first:
                drug_name = (first.get("drug_name") or "").strip()
                set_id = (first.get("set_id") or "").strip()

            # obtain label text
            if label_txt.exists():
                label = label_txt.read_text(encoding="utf-8")
            elif full_jsonl.exists():
                label = build_label_from_full(full_jsonl, sep=args.sep)
                if args.write_missing_labels:
                    label_txt.write_text(label, encoding="utf-8")
            else:
                # nothing to do for this drug
                continue

            rec = {
                "drug_name": drug_name or drug_id,
                "set_id": set_id,
                "drug_id": drug_id,
                "label": label
            }
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_written += 1

    print(f"[aggregate_labels] wrote {n_written} records -> {outp}")

if __name__ == "__main__":
    main()
