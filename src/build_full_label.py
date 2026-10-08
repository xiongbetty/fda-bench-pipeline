#!/usr/bin/env python3
"""
Concatenate an FDA label from full.jsonl:
- For each record, write the text.
- Only write the section_title when chunk_index == 0 (so it appears once).
Usage:
  python build_full_label.py --in /path/to/full.jsonl --out /path/to/label.txt
"""

import argparse, json
from pathlib import Path

def load_jsonl(p: Path):
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                # skip malformed lines quietly
                continue

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True, help="Path to full.jsonl")
    ap.add_argument("--out", dest="out_path", required=True, help="Path to write concatenated label .txt")
    ap.add_argument("--sep", default="\n", help="Separator between chunks (default: newline)")
    args = ap.parse_args()

    in_p = Path(args.in_path)
    out_p = Path(args.out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    wrote_any = False
    with out_p.open("w", encoding="utf-8") as w:
        for rec in load_jsonl(in_p):
            section_title = (rec.get("section_title") or "").strip()
            text = (rec.get("text") or "").rstrip()
            # chunk_index may be str or int; normalize
            try:
                chunk_index = int(rec.get("chunk_index", 0))
            except Exception:
                chunk_index = 0

            if not text:
                continue

            # Only write the section title when chunk_index == 0
            if chunk_index == 0 and section_title:
                if wrote_any:
                    w.write("\n")  # blank line between sections
                w.write(section_title + "\n")

            # Write the chunk text
            w.write(text + args.sep)
            wrote_any = True

    print(f"[OK] wrote {out_p}")

if __name__ == "__main__":
    main()
