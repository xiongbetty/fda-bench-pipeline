#!/usr/bin/env python3
"""
Concatenate QCA JSONLs into a single file (no schema changes).

Scans: <root>/<drug_id>/*.qca.jsonl   (or explicit --files)
Writes: --out

Optional filters:
  --include-task factual multihop refusal ...
  --include-source highlights section_selfinst ...
  --include-drug-regex "^zorvolex$|^xeljanz$"
"""

from __future__ import annotations
import argparse, json, re
from pathlib import Path
from typing import Iterable, Dict, Any, List, Optional

def read_jsonl(p: Path) -> Iterable[Dict[str, Any]]:
    if not p.exists():
        return
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                yield json.loads(s)
            except Exception:
                # skip malformed lines quietly
                continue

def list_qca_files(root: Path, require_multihop: bool = False) -> List[Path]:
    """Return all *.qca.jsonl files under each <drug_id> folder,
    optionally skipping folders without multihop_selfinst.qca.jsonl.
    """
    files: List[Path] = []
    for drug_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        if require_multihop and not (drug_dir / "multihop_selfinst.qca.jsonl").exists():
            # skip 'dud' drugs with no multihop generation
            continue
        files.extend(sorted(drug_dir.glob("*.qca.jsonl")))
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="Root with per-drug folders (use this OR --files ...)")
    ap.add_argument("--files", nargs="*", help="Explicit list of .qca.jsonl files")
    ap.add_argument("--out", required=True, help="Output merged JSONL")
    ap.add_argument("--include-task", nargs="*", default=[], help="Keep rows whose task is in this list")
    ap.add_argument("--include-source", nargs="*", default=[], help="Keep rows whose source is in this list")
    ap.add_argument("--include-drug-regex", default="", help="Regex on drug_name to keep (optional)")
    ap.add_argument("--require-multihop", action="store_true",
                    help="Only aggregate from folders that contain multihop_selfinst.qca.jsonl")
    args = ap.parse_args()

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)

    files: List[Path] = []
    if args.files:
        files = [Path(x) for x in args.files]
    elif args.root:
        files = list_qca_files(Path(args.root))
    else:
        raise SystemExit("Provide either --root or --files")

    task_whitelist = set([t.lower() for t in args.include_task])
    source_whitelist = set([s.lower() for s in args.include_source])
    drug_re: Optional[re.Pattern] = re.compile(args.include_drug_regex) if args.include_drug_regex else None

    n_written = 0
    with outp.open("w", encoding="utf-8") as w:
        for fp in files:
            for row in read_jsonl(fp):
                task = str(row.get("task","")).lower()
                source = str(row.get("source","")).lower()
                drug = str(row.get("drug_name",""))

                if task_whitelist and task not in task_whitelist:
                    continue
                if source_whitelist and source not in source_whitelist:
                    continue
                if drug_re and not drug_re.search(drug):
                    continue

                w.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_written += 1

    print(f"[concat] scanned {len(files)} files, wrote {n_written} rows -> {outp}")

if __name__ == "__main__":
    main()
