#!/usr/bin/env python3
"""
Merge per-drug QCA JSONLs into a single dataset.

Examples:
  # everything we’ve generated (self-instruct + refusal + highlights)
  python src/merge_triplets.py \
    --root data \
    --names sections_selfinst.qca.jsonl multihop_selfinst.qca.jsonl refusal_selfinst.qca.jsonl highlights.qca.jsonl \
    --out_jsonl dataset/train_docqa.jsonl \
    --manifest dataset/MANIFEST_docqa.json

  # only self-instruct factual + multihop (no highlights, no refusals)
  python src/merge_triplets.py \
    --root data \
    --names sections_selfinst.qca.jsonl multihop_selfinst.qca.jsonl \
    --tasks factual multihop \
    --out_jsonl dataset/train_selfinst.jsonl \
    --manifest dataset/MANIFEST_selfinst.json \
    --shuffle --val_ratio 0.05 --val_out_jsonl dataset/val_selfinst.jsonl
"""
from __future__ import annotations
import argparse, json, os, random
from pathlib import Path
from typing import List, Dict, Any, Tuple

def iter_files(root: Path, names: List[str]) -> List[Path]:
    hits = []
    for dirpath, _, filenames in os.walk(root):
        for n in names:
            if n in filenames:
                hits.append(Path(dirpath) / n)
    return sorted(hits)

def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    out=[]
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s=line.strip()
            if not s: continue
            try:
                out.append(json.loads(s))
            except Exception:
                pass
    return out

def keep_item(item: Dict[str,Any], tasks: List[str] | None, sources: List[str] | None) -> bool:
    if tasks and item.get("task") not in tasks: return False
    if sources and item.get("source") not in sources: return False
    # minimal schema sanity
    if not item.get("question") or "answer" not in item: return False
    return True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Root folder (e.g., data)")
    ap.add_argument("--names", nargs="+", required=True, help="File basenames to include (searched under root)")
    ap.add_argument("--tasks", nargs="*", default=None, help="Optional filter: task names (e.g., factual multihop refusal)")
    ap.add_argument("--sources", nargs="*", default=None, help='Optional filter: sources (e.g., highlights section_selfinst)')
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--val_ratio", type=float, default=0.0, help="0..0.5; if >0, write a val split")
    ap.add_argument("--val_out_jsonl", type=str, default=None)
    args = ap.parse_args()

    random.seed(args.seed)

    files = iter_files(Path(args.root), args.names)
    if not files:
        raise SystemExit("No matching files found.")

    # ingest + filter + dedupe
    all_items: List[Dict[str,Any]] = []
    seen: set[Tuple[str,str]] = set()  # (set_id, question)
    counts = {"total_read":0, "kept":0, "by_task":{}, "by_source":{}}

    for fp in files:
        rows = read_jsonl(fp)
        counts["total_read"] += len(rows)
        for it in rows:
            if not keep_item(it, args.tasks, args.sources):
                continue
            key = (it.get("set_id",""), it.get("question",""))
            if key in seen:
                continue
            seen.add(key)
            all_items.append(it)
            counts["kept"] += 1
            counts["by_task"][it.get("task","unknown")] = counts["by_task"].get(it.get("task","unknown"), 0) + 1
            counts["by_source"][it.get("source","unknown")] = counts["by_source"].get(it.get("source","unknown"), 0) + 1

    if args.shuffle:
        random.shuffle(all_items)

    # optional val split
    val_items: List[Dict[str,Any]] = []
    if args.val_ratio and args.val_ratio > 0 and args.val_out_jsonl:
        k = max(1, int(len(all_items) * args.val_ratio))
        val_items = all_items[:k]
        all_items = all_items[k:]

    # write
    Path(args.out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_jsonl, "w", encoding="utf-8") as w:
        for r in all_items:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")

    if val_items and args.val_out_jsonl:
        Path(args.val_out_jsonl).parent.mkdir(parents=True, exist_ok=True)
        with open(args.val_out_jsonl, "w", encoding="utf-8") as w:
            for r in val_items:
                w.write(json.dumps(r, ensure_ascii=False) + "\n")

    # manifest
    manifest = {
        "files_scanned": [str(p) for p in files],
        "total_read": counts["total_read"],
        "total_kept": counts["kept"],
        "by_task": counts["by_task"],
        "by_source": counts["by_source"],
        "train_path": args.out_jsonl,
        "val_path": args.val_out_jsonl if val_items else None,
        "seed": args.seed,
        "filters": {"tasks": args.tasks, "sources": args.sources},
    }
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, "w", encoding="utf-8") as w:
        json.dump(manifest, w, ensure_ascii=False, indent=2)

    print(f"[merge] train: {len(all_items)} → {args.out_jsonl}")
    if val_items:
        print(f"[merge]   val: {len(val_items)} → {args.val_out_jsonl}")
    print(f"[merge] manifest → {args.manifest}")

if __name__ == "__main__":
    main()
