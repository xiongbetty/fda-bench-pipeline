#!/usr/bin/env python3
# stamp_qids.py
import argparse, json
from pathlib import Path
import hashlib, json

def answer_text_of(row):
    a = row.get("answer")
    return (a.get("text") if isinstance(a, dict) else a) or ""

def make_qid(row: dict) -> str:
    key = {
        "set_id": row.get("set_id", ""),
        "drug_name": row.get("drug_name", ""),
        "source": row.get("source", ""),
        "task": row.get("task", ""),
        "question": row.get("question", ""),
        "answer_text": answer_text_of(row),
    }
    s = json.dumps(key, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]  # short, readable

def read_jsonl(p: Path):
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                try:
                    yield json.loads(s)
                except:
                    continue

def write_jsonl(rows, p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as w:
        for r in rows:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_jsonl", required=True)
    ap.add_argument("--out_jsonl", required=True)
    args = ap.parse_args()

    inp = Path(args.in_jsonl); outp = Path(args.out_jsonl)
    out_rows = []
    for r in read_jsonl(inp):
        if not r.get("qid"):
            r["qid"] = make_qid(r)
        out_rows.append(r)
    write_jsonl(out_rows, outp)
    print(f"[stamp_qids] wrote {len(out_rows)} -> {outp}")

if __name__ == "__main__":
    main()
