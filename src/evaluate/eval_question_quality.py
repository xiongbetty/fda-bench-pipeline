#!/usr/bin/env python3
"""
Stage 4: Question-Quality Filtering

Modes:
  --mode factual   : run factual question-quality filter
  --mode multihop  : run multihop question-quality filter

Each run:
  - reads full QCA jsonl
  - reads QIDs kept after Stage 3 (judge)
  - filters only items of the relevant task type

Outputs per mode:
  - JSONL summary with question-quality info
  - TXT list of QIDs kept after question-quality for that mode
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Any, Iterable

from tqdm import tqdm

import json
import re
from typing import Dict, Any

from llm_client import call_llm
from evaluate.eval_question_quality_prompts import (
    build_factual_prompt,
    build_multihop_prompt,
)


def _extract_json_or_raise(output: str) -> Dict[str, Any]:
    """
    Extract JSON object from model output.
    Falls back to regex if the model wraps JSON with extra text.
    """
    try:
        return json.loads(output)
    except Exception:
        pass

    m = re.search(r"\{.*\}", output, re.DOTALL)
    if not m:
        raise ValueError("Could not extract JSON from LLM output:\n" + output)
    return json.loads(m.group(0))


def run_factual_question_quality(
    question: str,
    context: str,
    model: str = "gpt-4o-mini",
) -> Dict[str, Any]:
    """
    Run the factual question-quality classifier.

    Uses:
      - build_factual_prompt(question, context) as the user prompt
      - empty system prompt
    """
    prompt = build_factual_prompt(question, context)
    output = call_llm(system_prompt="", user_prompt=prompt, max_tokens=300)

    obj = _extract_json_or_raise(output)
    return {
        "quality": obj.get("quality"),
        "issues": obj.get("issues", []),
        "reason": obj.get("reason", ""),
        "raw_response": output,
    }


def run_multihop_question_quality(
    question: str,
    context_a: str,
    context_b: str,
    model: str = "gpt-4o-mini",
) -> Dict[str, Any]:
    """
    Run the multihop question-quality classifier.
    """
    prompt = build_multihop_prompt(question, context_a, context_b)
    output = call_llm(system_prompt="", user_prompt=prompt, max_tokens=300)

    obj = _extract_json_or_raise(output)
    return {
        "quality": obj.get("quality"),
        "issues": obj.get("issues", []),
        "reason": obj.get("reason", ""),
        "raw_response": output,
    }


def load_processed_qids(summary_path: Path) -> set:
    """Load all QIDs that already exist in the summary JSONL file (for resume)."""
    s = set()
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    qid = rec.get("qid")
                    if qid:
                        s.add(qid)
                except Exception:
                    continue
    return s


def read_jsonl(p: Path) -> Iterable[Dict[str, Any]]:
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                yield json.loads(s)
            except Exception:
                continue


def fsync_file(fh):
    fh.flush()
    os.fsync(fh.fileno())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["factual", "multihop"],
                    help="Which task type to quality-filter")
    ap.add_argument("--in_qca", required=True,
                    help="Full QCA jsonl (same as main pipeline input)")
    ap.add_argument("--in_kept_qids", required=True,
                    help="QIDs kept after judge stage (Stage 3), TSV/TXT; first column=qid")
    ap.add_argument("--out_qquality_summary", required=True,
                    help="Output JSONL with question-quality results for this mode")
    ap.add_argument("--out_qquality_kept_qids", required=True,
                    help="Output TXT with QIDs kept after question-quality for this mode")
    ap.add_argument("--checkpoint_every", type=int, default=100)
    ap.add_argument("--resume", action="store_true",
                    help="Resume from existing summary/kept files by skipping processed QIDs")
    args = ap.parse_args()

    mode = args.mode

    # ---- 1) Load Stage-3 kept QIDs ---- #
    kept_stage3 = set()
    with open(args.in_kept_qids, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if not parts:
                continue
            kept_stage3.add(parts[0])

    print(f"[load] {len(kept_stage3)} QIDs from Stage 3 (judge)")

    # ---- 2) Load QCA rows keyed by qid ---- #
    in_qca = Path(args.in_qca)
    qca_rows: Dict[str, Dict[str, Any]] = {}
    for r in read_jsonl(in_qca):
        qid = r.get("qid")
        if qid and qid in kept_stage3:
            qca_rows[qid] = r

    print(f"[load] {len(qca_rows)} QCA items loaded")

    # ---- 3) Open outputs ---- #
    out_summary = Path(args.out_qquality_summary)
    out_kept = Path(args.out_qquality_kept_qids)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_kept.parent.mkdir(parents=True, exist_ok=True)
    
    processed_qids = set()
    if args.resume:
        processed_qids = load_processed_qids(out_summary)
        print(f"[resume] Loaded {len(processed_qids)} already processed QIDs from {out_summary}")
        summary_mode = "a"
        kept_mode = "a"
    else:
        summary_mode = "w"
        kept_mode = "w"

    summary_fh = out_summary.open(summary_mode, encoding="utf-8")
    kept_fh = out_kept.open(kept_mode, encoding="utf-8")

    n_seen = 0
    n_kept = 0
    n_rejected = 0

    # ---- 4) Iterate over QIDs that passed Stage 3 ---- #
    for qid in tqdm(sorted(kept_stage3), desc=f"question-quality ({mode})"):
        r = qca_rows.get(qid)
        # Skip if already processed this QID in a previous run
        if args.resume and qid in processed_qids:
            continue
        if not r:
            continue

        task = (r.get("task") or "").strip().lower()
        source = (r.get("source") or "").strip().lower()
        q = (r.get("question") or "").strip()

        # Select only items matching this mode; others are ignored in this run.
        if mode == "factual" and task != "factual":
            continue
        if mode == "multihop" and task != "multihop":
            continue

        ctx = r.get("context") or []
        if isinstance(ctx, dict):
            ctx = [ctx]
        ctx_parts = [(c.get("text") or "").strip() for c in ctx if (c.get("text") or "").strip()]

        # ---------- FACTUAL MODE ----------
        if mode == "factual":
            if source == "highlights":
                quality = "good"
                summary_fh.write(json.dumps({
                    "qid": qid,
                    "task": task,
                    "source": source,
                    "question": q,
                    "quality": quality,
                    "issues": "NA",
                    "reason": "NA",
                    "raw_response": "NA",
                }, ensure_ascii=False) + "\n")
            
            else:
                ctx_text = "\n---\n".join(ctx_parts)

                fq = run_factual_question_quality(
                    question=q,
                    context=ctx_text,
                    model="gpt-4o-mini",
                )

                quality = (fq.get("quality") or "").strip().lower()
                issues = fq.get("issues") or []
                reason = (fq.get("reason") or "").strip()

                summary_fh.write(json.dumps({
                    "qid": qid,
                    "task": task,
                    "source": source,
                    "question": q,
                    "quality": quality,
                    "issues": issues,
                    "reason": reason,
                    "raw_response": fq.get("raw_response", ""),
                }, ensure_ascii=False) + "\n")

            if quality == "bad":
                n_rejected += 1
            else:
                kept_fh.write(f"{qid}\n")
                n_kept += 1

        # ---------- MULTIHOP MODE ----------
        else:
            # Expect at least two contexts (A and B); if not, treat as bad
            ctx_a = ctx_parts[0] if len(ctx_parts) > 0 else ""
            ctx_b = ctx_parts[1] if len(ctx_parts) > 1 else ""

            mq = run_multihop_question_quality(
                question=q,
                context_a=ctx_a,
                context_b=ctx_b,
                model="gpt-4o-mini",
            )

            quality = (mq.get("quality") or "").strip().lower()
            issues = mq.get("issues") or []
            reason = (mq.get("reason") or "").strip()

            summary_fh.write(json.dumps({
                "qid": qid,
                "task": task,
                "source": source,
                "question": q,
                "quality": quality,
                "issues": issues,
                "reason": reason,
                "raw_response": mq.get("raw_response", ""),
            }, ensure_ascii=False) + "\n")

            if quality == "bad":
                n_rejected += 1
            else:
                kept_fh.write(f"{qid}\n")
                n_kept += 1

        n_seen += 1
        if n_seen % args.checkpoint_every == 0:
            fsync_file(summary_fh)
            fsync_file(kept_fh)

    fsync_file(summary_fh)
    fsync_file(kept_fh)
    summary_fh.close()
    kept_fh.close()

    print(f"\n=== Question-Quality Stage ({mode}) ===")
    print(f"Evaluated: {n_seen}")
    print(f"Kept:      {n_kept}")
    print(f"Rejected:  {n_rejected}")
    print(f"Summary → {out_summary}")
    print(f"Kept QIDs → {out_kept}")


if __name__ == "__main__":
    main()
