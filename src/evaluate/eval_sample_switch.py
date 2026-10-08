#!/usr/bin/env python3
"""
Eval mixed QCA with per-type prompts:
- Skip highlights
- Refusal -> refusal prompt
- Sections/Multihop -> regular prompt
"""

from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Dict, Any, Iterable, List, Tuple

import pandas as pd
from tqdm import tqdm
import os
import re

from llm_client import call_llm
from evaluate.eval_prompts import *
from evaluate.rule_filters import (
    eval_factual_full,
    eval_multihop_full,
    eval_question_basic
)
from evaluate.eval_question_prompts import build_filter_prompt
import hashlib

def append_jsonl_line(fh, obj):
    fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

def fsync_file(fh):
    fh.flush()
    os.fsync(fh.fileno())
    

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

def read_jsonl(p: Path) -> Iterable[Dict[str, Any]]:
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                try:
                    yield json.loads(s)
                except Exception:
                    continue

def write_jsonl(rows: List[Dict[str, Any]], p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as w:
        for r in rows:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")

def get_context_text(r: Dict[str, Any], max_chars: int = 6000) -> str:
    """Join context[*].text with separators; cap length for token control."""
    ctx = r.get("context") or []
    if isinstance(ctx, dict):
        ctx = [ctx]
    parts = []
    for c in ctx:
        t = (c.get("text") or "").strip()
        if t:
            parts.append(t)
    return ("\n---\n".join(parts)).strip()[:max_chars]

def get_context_parts(rec: Dict[str, Any], max_chars: int = 6000) -> Tuple[str, List[str]]:
    ctx = rec.get("context") or []
    if isinstance(ctx, dict): ctx = [ctx]
    parts = [(c.get("text") or "").strip() for c in ctx if (c.get("text") or "").strip()]
    joined = ("\n---\n".join(parts)).strip()[:max_chars]
    return joined, parts

# --- label lookup for refusals ---
def load_labels_map(labels_jsonl: Path) -> Tuple[Dict[str,str], Dict[str,str], Dict[str,str]]:
    """Return three lookup maps: by drug_name (lower), by set_id, by drug_id -> label text."""
    by_name: Dict[str,str] = {}
    by_set: Dict[str,str] = {}
    by_id:  Dict[str,str] = {}
    if not labels_jsonl:
        return by_name, by_set, by_id
    for rec in read_jsonl(labels_jsonl):
        label_txt = rec.get("label") or ""
        if not label_txt:
            continue
        dn = (rec.get("drug_name") or "").strip().lower()
        sid = (rec.get("set_id") or "").strip()
        did = (rec.get("drug_id") or "").strip()
        if dn:  by_name[dn] = label_txt
        if sid: by_set[sid] = label_txt
        if did: by_id[did]  = label_txt
    return by_name, by_set, by_id

def lookup_full_label(r: Dict[str, Any],
                      by_name: Dict[str,str], by_set: Dict[str,str], by_id: Dict[str,str]) -> str:
    """Find the full label text for a row using drug_name, then set_id, then drug_id."""
    dn = (r.get("drug_name") or "").strip().lower()
    sid = (r.get("set_id") or "").strip()
    did = (r.get("drug_id") or "").strip()
    return by_name.get(dn) or by_set.get(sid) or by_id.get(did) or ""

def _push_summary_streaming(fh, r: Dict[str, Any], status: str, stage: str, reasons: List[str] | None = None):
    qid = r.get("meta", {}).get("id", {}).get("qid", "")
    qf = r.get("meta", {}).get("question_filter", {}) or {}
    filt = r.get("meta", {}).get("filter", {}) or {}
    judge = r.get("meta", {}).get("judge", {}) or {}
    
    if "supporting_evidence" in judge:
        evidence = judge.get("supporting_evidence", "")
    elif "evidence_A" in judge or "evidence_B" in judge:
        evA = judge.get("evidence_A", "")
        evB = judge.get("evidence_B", "")
        evidence = " | ".join([e for e in [evA, evB] if e])
    else:
        evidence = ""
        
    row = {
        "qid": qid,
        "status": status,
        "stage": stage,
        "reasons": ";".join(reasons or filt.get("reasons", []) or []),
        "task": (r.get("task") or ""),
        "drug_name": (r.get("drug_name") or ""),
        "source": (r.get("source") or ""),
        "question": (r.get("question") or ""),
        "qfilter_category": qf.get("category", ""),
        "qfilter_relevance": qf.get("relevance", ""),
        "qfilter_reason": qf.get("reason", ""),
        "judge_is_correct": judge.get("is_correct", ""),
        "judge_supporting_evidence": evidence[:400],
    }
    append_jsonl_line(fh, row)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_qca", required=True, help="input QCA jsonl (mixed or single task)")
    ap.add_argument("--labels_jsonl", default="", help="labels.jsonl for doc-wide refusal judging")
    ap.add_argument("--min_overlap", type=float, default=0.10, help="per-section span threshold")
    ap.add_argument("--min_overlap_multihop", type=float, default=0.10, help="per-section span threshold for multihop")
    ap.add_argument("--allow_empty_context", action="store_true", help="allow empty context (rare)")
    ap.add_argument("--out_filter_summary", required=True, help="summary JSONL (append-safe)")
    ap.add_argument("--out_kept_qids", required=True, help="txt list of kept QIDs (append-safe)")
    ap.add_argument("--checkpoint_every", type=int, default=100, help="flush+fsync every N items")
    ap.add_argument("--resume", action="store_true", help="resume from existing summary/kept files by skipping processed QIDs")
    args = ap.parse_args()
    
    processed_qids = set()

    summary_path = Path(args.out_filter_summary)
    kept_qids_path = Path(args.out_kept_qids)

    # Create directories
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    kept_qids_path.parent.mkdir(parents=True, exist_ok=True)

    if args.resume:
        processed_qids = load_processed_qids(summary_path)
        print(f"[resume] Loaded {len(processed_qids)} already processed QIDs from {summary_path}")

    # Open output files once (append-safe)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    kept_qids_path.parent.mkdir(parents=True, exist_ok=True)
    summary_fh = summary_path.open("a", encoding="utf-8")
    kept_fh = kept_qids_path.open("a", encoding="utf-8")

    # --- load ---
    rows = list(read_jsonl(Path(args.in_qca)))
    n_processed = 0

    # --- optional label maps for refusal (doc-wide context) ---
    by_name = by_set = by_id = {}
    if args.labels_jsonl:
        by_name, by_set, by_id = load_labels_map(Path(args.labels_jsonl))

    # --- pass 1: rules → pass 2: judge ---
    for r in tqdm(rows, desc="Evaluating"):
        qid = make_qid(r)
        r.setdefault("meta", {}).setdefault("id", {})["qid"] = qid

        # Skip already processed QIDs if resuming
        if args.resume and qid in processed_qids:
            continue
        
        src = (r.get("source") or "").lower()
        # skip highlights
        if src == "highlights":
            r.setdefault("meta", {}).setdefault("eval", {})["skipped_reason"] = "highlights_source"
            _push_summary_streaming(summary_fh, r, status="kept", stage="highlights", reasons=["highlights_source"])
            category = (r.get("meta", {}).get("question_filter", {}).get("category", "").replace("\n", " ").strip())
            relevance = (r.get("meta", {}).get("question_filter", {}).get("relevance", "").strip())
            kept_fh.write(f"{qid}\t{category or 'NA'}\t{relevance or 'NA'}\n")
            n_processed += 1
            if n_processed % args.checkpoint_every == 0:
                fsync_file(summary_fh); fsync_file(kept_fh)
            continue
        task = (r.get("task") or "").strip().lower()
        drug = (r.get("drug_name") or "").strip()
        q = (r.get("question") or "").strip()
        a_text = answer_text_of(r)

        ctx_text, ctx_parts = get_context_parts(r)

        # -------- RULES --------
        if task == "multihop":
            if len(ctx_parts) < 2:
                ok_rules, reasons = False, ["need_two_contexts"]
            else:
                ok_rules, reasons = eval_multihop_full(
                    item={"question": q, "answer": a_text},
                    ctx_a=ctx_parts[0], ctx_b=ctx_parts[1],
                    drug_name=drug,
                    qlen=(8, 180), alen=(5, 600),
                    min_overlap_each=args.min_overlap_multihop
                )
        elif task == "refusal":
            # simple structural rule for refusal: empty answer + sane Q length
            if not (((a_text == "") or (a_text == "Information not found!")) and (8 <= len(q) <= 180)):
                ok_rules, reasons = False, ["refusal_format"]
            else:
                ok_rules, reasons = eval_question_basic(
                    item={"question": q, "answer": a_text},
                    drug_name=drug,
                    qlen=(8, 180), alen=(0, 600)
                )
        else:  # factual/self-instruct
            if not ctx_text and not args.allow_empty_context:
                ok_rules, reasons = False, ["empty_context"]
            else:
                ok_rules, reasons = eval_factual_full(
                    item={"question": q, "answer": a_text},
                    context=ctx_text,
                    drug_name=drug,
                    qlen=(8, 180), alen=(5, 600),
                    min_overlap=args.min_overlap
                )

        if not ok_rules:
            r.setdefault("meta", {}).setdefault("filter", {})["stage"] = "rules"
            r["meta"]["filter"]["reasons"] = reasons
            _push_summary_streaming(summary_fh, r, status="rejected", stage="rules", reasons=reasons)
            n_processed += 1
            if n_processed % args.checkpoint_every == 0:
                fsync_file(summary_fh); fsync_file(kept_fh)
            continue
        
        # -------- JUDGE (Question) --------
        # Optional: run question-level classification prompt to tag relevance and category
        q_prompt = build_filter_prompt(q)
        q_raw = call_llm(system_prompt="", user_prompt=q_prompt, max_tokens=500)
        
        # Parse LLM output
        q_parsed = {}
        try:
            q_parsed = json.loads(q_raw.strip())
        except Exception:
            # fallback: try extracting JSON substring if model adds extra text
            match = re.search(r"\{.*\}", q_raw, re.DOTALL)
            if match:
                q_parsed = json.loads(match.group(0))
        
        # Normalize keys (robust to small differences)
        cat = (q_parsed.get("category") or "").strip()
        rel = (q_parsed.get("relevance") or "").strip().lower()
        reason = (q_parsed.get("reason") or "").strip()
        
        r.setdefault("meta", {}).setdefault("question_filter", {}).update({
            "category": cat,
            "relevance": rel,
            "reason": reason,
            "raw_response": q_raw.strip(),
        })
        
        # Optional: skip items marked as irrelevant before QCA evaluation
        if rel == "irrelevant":
            r.setdefault("meta", {}).setdefault("filter", {})["stage"] = "question_filter"
            r["meta"]["filter"]["reasons"] = [f"irrelevant_question:{cat}"]
            _push_summary_streaming(summary_fh, r, status="rejected", stage="question_filter", reasons=["irrelevant_question"])
            n_processed += 1
            if n_processed % args.checkpoint_every == 0:
                fsync_file(summary_fh); fsync_file(kept_fh)
            continue

        # -------- JUDGE (QCA) --------
        if task == "multihop":
            prompt = build_multihop_eval_prompt(q, ctx_parts[0], ctx_parts[1], a_text)
            raw = call_llm(system_prompt="", user_prompt=prompt, max_tokens=320)
            judge = parse_multihop_eval_output(raw)
            ok_judge = multihop_is_correct(judge)
            if ok_judge:
                r.setdefault("meta", {}).setdefault("judge", {}).update({
                    **judge,
                    "reason": "supported_by_A_and_B",
                })
                _push_summary_streaming(summary_fh, r, status="kept", stage="judge", reasons=["factual_supported"])
                category = (r.get("meta", {}).get("question_filter", {}).get("category", "").replace("\n", " ").strip())
                relevance = (r.get("meta", {}).get("question_filter", {}).get("relevance", "").strip())
                kept_fh.write(f"{qid}\t{category or 'NA'}\t{relevance or 'NA'}\n")
                n_processed += 1
                if n_processed % args.checkpoint_every == 0:
                    fsync_file(summary_fh); fsync_file(kept_fh)
            else:
                r.setdefault("meta", {}).setdefault("judge", {}).update({
                    **judge,
                    "reason": "multihop_fail"
                })
                r.setdefault("meta", {}).setdefault("filter", {})["stage"] = "judge"
                r["meta"]["filter"]["reasons"] = [f"mhop_flags:{judge}"]
                _push_summary_streaming(summary_fh, r, status="rejected", stage="judge", reasons=[f"mhop_fail"])
                n_processed += 1
                if n_processed % args.checkpoint_every == 0:
                    fsync_file(summary_fh); fsync_file(kept_fh)
        elif task == "refusal":
            # use doc-wide label if available (prevents false "found" on small chunks)
            full_label = lookup_full_label(r, by_name, by_set, by_id)
            ref_ctx = full_label if full_label else ctx_text
            prompt = build_refusal_eval_prompt(q, ref_ctx, a_text)
            raw = call_llm(system_prompt="", user_prompt=prompt, max_tokens=280)
            parsed = parse_eval_output_full(raw)
            ok_judge = parsed["is_correct"]  # True means refusal appropriate
            if ok_judge:
                r.setdefault("meta", {}).setdefault("judge", {}).update({
                    "is_correct": True,
                    "supporting_evidence": parsed["supporting_evidence"],
                    "reason": "no answer present in context (refusal appropriate)"
                })
                _push_summary_streaming(summary_fh, r, status="kept", stage="judge", reasons=["factual_supported"])
                category = (r.get("meta", {}).get("question_filter", {}).get("category", "").replace("\n", " ").strip())
                relevance = (r.get("meta", {}).get("question_filter", {}).get("relevance", "").strip())
                kept_fh.write(f"{qid}\t{category or 'NA'}\t{relevance or 'NA'}\n")
                n_processed += 1
                if n_processed % args.checkpoint_every == 0:
                    fsync_file(summary_fh); fsync_file(kept_fh)
            else:
                r.setdefault("meta", {}).setdefault("judge", {}).update({
                    "is_correct": False,
                    "supporting_evidence": parsed.get("supporting_evidence", "")
                })
                r.setdefault("meta", {}).setdefault("filter", {})["stage"] = "judge"
                r["meta"]["filter"]["reasons"] = ["refusal_incorrect"]
                _push_summary_streaming(summary_fh, r, status="rejected", stage="judge", reasons=["refusal_incorrect"])
                n_processed += 1
                if n_processed % args.checkpoint_every == 0:
                    fsync_file(summary_fh); fsync_file(kept_fh)
        else:
            prompt = build_eval_prompt(q, ctx_text, a_text)
            raw = call_llm(system_prompt="", user_prompt=prompt, max_tokens=320)
            parsed = parse_eval_output_full(raw)
            ok_judge = parsed["is_correct"]  # True means supported by context
            if ok_judge:
                r.setdefault("meta", {}).setdefault("judge", {}).update({
                    "is_correct": True,
                    "supporting_evidence": parsed["supporting_evidence"],
                    "reason": "supported by extracted sentence(s)"
                })
                _push_summary_streaming(summary_fh, r, status="kept", stage="judge", reasons=["factual_supported"])
                category = (r.get("meta", {}).get("question_filter", {}).get("category", "").replace("\n", " ").strip())
                relevance = (r.get("meta", {}).get("question_filter", {}).get("relevance", "").strip())
                kept_fh.write(f"{qid}\t{category or 'NA'}\t{relevance or 'NA'}\n")
                n_processed += 1
                if n_processed % args.checkpoint_every == 0:
                    fsync_file(summary_fh); fsync_file(kept_fh)
            else:
                r.setdefault("meta", {}).setdefault("judge", {}).update({
                    "is_correct": False,
                    "supporting_evidence": parsed.get("supporting_evidence", "")
                })
                r.setdefault("meta", {}).setdefault("filter", {})["stage"] = "judge"
                r["meta"]["filter"]["reasons"] = ["factual_unsupported"]
                _push_summary_streaming(summary_fh, r, status="rejected", stage="judge", reasons=["factual_unsupported"])
                n_processed += 1
                if n_processed % args.checkpoint_every == 0:
                    fsync_file(summary_fh); fsync_file(kept_fh)

    fsync_file(summary_fh); fsync_file(kept_fh)
    summary_fh.close(); kept_fh.close()
    print(f"[summary] wrote to {args.out_filter_summary}")
    print(f"[kept] wrote to {args.out_kept_qids}")

if __name__ == "__main__":
    main()
