#!/usr/bin/env python3
"""
Integrate Stage 4 question-quality judgments into the QCA *results* jsonl,
and report final QID counts by task, including highlights.

Key point:
- Highlights questions are task="factual", source="highlights", and their
  final acceptance is indicated by stage="highlights", status="kept".
- ALL such highlight QIDs with highlights/kept are final_keep=True,
  regardless of Stage 4.

Inputs:
  --qca_results_in   : QCA results jsonl (rules, highlights, judge, etc.)
  --factual_stage4   : Stage 4 factual jsonl
  --multihop_stage4  : Stage 4 multihop jsonl
  --qca_results_out  : Output QCA results jsonl (after Stage 4 integration)

QID-level logic:

  For each qid, we track:
    - task, source
    - judge_kept      (any stage=="judge" & status=="kept")
    - highlights_kept (any stage=="highlights" & status=="kept")

  Let is_highlights = (source == "highlights").

  Then:

    if is_highlights and highlights_kept:
        final_keep = True

    elif judge_kept:
        if task in {"factual", "multihop"} and not is_highlights:
            require Stage 4 record AND quality == "good"
        else:
            # refusal or other non-Stage4 tasks
            final_keep = True

    else:
        final_keep = False
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, Any
from collections import Counter
from tqdm import tqdm


def load_stage4_map(path: Path) -> Dict[str, Dict[str, Any]]:
    """Load a Stage 4 jsonl into a mapping: qid -> record."""
    qid2rec: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return qid2rec

    with path.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Loading Stage 4 from {path.name}"):
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except Exception:
                continue
            qid = rec.get("qid")
            if not qid:
                continue
            qid2rec[qid] = rec
    return qid2rec


def build_qid_meta(results_path: Path) -> Dict[str, Dict[str, Any]]:
    """
    Scan the QCA results jsonl to build:

        qid_meta[qid] = {
            "task": str,
            "source": str,
            "judge_kept": bool,
            "highlights_kept": bool,
        }

    judge_kept is True if ANY record for that qid has:
        stage == "judge" and status == "kept"

    highlights_kept is True if ANY record has:
        stage == "highlights" and status == "kept"
    """
    meta: Dict[str, Dict[str, Any]] = {}

    with results_path.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Scanning QCA results for meta"):
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except Exception:
                continue

            qid = rec.get("qid")
            if not qid:
                continue

            task = (rec.get("task") or rec.get("question_type") or "").lower()
            source = (rec.get("source") or "").lower()
            stage = (rec.get("stage") or "").lower()
            status = (str(rec.get("status")) or "").lower()

            m = meta.setdefault(
                qid,
                {
                    "task": task,
                    "source": source,
                    "judge_kept": False,
                    "highlights_kept": False,
                },
            )

            if task and not m["task"]:
                m["task"] = task
            if source and not m["source"]:
                m["source"] = source

            if stage == "judge" and status == "kept":
                m["judge_kept"] = True
            if stage == "highlights" and status == "kept":
                m["highlights_kept"] = True

    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qca_results_in", required=True,
                    help="Input QCA results jsonl (before Stage 4 integration)")
    ap.add_argument("--factual_stage4", required=True,
                    help="Stage 4 factual jsonl")
    ap.add_argument("--multihop_stage4", required=True,
                    help="Stage 4 multihop jsonl")
    ap.add_argument("--qca_results_out", required=True,
                    help="Output QCA results jsonl (after Stage 4 integration)")
    ap.add_argument("--qca_data_jsonl", required=False,
                    help="Optional QCA DATA jsonl; if provided, only QIDs present here are considered")
    ap.add_argument("--out_meta_txt", required=True,
                    help="Output 3-column meta TXT (qid<TAB>scenario<TAB>relevance) for final_keep==True")
    args = ap.parse_args()
    
    dataset_qids = None
    if args.qca_data_jsonl:
        dataset_qids = set()
        with Path(args.qca_data_jsonl).open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                q = rec.get("qid")
                if q:
                    dataset_qids.add(q)
        print(f"[info] Loaded {len(dataset_qids)} QIDs from QCA dataset jsonl")

    results_in_path = Path(args.qca_results_in)
    factual_stage4_path = Path(args.factual_stage4)
    multihop_stage4_path = Path(args.multihop_stage4)
    out_path = Path(args.qca_results_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_meta_path = Path(args.out_meta_txt)
    out_meta_path.parent.mkdir(parents=True, exist_ok=True)

    # 1) Build per-QID meta (incl. highlights_kept)
    qid_meta = build_qid_meta(results_in_path)
    
    if dataset_qids is not None:
        qid_meta = {qid: m for qid, m in qid_meta.items() if qid in dataset_qids}
        print(f"[info] qid_meta restricted to {len(qid_meta)} QIDs that are in QCA dataset")

    # 2) Load Stage 4 maps
    factual_s4 = load_stage4_map(factual_stage4_path)
    multihop_s4 = load_stage4_map(multihop_stage4_path)

    # 3) Decide final_keep per QID and collect stats
    qid_final: Dict[str, Dict[str, Any]] = {}
    total_counts = Counter()      # total QIDs per task
    final_counts = Counter()      # final-kept QIDs per task

    total_highlights = 0
    final_highlights = 0

    n_qids = 0
    n_qids_missing_stage4 = 0
    n_qids_stage4_bad = 0

    for qid, meta in qid_meta.items():
        n_qids += 1
        task = (meta.get("task") or "").lower()
        if not task:
            task = "unknown"
        source = (meta.get("source") or "").lower()
        judge_kept = bool(meta.get("judge_kept", False))
        highlights_kept = bool(meta.get("highlights_kept", False))

        is_highlights = (source == "highlights")

        if is_highlights:
            # Track highlights separately, do NOT add them to task-level totals
            total_highlights += 1
        else:
            total_counts[task] += 1

        final_keep = False
        s4 = None
        stage4_pass = None

        if is_highlights and highlights_kept:
            # KEEP ALL highlight QIDs that passed the highlights stage
            final_keep = True
            final_highlights += 1

        elif judge_kept:
            if task in ("factual", "multihop") and not is_highlights:
                # Non-highlight factual/multihop -> Stage 4 gating
                if task == "factual":
                    s4 = factual_s4.get(qid)
                else:
                    s4 = multihop_s4.get(qid)

                if s4 is None:
                    n_qids_missing_stage4 += 1
                    final_keep = False
                else:
                    quality = (s4.get("quality") or "").lower()
                    stage4_pass = (quality == "good")
                    if stage4_pass:
                        final_keep = True
                        final_counts[task] += 1
                    else:
                        final_keep = False
                        n_qids_stage4_bad += 1
            else:
                # Refusal or other non-Stage4 tasks
                final_keep = True
                final_counts[task] += 1
        else:
            final_keep = False

        qid_final[qid] = {
            "task": task,
            "source": source,
            "is_highlights": is_highlights,
            "final_keep": final_keep,
            "stage4": s4,
            "stage4_pass": stage4_pass,
        }

    # 4) Print QID-level summary
    print("=== QID-level summary ===")
    print(f"Total unique QIDs:                  {n_qids}")
    print(f"QIDs missing Stage4 (fact/mh):      {n_qids_missing_stage4}")
    print(f"QIDs with Stage4 bad quality:       {n_qids_stage4_bad}")
    print()
    print("Final-kept QIDs (by source/task):")
    print(f"  highlights (source): {final_highlights:6d} final-kept / {total_highlights:6d} total QIDs")
    for t in ["factual", "multihop", "refusal"]:
        tot = total_counts.get(t, 0)
        fin = final_counts.get(t, 0)
        print(f"  {t:10s}: {fin:6d} final-kept / {tot:6d} total QIDs")

    print("\nAll tasks (final-kept QIDs / total QIDs):")
    for t in sorted(total_counts.keys()):
        tot = total_counts[t]
        fin = final_counts.get(t, 0)
        label = t if t else "unknown"
        print(f"  {label:10s}: {fin:6d} / {tot:6d}")

    # 5) Second pass: annotate each line with final_keep + Stage 4 fields
    n_in_lines = 0
    n_out_lines = 0
    qid2meta = {}

    with results_in_path.open("r", encoding="utf-8") as fin, \
         out_path.open("w", encoding="utf-8") as fout:

        for line in tqdm(fin, desc="Annotating results with final_keep + Stage 4"):
            s = line.strip()
            if not s:
                continue
            n_in_lines += 1

            try:
                rec = json.loads(s)
            except Exception:
                continue

            qid = rec.get("qid")
            if not qid:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_out_lines += 1
                continue

            finfo = qid_final.get(qid)
            if finfo is None:
                rec["final_keep"] = False
            else:
                rec["final_keep"] = bool(finfo["final_keep"])
                task = finfo["task"]
                s4 = finfo["stage4"]
                stage4_pass = finfo["stage4_pass"]

                # Attach Stage 4 info when present (for factual/multihop non-highlights)
                if task in ("factual", "multihop") and s4 is not None:
                    rec["stage"] = "quality_filter"
                    if s4.get("quality") == "bad":
                        rec["status"] = "rejected"
                    rec["stage4_pass"] = bool(stage4_pass)
                    rec["stage4_issues"] = s4.get("issues")
                    rec["stage4_reason"] = s4.get("reason")
                    rec["stage4_raw_response"] = s4.get("raw_response")
                    
            if qid not in qid2meta:
                scenario = rec.get("scenario") or rec.get("task") or rec.get("question_type") or "NA"
                relevance = rec.get("relevance")
                if relevance is None:
                    relevance = rec.get("qfilter_relevance")
                if relevance is None:
                    relevance = "NA"
                qid2meta[qid] = (str(scenario), str(relevance))

            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_out_lines += 1

    print("\n[merge_stage4_into_results] line-level stats:")
    print(f"  input lines:   {n_in_lines}")
    print(f"  output lines:  {n_out_lines}")
    print(f"  wrote -> {out_path}")
    
    n_meta_written = 0
    n_meta_missing = 0

    with out_meta_path.open("w", encoding="utf-8") as f_meta:
        for qid, finfo in qid_final.items():
            if not finfo["final_keep"]:
                continue

            meta_fields = qid2meta.get(qid)
            if meta_fields is None:
                n_meta_missing += 1
                continue

            scenario, relevance = meta_fields
            if relevance == "":
                relevance = "NA"
            f_meta.write(f"{qid}\t{scenario}\t{relevance}\n")
            n_meta_written += 1

    print("\n[merge_stage4_into_results] meta TXT stats:")
    print(f"  final_keep==True QIDs: {sum(1 for v in qid_final.values() if v['final_keep'])}")
    print(f"  meta rows written:     {n_meta_written}")
    print(f"  QIDs missing meta:     {n_meta_missing}")
    print(f"  wrote -> {out_meta_path}")


if __name__ == "__main__":
    main()
