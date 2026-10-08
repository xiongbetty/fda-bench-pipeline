#!/usr/bin/env python3
"""
Rule-based filters for Q/A items (factual, multihop, refusal).

Exports:
- eval_question_basic(...)         # question-level (drug mention, length, BE relevance)
- eval_question_multihop_extra(...)# + concatenation check for multihop
- span_supported(answer, context, min_overlap=0.12)
- uses_both_sections(answer, ctx_a, ctx_b, min_overlap_each=0.10)
- eval_factual_full(...)           # question-level + span support (single-section)
- eval_multihop_full(...)          # question-level + concat + both-sections span support

All functions return (ok: bool, reasons: List[str]).
"""

from __future__ import annotations
import re
from collections import Counter
from typing import Dict, List, Tuple

# -------------------- Config --------------------

BE_KEYWORDS = [
    r"\bcmax\b", r"\bauc\b", r"\btmax\b", r"\bbioavail", r"\bhalf[- ]?life\b", r"\bt1/2\b",
    r"\bfood effect\b", r"\bfed\b", r"\bfasted\b", r"\bwith food\b", r"\bwithout food\b",
    r"\bpharmacokinet", r"\bexposure\b", r"\babsorb", r"\bmetabol", r"\bexcret",
    r"\bdosage\b", r"\bdose\b", r"\bstrengths?\b", r"\bdosage forms?\b", r"\bformulation\b",
    r"\bcontraindicat", r"\bwarnings?\b", r"\bprecautions?\b", r"\badverse reactions?\b",
    r"\bdrug[- ]?interactions?\b", r"\bcyp\b", r"\bp[- ]?gp\b",
    r"\bhepatic impairment\b", r"\brenal impairment\b", r"\bpediatric\b", r"\bgeriatric\b",
    r"\bpregnan", r"\blactation\b"
]

CONCAT_PATTERNS = [
    r"\bwhat .* and .* \?$", r"\bwhich .* and .* \?$",
    r"\b(two|both) .* (conditions|reasons|facts)\b",
    r"\bas well as\b", r"\b & \b", r"/"
]

LOW_VALUE_TRIVIA = [r"who distributes", r"distributor", r"manufactur", r"address", r"telephone", r"barcode", r"lot"]

# -------------------- Utils --------------------

def _tok(s: str) -> List[str]:
    return re.findall(r"[a-z0-9\-]+", (s or "").lower())

def token_overlap(a: str, b: str) -> float:
    """Loose overlap: common tokens / min(lenA,lenB). Good for short factual answers."""
    A, B = Counter(_tok(a)), Counter(_tok(b))
    if not A or not B: return 0.0
    common = sum((A & B).values())
    denom = max(1, min(sum(A.values()), sum(B.values())))
    return common / denom

def _norm(s: str) -> str:
    return (s or "").strip()

def has_drug(question: str, drug_name: str, aliases: List[str] | None = None) -> bool:
    """Require exact token match for drug or alias in the question."""
    qs = (question or "").lower()
    cands = []
    dn = (drug_name or "").strip()
    if dn:
        cands.append(dn.lower())
        cands.append(dn.lower().split()[0])  # first token as a light alias
    if aliases:
        cands.extend([a.lower().strip() for a in aliases if a])
    return any(c and re.search(rf"\b{re.escape(c)}\b", qs) for c in cands)

def be_relevant(question: str) -> bool:
    ql = (question or "").lower()
    if any(re.search(p, ql) for p in LOW_VALUE_TRIVIA):
        return False
    return any(re.search(p, ql) for p in BE_KEYWORDS)

def not_concat(question: str) -> bool:
    ql = (question or "").lower()
    return not any(re.search(p, ql) for p in CONCAT_PATTERNS)

def length_ok(q: str, a: str, qmin=8, qmax=180, amin=5, amax=600) -> Tuple[bool, str]:
    if not q or not a: return False, "empty_q_or_a"
    if len(q) < qmin:  return False, "q_too_short"
    if len(q) > qmax:  return False, "q_too_long"
    if len(a) < amin:  return False, "a_too_short"
    if len(a) > amax:  return False, "a_too_long"
    return True, "ok"

# -------------------- Core checks --------------------

def span_supported(answer: str, context: str, min_overlap: float = 0.12) -> bool:
    return token_overlap(answer, context) >= min_overlap

def uses_both_sections(answer: str, ctx_a: str, ctx_b: str, min_overlap_each: float = 0.10) -> Tuple[bool, str]:
    """Answer must have token overlap with each section above threshold."""
    ok_a = span_supported(answer, ctx_a, min_overlap_each)
    ok_b = span_supported(answer, ctx_b, min_overlap_each)
    if ok_a and ok_b: return True, "ok"
    if ok_a and not ok_b: return False, "missing_span_B"
    if ok_b and not ok_a: return False, "missing_span_A"
    return False, "missing_span_A_and_B"

# -------------------- Public evaluators --------------------

def eval_question_basic(item: Dict, drug_name: str, aliases: List[str] | None = None,
                        qlen=(8,180), alen=(5,600)) -> Tuple[bool, List[str]]:
    """Question-level filters for both factual and multihop."""
    q = _norm(item.get("question"))
    a = _norm(item.get("answer"))
    reasons: List[str] = []
    ok, why = length_ok(q, a, qlen[0], qlen[1], alen[0], alen[1])
    if not ok: reasons.append(why)
    if not has_drug(q, drug_name, aliases): reasons.append("no_drug_in_q")
    # if not be_relevant(q): reasons.append("q_not_be_relevant")
    return (len(reasons) == 0), reasons

def eval_question_multihop_extra(question: str) -> Tuple[bool, List[str]]:
    """Extra multihop question checks: no concatenation-like phrasing."""
    reasons: List[str] = []
    if not not_concat(question): reasons.append("concat_like_q")
    return (len(reasons) == 0), reasons

def eval_factual_full(item: Dict, context: str, drug_name: str, aliases: List[str] | None = None,
                      qlen=(8,180), alen=(5,600), min_overlap=0.10) -> Tuple[bool, List[str]]:
    """Single-section factual: question-level + span support vs. context."""
    ok_q, reasons = eval_question_basic(item, drug_name, aliases, qlen, alen)
    if not ok_q: return False, reasons
    if not span_supported(_norm(item.get("answer")), context, min_overlap):
        reasons.append(f"ans_not_supported<{min_overlap:.2f}>")
        return False, reasons
    return True, []

def eval_multihop_full(item: Dict, ctx_a: str, ctx_b: str, drug_name: str, aliases: List[str] | None = None,
                       qlen=(8,180), alen=(5,600), min_overlap_each=0.10) -> Tuple[bool, List[str]]:
    """Two-section multihop: question-level + no-concat + support in A & B."""
    q = _norm(item.get("question"))
    a = _norm(item.get("answer"))
    ok_q, reasons = eval_question_basic(item, drug_name, aliases, qlen, alen)
    if not ok_q: return False, reasons
    ok_extra, extra_reasons = eval_question_multihop_extra(q)
    if not ok_extra: reasons.extend(extra_reasons); return False, reasons
    ok_both, why_both = uses_both_sections(a, ctx_a, ctx_b, min_overlap_each)
    if not ok_both: reasons.append(why_both); return False, reasons
    return True, []
