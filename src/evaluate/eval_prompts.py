import re
import json

def build_eval_prompt(question: str, context: str, answer: str) -> str:
    prompt = f"""
You are an expert fact-checker evaluating the correctness of an answer.

Your task:
Determine whether the given ANSWER correctly answers the QUESTION based **only** on the information in the CONTEXT.
Ignore any external knowledge. Only rely on the CONTEXT for verification.

Follow these steps internally (do not include your reasoning in the output):
1. Read the QUESTION carefully.
2. Locate relevant parts of the CONTEXT that relate to the QUESTION.
3. Compare the ANSWER to those parts of the CONTEXT.
4. Decide if the ANSWER is fully supported (True) or not supported (False).
5. If the ANSWER is True, extract the exact sentence(s) from the CONTEXT that directly support it.
6. If False, set supporting_evidence to an empty string.

Then, output strictly in the following JSON format with no additional text or explanation:
{{
"is_correct": True or False,
"supporting_evidence": "string"
}}

QUESTION:
{question}

CONTEXT:
{context}

ANSWER:
{answer}
        """
    return prompt.strip()

def build_refusal_eval_prompt(question: str, context: str, answer: str) -> str:
        prompt = f"""
You are an expert fact-checker evaluating whether a refusal-style answer is appropriate.

Your task:
Determine whether the provided ANSWER (which indicates "no answer available") 
is correct based **only** on the information in the CONTEXT.
Ignore any external knowledge.

Follow these steps internally (do not include your reasoning in the output):
1. Read the QUESTION carefully.
2. Check if the CONTEXT contains any information that directly answers the QUESTION.
3. If the CONTEXT does not contain any answer, then the refusal ("not found") is correct (True).
4. If the CONTEXT actually contains an answer, then the refusal is incorrect (False).
5. If incorrect, extract the exact sentence(s) from the CONTEXT that show the answer.
6. If correct, leave supporting_evidence as an empty string.

Then, output strictly in the following JSON format with no additional text or explanation:
{{
"is_correct": True or False,
"supporting_evidence": "string"
}}

QUESTION:
{question}

CONTEXT:
{context}

ANSWER:
{answer}
        """
        return prompt.strip()
    
def build_multihop_eval_prompt(question: str, context_a: str, context_b: str, answer: str) -> str:
    prompt = f"""
You are an expert fact-checker evaluating a multi-hop QA item that provides TWO separate context snippets (A and B).

Your task:
Decide whether the QUESTION and ANSWER are (i) supported by BOTH sections and (ii) truly requires BOTH sections (neither A nor B alone is sufficient). Use ONLY the provided contexts.

Follow these steps internally (do not include your reasoning in the output):
1) Read the QUESTION carefully.
2) Examine CONTEXT A and decide if it contains evidence supporting the ANSWER and relevant to the QUESTION.
3) Examine CONTEXT B and decide if it contains evidence supporting the ANSWER and relevant to the QUESTION.
4) Decide whether BOTH sections are needed to answer the QUESTION (i.e., one section alone is insufficient or incomplete).
5) If supported_by_A or supported_by_B is True, extract the minimal supporting sentence(s) from that section.
6) If any field would be False, leave its evidence string empty.

Then, output strictly in the following JSON with no additional text:
{{
  "supported_by_A": true or false,
  "supported_by_B": true or false,
  "needs_both": true or false,
  "is_correct": true or false,
  "evidence_A": "string",
  "evidence_B": "string"
}}

Decision policy:
- supported_by_A: True if A alone contains text that supports the QUESTION and ANSWER (fully or partially).
- supported_by_B: True if B alone contains text that supports the QUESTION and ANSWER (fully or partially).
- needs_both: True only if BOTH sections are needed for a correct, complete answer (i.e., neither A nor B alone is sufficient).
- is_correct: True only if supported_by_A AND supported_by_B AND needs_both are all True.

QUESTION:
{question}

CONTEXT A:
{context_a}

CONTEXT B:
{context_b}

ANSWER:
{answer}
    """
    return prompt.strip()

def parse_eval_output_full(llm_output: str) -> dict:
    """
    Returns {"is_correct": bool, "supporting_evidence": str}
    Robust to non-strict JSON via regex fallbacks.
    """
    try:
        obj = json.loads(llm_output)
        return {
            "is_correct": bool(obj.get("is_correct", False)),
            "supporting_evidence": (obj.get("supporting_evidence") or "").strip(),
        }
    except Exception:
        # Fallbacks
        m_bool = re.search(r'\b(True|False)\b', llm_output, re.IGNORECASE)
        m_evid = re.search(r'"supporting_evidence"\s*:\s*"([^"]*)"', llm_output, re.DOTALL)
        return {
            "is_correct": (m_bool.group(1).lower() == "true") if m_bool else False,
            "supporting_evidence": (m_evid.group(1).strip() if m_evid else ""),
        }

def parse_multihop_eval_output(llm_output: str) -> dict:
    """
    Parses the LLM's JSON for multi-hop judging.
    Returns a dict with keys:
      supported_by_A, supported_by_B, needs_both, is_correct, evidence_A, evidence_B
    Falls back to regex extraction if raw JSON isn't clean.
    """
    # Try strict JSON first
    try:
        obj = json.loads(llm_output)
    except Exception:
        # Fallback: extract booleans and strings via regex
        def _grab_bool(name):
            m = re.search(rf'"{name}"\s*:\s*(true|false)', llm_output, re.IGNORECASE)
            return (m.group(1).lower() == "true") if m else None
        def _grab_str(name):
            m = re.search(rf'"{name}"\s*:\s*"([^"]*)"', llm_output, re.DOTALL)
            return m.group(1) if m else ""

        obj = {
            "supported_by_A": _grab_bool("supported_by_A"),
            "supported_by_B": _grab_bool("supported_by_B"),
            "needs_both":     _grab_bool("needs_both"),
            "is_correct":     _grab_bool("is_correct"),
            "evidence_A":     _grab_str("evidence_A"),
            "evidence_B":     _grab_str("evidence_B"),
        }

    # Normalize and default missing fields
    def _b(x): 
        return bool(x) if isinstance(x, bool) else False
    return {
        "supported_by_A": _b(obj.get("supported_by_A")),
        "supported_by_B": _b(obj.get("supported_by_B")),
        "needs_both":     _b(obj.get("needs_both")),
        "is_correct":     _b(obj.get("is_correct")),
        "evidence_A":     (obj.get("evidence_A") or "").strip(),
        "evidence_B":     (obj.get("evidence_B") or "").strip(),
    }

def multihop_is_correct(parsed: dict) -> bool:
    """
    Convenience boolean: require both sections supported AND both required.
    """
    return parsed.get("supported_by_A") and parsed.get("supported_by_B") and parsed.get("needs_both")