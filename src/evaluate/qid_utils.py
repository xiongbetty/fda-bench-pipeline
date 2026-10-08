# qid_utils.py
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
