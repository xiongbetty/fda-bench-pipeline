#!/usr/bin/env python3
"""
Generate Q-C-A triplets from highlights.jsonl and question templates.
Outputs JSONL for portability and optionally PKL for faster reloading.
"""

import argparse
import json
import os
import re
import random
import pickle
from tqdm import tqdm


# Data Loading
def load_highlights(input_path):
    """Load highlight entries from a JSONL file."""
    if not os.path.exists(input_path):
        return []
    with open(input_path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_templates(template_path):
    """Load templates from JSON and normalize keys to lowercase."""
    with open(template_path, "r") as f:
        raw = json.load(f)
    return {k.lower(): v for k, v in raw.items()}

# Citation Helpers
def extract_citations(text):
    """Extract citation numbers from parentheses like (5), (7.2), (5, 6.1)."""
    pattern = r"\(\s*([\d\.]+(?:\s*,\s*[\d\.]+)*)\s*\)"
    matches = re.findall(pattern, text)
    citations = []
    for match in matches:
        parts = [ref.strip() for ref in match.split(",")]
        citations.extend(parts)
    return citations


def normalize_citations(citations):
    """Remove duplicates and sort citations by numeric order."""
    unique = set(citations)

    def key_fn(x):
        return [int(part) for part in x.split(".")]

    return sorted(unique, key=key_fn)


# Triplet Generation
def generate_triplets(highlights, templates, drug_name, set_id, max_q_per_section=None, verbose=False):
    """Generate Question-Context-Answer triplets from highlights + templates."""
    triplets = []
    for entry in highlights:
        section = entry["section_title"].lower().strip()
        context = entry.get("context", entry.get("text", "")).strip()

        citations = extract_citations(context)
        normalized_citations = normalize_citations(citations)

        # Remove citations from the answer text
        answer_clean = re.sub(
            r"\(\s*[\d\.]+(?:\s*,\s*[\d\.]+)*\s*\)", "", context
        ).strip()

        # Match template key
        matching_keys = [k for k in templates if k in section]
        if not matching_keys:
            if verbose:
                print(f"[-] No template found for section: {section}")
            continue

        questions = templates[matching_keys[0]]
        if max_q_per_section:
            questions = random.sample(questions, min(max_q_per_section, len(questions)))

        for q_template in questions:
            q = q_template.replace("{drug}", drug_name)
            triplets.append({
                "task": "factual",
                "source": "highlights",
                "set_id": set_id,
                "question": q,
                "answer": answer_clean,
                "references": entry["section_title"],
                "citations": normalized_citations,
                "drug_name": drug_name,
                "question_type": "factual",
                "context": ""
            })

    return triplets


# Saving
def save_triplets_jsonl(triplets, output_path):
    """Save triplets to a JSONL file."""
    with open(output_path, "w") as f:
        for triplet in triplets:
            json.dump(triplet, f)
            f.write("\n")


def save_triplets_pkl(triplets, output_path):
    """Save triplets to a PKL file."""
    with open(output_path, "wb") as f:
        pickle.dump(triplets, f)


def main():
    parser = argparse.ArgumentParser(description="Generate Q-C-A triplets from highlights JSONL")
    parser.add_argument("--input", required=True, help="Path to highlights.jsonl")
    parser.add_argument("--output_jsonl", required=True, help="Path to save triplets.jsonl")
    parser.add_argument("--template_file", required=True, help="Path to question_templates.json")
    parser.add_argument("--max_questions_per_section", type=int, default=None, help="Max questions per section")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--verbose", action="store_true", help="Print debug info")
    parser.add_argument("--save_pkl", action="store_true", help="Also save as PKL for faster loading")

    args = parser.parse_args()
    random.seed(args.seed)

    if args.verbose:
        print(f"[+] Loading highlights from {args.input}")
    highlights = load_highlights(args.input)
    
    if not highlights:
        raise SystemExit(f"No highlights found at {args.input}")
    
    drug_name = highlights[0].get("drug_name", "the drug")
    set_id = highlights[0].get("set_id", "")

    if args.verbose:
        print(f"[+] Loading templates from {args.template_file}")
    templates = load_templates(args.template_file)
 
    if args.verbose:
        print(f"[+] Generating triplets for {len(highlights)} sections")
    triplets = generate_triplets(
        highlights, templates, drug_name, set_id,
        args.max_questions_per_section, verbose=args.verbose
    )

    if args.verbose:
        print(f"[+] Saving {len(triplets)} triplets to {args.output_jsonl}")
    save_triplets_jsonl(triplets, args.output_jsonl)

    if args.save_pkl:
        pkl_path = os.path.splitext(args.output_jsonl)[0] + ".pkl"
        if args.verbose:
            print(f"[+] Saving PKL cache to {pkl_path}")
        save_triplets_pkl(triplets, pkl_path)

    print("Done.")


if __name__ == "__main__":
    main()
