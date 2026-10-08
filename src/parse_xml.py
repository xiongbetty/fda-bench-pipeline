#!/usr/bin/env python3
"""
parse_xml.py — SPL XML → JSONL

Usage (run from project root):
  python src/parse_xml.py \
    --xml data/dff10e66/raw/73b05aef-df1b-4b6c-8409-021f697deae1.xml \
    --out data/dff10e66/full.jsonl \
    --highlights-out data/dff10e66/highlights.jsonl

Notes:
- Functionality mirrors your working version (lxml, section/paragraph handling, cleaning, etc.).
- Only change is I/O: we now write to explicit paths you provide (consistent with fetch_spl.py).
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

from lxml import etree

# Project root & logs (same behavior as your version)
ROOT_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = ROOT_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
HIGHLIGHT_LOG = LOGS_DIR / "missing_highlights.txt"

# XML namespace
NS = {"hl7": "urn:hl7-org:v3"}

def parse_args():
    ap = argparse.ArgumentParser(description="Parse FDA SPL XML into JSONL files.")
    ap.add_argument("--xml", required=True, help="Path to input SPL XML")
    ap.add_argument("--out", required=True, help="Path to write full.jsonl")
    ap.add_argument("--highlights-out", help="Path to write highlights.jsonl (optional)")
    return ap.parse_args()

def main():
    args = parse_args()
    xml_path = Path(args.xml)
    out_full = Path(args.out)
    out_highlights = Path(args.highlights_out) if args.highlights_out else None

    if not xml_path.exists():
        print(f"[parse_xml] XML not found: {xml_path}", file=sys.stderr)
        sys.exit(2)

    tree = etree.parse(str(xml_path))
    root = tree.getroot()

    drug_name = extract_drug_name(root)
    set_id = extract_set_id(root)

    # Full prescribing info chunks
    full_output = parse_spl_cleaned(root, drug_name, set_id)

    # Highlights summaries (may be None if not present)
    highlight_output = extract_all_highlights_cleaned(root, drug_name, set_id)

    # Ensure output dirs exist
    out_full.parent.mkdir(parents=True, exist_ok=True)
    if out_highlights:
        out_highlights.parent.mkdir(parents=True, exist_ok=True)

    # Write full.jsonl
    with out_full.open("w", encoding="utf-8") as f:
        for record in full_output:
            json.dump(record, f, ensure_ascii=False)
            f.write("\n")
    print(f"[parse_xml] Wrote {out_full}")

    # Write highlights.jsonl or clean up/log if absent
    if out_highlights:
        if highlight_output:
            with out_highlights.open("w", encoding="utf-8") as f:
                for record in highlight_output:
                    json.dump(record, f, ensure_ascii=False)
                    f.write("\n")
            print(f"[parse_xml] Wrote {out_highlights}")
        else:
            # Remove stale file if it exists, and log the miss
            if out_highlights.exists():
                out_highlights.unlink()
            with HIGHLIGHT_LOG.open("a", encoding="utf-8") as log:
                log.write(f"{drug_name}\n")
            print(f"[parse_xml] No highlights found for {drug_name}. Logged → {HIGHLIGHT_LOG}")

def parse_spl_cleaned(root, drug_name, set_id):
    parsed_data = []
    chunk_counter = {}
    section_state = {"title": None, "label": None, "code": None}

    for section in root.xpath(".//hl7:section", namespaces=NS):
        section_title, section_label, section_code = extract_section_info(section, section_state)

        section_key = section_label
        chunk_counter.setdefault(section_key, 0)

        text_el = section.find("hl7:text", namespaces=NS)
        if text_el is None:
            continue

        current_chunk = []
        header_buffer = None

        for el in text_el.iter():
            tag = etree.QName(el).localname

            # Paragraphs
            if tag == "paragraph":
                para_text = "".join(el.itertext()).strip()
                if not para_text:
                    continue

                if is_header_like(para_text):
                    # Flush current chunk before new heading
                    if current_chunk:
                        chunk_text = clean_text("\n".join(current_chunk))
                        if header_buffer:
                            chunk_text = header_buffer + "\n" + chunk_text
                            header_buffer = None

                        parsed_data.append(
                            make_chunk(
                                drug_name,
                                set_id,
                                section_title,
                                section_label,
                                section_code,
                                chunk_counter[section_key],
                                chunk_text,
                            )
                        )
                        chunk_counter[section_key] += 1
                        current_chunk = []

                    # Buffer the heading for next chunk
                    header_buffer = para_text
                else:
                    current_chunk.append(para_text)

            elif tag == "item":
                item_text = build_clean_item(el)
                if item_text:
                    current_chunk.append(item_text)

            elif tag == "content":
                # Detect bold/underline subheadings embedded in paragraph
                style = el.attrib.get("styleCode", "")
                if style in ["bold", "underline", "bold underline"]:
                    bold_text = el.text.strip() if el.text else ""
                    if bold_text and not current_chunk and not header_buffer:
                        header_buffer = bold_text

        if current_chunk:
            chunk_text = clean_text("\n".join(current_chunk))
            if header_buffer:
                chunk_text = header_buffer + "\n" + chunk_text
            parsed_data.append(
                make_chunk(
                    drug_name,
                    set_id,
                    section_title,
                    section_label,
                    section_code,
                    chunk_counter[section_key],
                    chunk_text,
                )
            )
            chunk_counter[section_key] += 1

    return parsed_data

def extract_all_highlights_cleaned(root, drug_name, set_id):
    highlight_data = []
    chunk_index = 0
    found_any = False

    for section in root.xpath(".//hl7:section", namespaces=NS):
        title_el = section.find("hl7:title", namespaces=NS)
        section_title = "".join(title_el.itertext()).strip() if title_el is not None else "Unknown Section"

        code_el = section.find("hl7:code", namespaces=NS)
        section_code = code_el.get("code") if code_el is not None else "unknown"

        highlight_texts = section.xpath(".//hl7:excerpt/hl7:highlight/hl7:text", namespaces=NS)
        if not highlight_texts:
            continue

        found_any = True
        for highlight in highlight_texts:
            paragraphs = []
            for el in highlight.iter():
                tag = etree.QName(el).localname
                if tag == "paragraph":
                    para_text = "".join(el.itertext()).strip()
                    if para_text:
                        paragraphs.append(clean_text(para_text))
                elif tag == "item":
                    item_text = build_clean_item(el)
                    if item_text:
                        paragraphs.append(item_text)

            full_text = "\n".join(paragraphs).strip()
            if full_text:
                highlight_data.append(
                    {
                        "drug_name": drug_name,
                        "set_id": set_id,
                        "section_title": section_title,
                        "section_label": "HPI",
                        "section_code": section_code,
                        "chunk_index": chunk_index,
                        "text": full_text,
                    }
                )
                chunk_index += 1

    return highlight_data if found_any else None

# Helpers
def extract_drug_name(root):
    return (
        root.findtext(".//hl7:manufacturedProduct/hl7:name", namespaces=NS, default="unknown").strip()
    )

def extract_set_id(root):
    set_id_el = root.find(".//hl7:setId", namespaces=NS)
    return set_id_el.get("root") if set_id_el is not None else "unknown"

def extract_section_info(section, state):
    raw_title = section.findtext("hl7:title", namespaces=NS, default="").strip()

    # Structured <content> inside <title>
    content_el = section.find("hl7:title/hl7:content", namespaces=NS)
    if content_el is not None and content_el.attrib.get("styleCode") in {"bold", "emphasis"}:
        if content_el.text:
            raw_title = content_el.text.strip()

    title_is_valid = raw_title and not raw_title.lower().startswith("unclassified")
    section_title = raw_title if title_is_valid else state["title"] or "untitled"

    code_el = section.find("hl7:code", namespaces=NS)
    section_code = code_el.get("code") if code_el is not None else (state["code"] or "unknown")

    match = re.match(r"^(\d+(\.\d+)*)(\s|:)", raw_title)
    section_label = match.group(1) if match else state["label"]

    if title_is_valid:
        state["title"] = section_title
        state["label"] = section_label
        state["code"] = section_code

    return section_title, section_label, section_code

def is_header_like(text):
    return (
        len(text.split()) <= 6
        and not text.endswith((".", ":"))
        and ":" not in text
        and not text.lower().startswith("see ")
    )

def clean_text(text):
    # Remove inline reference patterns like [see (5.1)]
    text = re.sub(r"\[\s*see.*?\n?.*?\]", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"\[\s*\]?", "", text)
    text = re.sub(r"\(\s*see[^)]*\)", "", text, flags=re.IGNORECASE)

    # Collapse soft line breaks (within sentences)
    text = re.sub(r"(?<=[a-z0-9,;])\n(?=[a-z0-9(])", " ", text)

    # Strip excessive internal whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Normalize multiple newlines
    text = re.sub(r"\n{2,}", "\n", text)

    # Trim each line & remove empties
    text = "\n".join([line.strip() for line in text.splitlines() if line.strip()])

    return text.strip()

def build_clean_item(el):
    parts = []

    def strip_bullets_and_artifacts(t):
        if not t:
            return ""
        t = t.replace("\u2022", "")  # •
        t = t.replace("\u25E6", "")  # ◦
        t = t.replace("\u25CB", "")  # ○
        t = t.lstrip("-*o•◦○•").strip()
        t = re.sub(r"^(o\s+)?\d+(\.\d+)*\s*\)", "", t).strip()
        return t

    if el.text:
        parts.append(strip_bullets_and_artifacts(el.text))

    for child in el:
        if "italics" in child.attrib.get("styleCode", ""):
            continue
        if child.text:
            parts.append(strip_bullets_and_artifacts(child.text))
        if child.tail:
            parts.append(strip_bullets_and_artifacts(child.tail))

    full_text = " ".join(parts).strip()
    full_text = clean_text(full_text)
    return f"- {full_text}" if full_text else None

def make_chunk(drug_name, set_id, title, label, code, index, text):
    return {
        "drug_name": drug_name,
        "set_id": set_id,
        "section_label": label,
        "section_code": code,
        "section_title": title,
        "chunk_index": index,
        "text": text,
    }

if __name__ == "__main__":
    main()
