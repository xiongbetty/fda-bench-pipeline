#!/usr/bin/env bash
# Process a single SPL by setid. Auto-derives drug_name & drug_id from XML.
# Usage:
#   ./run_pipeline_auto.sh --setid <UUID> \
#       [--templates assets/question_templates.json] \
#       [--maxq 3] \
#       [--outdir data]
set -euo pipefail

# ---------------- args ----------------
SETID=""
TEMPLATES="assets/question_templates.json"
MAXQ=3
OUTDIR="data"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --setid) SETID="$2"; shift 2 ;;
    --templates) TEMPLATES="$2"; shift 2 ;;
    --maxq) MAXQ="$2"; shift 2 ;;
    --outdir) OUTDIR="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 --setid <UUID> [--templates <path>] [--maxq <int>] [--outdir <dir>]"
      exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$SETID" ]]; then
  echo "ERROR: --setid is required" >&2
  exit 2
fi

ROOT="$(pwd)"
TMP_DIR="${OUTDIR}/tmp_${SETID}"   # temp lives inside outdir to keep things self-contained
RAW_DIR="$TMP_DIR/raw"
OUT_FULL="$TMP_DIR/full.jsonl"
OUT_HI="$TMP_DIR/highlights.jsonl"

echo "[auto] SETID = $SETID"
echo "[auto] OUTDIR = $OUTDIR"
echo "[auto] TEMP  = $TMP_DIR"
mkdir -p "$RAW_DIR" "$OUTDIR"

# 1) Fetch SPL ZIP → XML
echo "[auto] 1) Fetching SPL…"
python src/fetch_spl.py --setid "$SETID" --out "$RAW_DIR"

XML_FILE=$(ls "$RAW_DIR"/*.xml 2>/dev/null | head -n 1 || true)
if [[ -z "${XML_FILE}" ]]; then
  echo "[auto] ERROR: No XML found in $RAW_DIR" >&2
  exit 3
fi
echo "[auto] Using XML: $XML_FILE"

# 2) Parse XML → JSONLs (to TEMP first)
echo "[auto] 2) Parsing XML → JSONLs…"
python src/parse_xml.py \
  --xml "$XML_FILE" \
  --out "$OUT_FULL" \
  --highlights-out "$OUT_HI"

if [[ ! -s "$OUT_FULL" ]]; then
  echo "[auto] ERROR: full.jsonl not written" >&2
  exit 4
fi

# 3) Derive drug_name from XML (robust) and folder-safe drug_id
echo "[auto] 3) Deriving drug metadata…"
export XML_FILE SETID
readarray -t META < <(python - <<'PY'
import os, re
from lxml import etree

xml_path = os.environ.get("XML_FILE", "")
setid = os.environ.get("SETID", "")
drug_name = "unknown"

try:
    if xml_path and os.path.exists(xml_path):
        root = etree.parse(xml_path).getroot()
        ns = {'hl7': 'urn:hl7-org:v3'}
        # Try a few reasonable name fields
        dn = (root.findtext('.//hl7:manufacturedProduct/hl7:name', namespaces=ns, default="")
              or root.findtext('.//hl7:asEntityWithGeneric/hl7:genericName', namespaces=ns, default="")
              or "")
        if dn and dn.strip():
            drug_name = dn.strip()
except Exception:
    pass

drug_id = re.sub(r'[^a-z0-9]+','_', drug_name.lower())
drug_id = re.sub(r'_+','_', drug_id).strip('_')
if not drug_id:
    drug_id = (setid.split('-')[0] if setid else "drug")

print(drug_name)  # line 1
print(drug_id)    # line 2
PY
) || true

DRUG_NAME="${META[0]:-unknown}"
DRUG_ID="${META[1]:-drug}"
echo "[auto] drug_name = $DRUG_NAME"
echo "[auto] drug_id   = $DRUG_ID"

# 4) Move outputs into final location under OUTDIR/<drug_id>/
FINAL_DIR="${OUTDIR}/${DRUG_ID}"
mkdir -p "$FINAL_DIR" "$FINAL_DIR/raw"

mv -f "$OUT_FULL" "$FINAL_DIR/full.jsonl"
if [[ -s "$OUT_HI" ]]; then
  mv -f "$OUT_HI" "$FINAL_DIR/highlights.jsonl"
fi
# keep raw XML alongside
mv -f "$RAW_DIR"/* "$FINAL_DIR/raw/" 2>/dev/null || true
rmdir "$RAW_DIR" 2>/dev/null || true
rmdir "$TMP_DIR" 2>/dev/null || true

# 5) Highlights Q/A are generated later by run_inst.sh (highlights.qca.jsonl)

# 6) Write a small MANIFEST.json with counts (helps verification)
echo "[auto] 5) Writing MANIFEST.json…"
export FINAL_DIR DRUG_NAME DRUG_ID SETID
python - <<'PY'
import json, os, pathlib

final_dir = pathlib.Path(os.environ["FINAL_DIR"])
drug_name = os.environ.get("DRUG_NAME","unknown")
drug_id   = os.environ.get("DRUG_ID","drug")
setid     = os.environ.get("SETID","")

def count_lines(p):
    try:
        with open(p, "r", encoding="utf-8") as f:
            return sum(1 for _ in f)
    except Exception:
        return 0

full_p = final_dir / "full.jsonl"
hi_p   = final_dir / "highlights.jsonl"
tri_p  = final_dir / "triplets.jsonl"

manifest = {
    "drug_id": drug_id,
    "drug_name": drug_name,
    "setid": setid,
    "paths": {
        "full": str(full_p),
        "highlights": str(hi_p),
        "triplets": str(tri_p),
        "raw_dir": str(final_dir / "raw")
    },
    "counts": {
        "full_lines": count_lines(full_p),
        "highlights_lines": count_lines(hi_p),
        "triplets_lines": count_lines(tri_p),
    }
}
out = final_dir / "MANIFEST.json"
out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"[manifest] -> {out}")
PY

echo "[auto] Done. Outputs in $FINAL_DIR:"
ls -1 "$FINAL_DIR" | sed 's/^/ - /'
