#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <root_dir>"
  echo "Example: $0 /nlp/scr/xiongb/fda-data-hw/train"
  exit 1
fi

ROOT_DIR="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(dirname "$ROOT_DIR")"
SPLIT_NAME="$(basename "$ROOT_DIR")"

QCA_NAMES=(
  "sections_selfinst.qca.jsonl"
  "multihop_selfinst.qca.jsonl"
  "refusal_selfinst.qca.jsonl"
  "highlights.qca.jsonl"
)

MERGED_QCA="${BASE_DIR}/${SPLIT_NAME}_docqa.jsonl"
MANIFEST="${BASE_DIR}/MANIFEST_${SPLIT_NAME}_docqa.json"
FULL_MARKED_LABELS="${BASE_DIR}/full_marked_${SPLIT_NAME}_labels.jsonl"
INDEXED_QCA="${BASE_DIR}/${SPLIT_NAME}_docqa_indexed.jsonl"
ENRICHED_QCA="${BASE_DIR}/${SPLIT_NAME}_docqa_indexed_highlights.jsonl"

echo "======================================"
echo "Running pipeline for split: ${SPLIT_NAME}"
echo "Root dir: ${ROOT_DIR}"
echo "Base dir: ${BASE_DIR}"
echo "Scripts dir: ${SCRIPT_DIR}"
echo "======================================"

echo "[1/7] Merge QCA files"
python "${SCRIPT_DIR}/merge_triplets.py" \
  --root "${ROOT_DIR}" \
  --names "${QCA_NAMES[@]}" \
  --out_jsonl "${MERGED_QCA}" \
  --manifest "${MANIFEST}"

echo "[2/7] Add doc/chunk indices"
python "${SCRIPT_DIR}/add_doc_chunk_index.py" --root "${ROOT_DIR}"

echo "[3/7] Build marked full labels"
python "${SCRIPT_DIR}/build_full_label_marked.py" --root "${ROOT_DIR}"

echo "[4/7] Aggregate marked labels"
python "${SCRIPT_DIR}/aggregate_labels_marked.py" \
  --root "${ROOT_DIR}" \
  --out "${FULL_MARKED_LABELS}"

echo "[5/7] Align QCA to full-label indices"
python "${SCRIPT_DIR}/align_qca_to_full_idx.py" \
  --qca "${MERGED_QCA}" \
  --root_full "${ROOT_DIR}" \
  --out "${INDEXED_QCA}"

echo "[6/7] Enrich QCA with highlights"
python "${SCRIPT_DIR}/enrich_qca_highlights.py" \
  --qca "${INDEXED_QCA}" \
  --root_full "${ROOT_DIR}" \
  --out "${ENRICHED_QCA}"

echo "======================================"
echo "Done."
echo
echo "All outputs:"
echo "  Merged QCA:         ${MERGED_QCA}"
echo "  Manifest:           ${MANIFEST}"
echo "  Indexed QCA:        ${INDEXED_QCA}"
echo
echo "======================================"
echo " KEY OUTPUTS FOR TRAINING "
echo "  Full marked labels: ${FULL_MARKED_LABELS}"
echo "  Enriched QCA:       ${ENRICHED_QCA}"
echo "======================================"