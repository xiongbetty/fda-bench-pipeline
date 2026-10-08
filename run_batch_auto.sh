#!/usr/bin/env bash
# Realize splits by trying candidate SETIDs (newest->older) per group/moiety,
# with options to require highlights, allow fallback, prefer NDA, and take N per key.
#
# Usage:
#   ./realize_splits.sh <candidates.tsv> <outdir> \
#       [--require-highlights] [--allow-no-highlights-fallback] \
#       [--take-per-key N] [--prefer-nda --meta <metadata.csv>]
#
# Example:
#   # Train/dev: want items with Highlights; if none, allow fallback; take up to 3 per moiety
#   ./realize_splits.sh bench_fda/splits/train_candidates.tsv outputs \
#       --require-highlights --allow-no-highlights-fallback --take-per-key 3
#
#   # Test: prefer NDA; only 1 per moiety; Highlights not required
#   ./realize_splits.sh bench_fda/splits/test_candidates.tsv outputs \
#       --prefer-nda --meta nda_anda_metadata.csv --take-per-key 1

set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <candidates.tsv> <outdir> [flags]" >&2
  exit 2
fi

CAND_TSV="$1"; shift
OUTDIR="$1"; shift

REQUIRE_HI=false
ALLOW_NO_HI_FALLBACK=false
TAKE_PER_KEY=1
PREFER_NDA=false
META_PATH=""

# ---- parse flags ----
while [[ $# -gt 0 ]]; do
  case "$1" in
    --require-highlights) REQUIRE_HI=true; shift ;;
    --allow-no-highlights-fallback) ALLOW_NO_HI_FALLBACK=true; shift ;;
    --take-per-key) TAKE_PER_KEY="${2:-1}"; shift 2 ;;
    --prefer-nda) PREFER_NDA=true; shift ;;
    --meta) META_PATH="${2:-}"; shift 2 ;;
    -h|--help)
      sed -n '1,50p' "$0"
      exit 0 ;;
    *)
      echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUTDIR/realize_logs"

FINAL_LIST="${OUTDIR}/$(basename "${CAND_TSV%_candidates.tsv}")_final_setids.txt"
: > "$FINAL_LIST"

echo "[realize] candidates: $CAND_TSV"
echo "[realize] outdir:     $OUTDIR"
echo "[realize] require_highlights:        $REQUIRE_HI"
echo "[realize] allow_no_highlights_fallback: $ALLOW_NO_HI_FALLBACK"
echo "[realize] take_per_key:              $TAKE_PER_KEY"
echo "[realize] prefer_nda:                $PREFER_NDA"
[[ -n "$META_PATH" ]] && echo "[realize] meta:                       $META_PATH"
echo

# Build a quick lookup: SETID -> Marketing Category (only if prefer-nda + meta provided)
declare -A CAT
if $PREFER_NDA && [[ -n "$META_PATH" ]]; then
  # Expect header row; tolerant to column naming variants
  python - "$META_PATH" <<'PY' | sed 's/\r$//' > "$OUTDIR/realize_logs/_category.tsv"
import sys, csv
meta = sys.argv[1]
# try to resolve columns approximately
with open(meta, newline='', encoding='utf-8') as f:
    r = csv.DictReader(f)
    # candidate headers
    setid_keys = [k for k in r.fieldnames if k and k.lower().replace(" ", "") in ("setid","set id","set_id")]
    cat_keys   = [k for k in r.fieldnames if k and k.lower().startswith("marketing")]
    if not setid_keys or not cat_keys:
        # print nothing; script will continue without prefer-nda reordering
        sys.exit(0)
    s_col, c_col = setid_keys[0], cat_keys[0]
    for row in r:
        s = (row.get(s_col, "") or "").strip()
        c = (row.get(c_col, "") or "").strip()
        if s:
            print(f"{s}\t{c}")
PY
  while IFS=$'\t' read -r sid cat; do
    [[ -z "$sid" ]] && continue
    CAT["$sid"]="$cat"
  done < "$OUTDIR/realize_logs/_category.tsv"
fi

# Read header of candidates TSV
header=$(head -n1 "$CAND_TSV")
IFS=$'\t' read -r -a cols <<<"$header"
idx_group=-1; idx_primary=-1; idx_cands=-1
for i in "${!cols[@]}"; do
  col="${cols[$i]}"
  [[ "$col" == "group_key" ]] && idx_group=$i
  [[ "$col" == "primary_setid" ]] && idx_primary=$i
  [[ "$col" == "candidate_setids" ]] && idx_cands=$i
done
if [[ $idx_group -lt 0 || $idx_primary -lt 0 || $idx_cands -lt 0 ]]; then
  echo "Bad header in $CAND_TSV (need group_key, primary_setid, candidate_setids)" >&2
  exit 2
fi

# Helper: get highlights_lines from a manifest
get_hi_lines () {
  local manifest="$1"
  python - <<'PY' 2>/dev/null
import os, json, sys
m = sys.argv[1]
try:
  with open(m, 'r', encoding='utf-8') as f:
    d = json.load(f)
  print(int(d.get('counts',{}).get('highlights_lines',0)))
except Exception:
  print(0)
PY
}

# Iterate over groups (moieties)
tail -n +2 "$CAND_TSV" | while IFS=$'\t' read -r line; do
  IFS=$'\t' read -r -a f <<<"$line"
  GROUP="${f[$idx_group]}"
  PRIMARY="${f[$idx_primary]}"
  CANDS="${f[$idx_cands]}"
  [[ -z "$GROUP" ]] && continue

  # Build candidate list in order (primary first, then rest)
  IFS=',' read -r -a arr_raw <<<"$CANDS"
  # trim spaces
  arr=()
  for x in "${arr_raw[@]}"; do
    x="${x// /}"
    [[ -n "$x" ]] && arr+=("$x")
  done
  # ensure PRIMARY is first
  if [[ "${#arr[@]}" -eq 0 || "${arr[0]}" != "$PRIMARY" ]]; then
    arr=("$PRIMARY" "${arr[@]}")
  fi

  # If prefer-nda and categories available, reorder with NDA first
  if $PREFER_NDA && [[ -n "$META_PATH" ]]; then
    nda_list=(); other_list=()
    for sid in "${arr[@]}"; do
      cat="${CAT[$sid]:-}"
      if [[ "$cat" =~ NDA ]]; then
        nda_list+=("$sid")
      else
        other_list+=("$sid")
      fi
    done
    arr=("${nda_list[@]}" "${other_list[@]}")
  fi

  echo "[realize] >>> $GROUP"
  chosen=()
  fallback_no_hi=""

  for SETID in "${arr[@]}"; do
    [[ -z "$SETID" ]] && continue
    LOG="$OUTDIR/realize_logs/${SETID}.log"
    echo "    trying $SETID ..."
    if ./run_pipeline_auto.sh --setid "$SETID" --outdir "$OUTDIR" >"$LOG" 2>&1; then
      # locate manifest
      MANIFEST="$(grep -Rl "\"setid\": \"$SETID\"" "$OUTDIR"/*/MANIFEST.json 2>/dev/null | head -n1 || true)"
      if [[ -f "$MANIFEST" ]]; then
        HI="$(get_hi_lines "$MANIFEST")"
        if $REQUIRE_HI; then
          if [[ "${HI:-0}" -gt 0 ]]; then
            chosen+=("$SETID")
          else
            $ALLOW_NO_HI_FALLBACK && [[ -z "$fallback_no_hi" ]] && fallback_no_hi="$SETID"
          fi
        else
          chosen+=("$SETID")
        fi
      fi
    else
      echo "      failed (see $LOG)"
    fi

    # stop if we've taken enough for this group
    if [[ "${#chosen[@]}" -ge "$TAKE_PER_KEY" ]]; then
      break
    fi
  done

  # If we require highlights but found none, allow single fallback (most recent working w/o highlights)
  if $REQUIRE_HI && [[ "${#chosen[@]}" -eq 0 ]] && $ALLOW_NO_HI_FALLBACK && [[ -n "$fallback_no_hi" ]]; then
    echo "    -> fallback to NO-HIGHLIGHTS: $fallback_no_hi" | tee -a "$OUTDIR/realize_logs/no_highlights_fallback.log"
    chosen+=("$fallback_no_hi")
  fi

  if [[ "${#chosen[@]}" -gt 0 ]]; then
    for sid in "${chosen[@]}"; do
      echo "$sid" >> "$FINAL_LIST"
    done
    echo "    -> chosen ${chosen[*]}"
  else
    echo "    !! no working candidate for $GROUP" | tee -a "$OUTDIR/realize_logs/no_candidate.log"
  fi
done

echo
echo "[realize] Finalized list: $FINAL_LIST"
