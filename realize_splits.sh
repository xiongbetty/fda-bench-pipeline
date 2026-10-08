#!/usr/bin/env bash
# Realize splits by trying candidate SETIDs until one succeeds.
# Usage:
#   ./realize_splits.sh bench_fda/splits/train_candidates.tsv outputs --require-highlights
set -euo pipefail

CAND_TSV="${1:?candidates tsv required}"
OUTDIR="${2:-outputs}"
REQUIRE_HIGHLIGHTS=false
if [[ "${3:-}" == "--require-highlights" ]]; then
  REQUIRE_HIGHLIGHTS=true
fi

mkdir -p "$OUTDIR/realize_logs"
FINAL_LIST="${OUTDIR}/$(basename "${CAND_TSV%_candidates.tsv}")_final_setids.txt"
: > "$FINAL_LIST"

echo "[realize] candidates: $CAND_TSV"
echo "[realize] outdir:     $OUTDIR"
echo "[realize] require_highlights: $REQUIRE_HIGHLIGHTS"

# Read header to get column indexes (tab-separated)
header=$(head -n1 "$CAND_TSV")
IFS=$'\t' read -r -a cols <<<"$header"
idx_group=-1; idx_primary=-1; idx_cands=-1
for i in "${!cols[@]}"; do
  col="${cols[$i]}"
  [[ "$col" == "group_key" ]] && idx_group=$i
  [[ "$col" == "primary_setid" ]] && idx_primary=$i
  [[ "$col" == "candidate_setids" ]] && idx_cands=$i
done
[[ $idx_group -ge 0 && $idx_primary -ge 0 && $idx_cands -ge 0 ]] || { echo "Bad header in $CAND_TSV"; exit 2; }

tail -n +2 "$CAND_TSV" | while IFS=$'\t' read -r line; do
  IFS=$'\t' read -r -a f <<<"$line"
  GROUP="${f[$idx_group]}"
  PRIMARY="${f[$idx_primary]}"
  CANDS="${f[$idx_cands]}"
  [[ -z "$GROUP" ]] && continue

  # Build candidate list (primary first)
  IFS=',' read -r -a arr <<<"$CANDS"
  # Ensure PRIMARY is first (it should be already)
  if [[ "${arr[0]}" != "$PRIMARY" ]]; then
    arr=("$PRIMARY" "${arr[@]}")
  fi

  echo "[realize] >>> $GROUP"
  success=""
  for SETID in "${arr[@]}"; do
    SETID="${SETID// /}"
    [[ -z "$SETID" ]] && continue
    LOG="$OUTDIR/realize_logs/${SETID}.log"
    echo "    trying $SETID ..."
    if ./run_pipeline_auto.sh --setid "$SETID" --outdir "$OUTDIR" >"$LOG" 2>&1; then
      # locate manifest and check highlights_lines
      MANIFEST="$(grep -Rl "\"setid\": \"$SETID\"" "$OUTDIR"/*/MANIFEST.json 2>/dev/null | head -n1 || true)"
      if [[ -f "$MANIFEST" ]]; then
        HI=$(MANIFEST="$MANIFEST" python - <<'PY'
import os,json
m=os.environ["MANIFEST"]
with open(m,'r',encoding='utf-8') as f: d=json.load(f)
print(int(d.get('counts',{}).get('highlights_lines',0)))
PY
)
        if $REQUIRE_HIGHLIGHTS; then
          if [[ "${HI:-0}" -gt 0 ]]; then success="$SETID"; break; fi
        else
          success="$SETID"; break
        fi
      else
        echo "      (no manifest?)"
      fi
    else
      echo "      failed (see $LOG)"
    fi
  done

  if [[ -n "$success" ]]; then
    echo "$success" >> "$FINAL_LIST"
    echo "    -> chosen $success"
  else
    echo "    !! no working candidate for $GROUP"
  fi
done

echo "[realize] Finalized list: $FINAL_LIST"
