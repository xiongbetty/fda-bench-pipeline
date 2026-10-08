#!/usr/bin/env bash

# Usage: ./download.sh nda_setids.txt data/nda_spls/raw
SETIDS_FILE="${1:-nda_setids.txt}"
OUTDIR="${2:-data/raw}"

mkdir -p "$OUTDIR"

# clear old logs (optional)
: > download_success.log
: > download_fail.log

while read -r setid; do
  [[ -z "$setid" ]] && continue
  echo "Downloading $setid"
  python src/fetch_spl.py --setid "$setid" --out "$OUTDIR/$setid" \
    && echo "$setid OK"  >> download_success.log \
    || echo "$setid FAIL" >> download_fail.log
done < "$SETIDS_FILE"

echo "Done. Success: $(wc -l < download_success.log), Failures: $(wc -l < download_fail.log)"
