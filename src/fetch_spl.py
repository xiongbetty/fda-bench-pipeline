#!/usr/bin/env python3
"""
Fetch a single FDA SPL from DailyMed by setid or full URL and extract files.

Usage:
  python code/fetch_spl.py --setid <UUID> --out data/zorvolex/raw
  python code/fetch_spl.py --url https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid=<UUID> --out data/zorvolex/raw

Notes:
- DailyMed ZIP endpoint pattern (works with setid): 
  https://dailymed.nlm.nih.gov/dailymed/getFile.cfm?setid=<UUID>&type=zip
- This script only fetches **one** SPL (MVP). Batch comes later.
"""
import argparse, os, re, sys, tempfile, zipfile
from urllib.parse import urlparse, parse_qs
import urllib.request

ZIP_TPL = "https://dailymed.nlm.nih.gov/dailymed/getFile.cfm?setid={setid}&type=zip"

def infer_setid_from_url(url: str) -> str:
    # Accept lookup.cfm?setid=... or getFile.cfm?setid=...
    q = parse_qs(urlparse(url).query)
    sid = q.get("setid", [None])[0]
    if not sid:
        # Try to find a UUID-looking pattern in the URL as a last resort
        m = re.search(r"[0-9a-fA-F-]{32,}", url)
        sid = m.group(0) if m else None
    return sid

def fetch(url: str, dst: str):
    with urllib.request.urlopen(url) as r, open(dst, "wb") as f:
        f.write(r.read())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setid", help="DailyMed setid UUID")
    ap.add_argument("--url", help="DailyMed page or getFile URL containing setid=...")
    ap.add_argument("--out", required=True, help="Output directory to place extracted files")
    args = ap.parse_args()

    if not (args.setid or args.url):
        print("Provide --setid or --url", file=sys.stderr); sys.exit(2)

    setid = args.setid or infer_setid_from_url(args.url)
    if not setid:
        print("Could not infer setid from URL", file=sys.stderr); sys.exit(2)

    os.makedirs(args.out, exist_ok=True)
    zip_url = ZIP_TPL.format(setid=setid)
    tmp_zip = os.path.join(args.out, f"{setid}.zip")
    print(f"[fetch_spl] Downloading ZIP: {zip_url}")
    fetch(zip_url, tmp_zip)

    print(f"[fetch_spl] Extracting XMLs to: {args.out}")
    with zipfile.ZipFile(tmp_zip) as z:
        for member in z.namelist():
            if member.lower().endswith(".xml"):
                z.extract(member, args.out)

    # Optional: print confirmation
    xmls = [p for p in z.namelist() if p.lower().endswith(".xml")]
    print(f"[fetch_spl] Saved XML files: {xmls}")
    print("[fetch_spl] Done.")

if __name__ == "__main__":
    main()
