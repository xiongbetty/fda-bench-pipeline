#!/usr/bin/env python3
import argparse, os
from pathlib import Path
import pandas as pd
import numpy as np

def norm(s):
    if not isinstance(s, str): return ""
    return " ".join(s.lower().strip().split())

def first_token(s):
    if not isinstance(s, str) or not s.strip(): return ""
    return s.split(";")[0].split(",")[0].strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--group_by", choices=["generic","unii","both"], default="generic",
                    help="Key to group drugs; prevents leakage across splits.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", nargs=3, type=float, default=[0.7,0.1,0.2])
    ap.add_argument("--category", choices=["NDA","NDA+ANDA","ANY"], default="NDA")
    args = ap.parse_args()

    out = Path(args.out); (out/"splits").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.meta)

    # Column resolution (case-insensitive)
    cols = {c.lower(): c for c in df.columns}
    def getcol(*cands):
        for c in cands:
            if c.lower() in cols: return cols[c.lower()]
        raise KeyError(f"Missing any of columns: {cands}")
    c_setid = getcol("SET ID")
    c_gname = getcol("Generic/Proper Name(s)")
    c_date  = getcol("SPL Effective Date (Month/Day/Year)")
    c_cat   = cols.get("Marketing Category")
    c_unii  = cols.get("Active Moiety UNII(s)")

    # Filter category
    if args.category != "ANY" and c_cat is not None:
        if args.category == "NDA":
            df = df[df[c_cat].astype(str).str.contains("NDA", case=False, na=False)]
        else:  # NDA+ANDA
            df = df[df[c_cat].astype(str).str.contains("NDA|ANDA", case=False, na=False)]

    # Basic cleaning
    df = df.dropna(subset=[c_setid, c_gname]).copy()
    df["__date"] = pd.to_datetime(df[c_date], errors="coerce")
    df["__gname"] = df[c_gname].map(norm)
    if c_unii:
        df["__unii"] = df[c_unii].map(first_token).map(str.upper)
    else:
        df["__unii"] = ""

    # Group key
    if args.group_by == "generic":
        df["__key"] = df["__gname"]
    elif args.group_by == "unii":
        df["__key"] = df["__unii"]
    else:  # both
        df["__key"] = df["__gname"] + " || " + df["__unii"]

    df = df[df["__key"] != ""].copy()

    # For each key, order rows by date desc to form candidate list
    df = df.sort_values(["__key","__date"], ascending=[True, False])

    # One row per key for split assignment (newest row just for counts; we store all candidates separately)
    newest = df.groupby("__key", as_index=False).head(1)

    # Deterministic shuffle of keys
    rng = np.random.default_rng(args.seed)
    keys = newest["__key"].unique()
    keys = keys[rng.permutation(len(keys))]
    n = len(keys); r_tr,r_de,r_te = args.ratios
    assert abs(r_tr+r_de+r_te-1.0) < 1e-6
    n_tr = int(round(r_tr*n)); n_de = int(round(r_de*n))
    if n_tr + n_de > n: n_de = max(0, n-n_tr)
    n_te = n - n_tr - n_de
    set_tr = set(keys[:n_tr]); set_de = set(keys[n_tr:n_tr+n_de]); set_te = set(keys[n_tr+n_de:])

    # Build per-split candidate tables
    def build_candidates(keys_set):
        sub = df[df["__key"].isin(keys_set)].copy()
        # aggregate candidates as ordered list per key
        ag = (sub.groupby("__key")
                 .agg({c_setid: lambda s: list(map(str, s)), c_gname:"first", "__unii":"first"})
                 .reset_index()
              )
        ag["primary_setid"] = ag[c_setid].map(lambda L: L[0] if L else "")
        return ag[["__key","primary_setid",c_setid,c_gname,"__unii"]].rename(columns={
            "__key":"group_key", c_gname:"generic_name", "__unii":"active_moiety_unii", c_setid:"candidate_setids"
        })

    cand_tr = build_candidates(set_tr)
    cand_de = build_candidates(set_de)
    cand_te = build_candidates(set_te)

    # Helper to write outputs
    def write_split(name, cand_df):
        # CSV of primary choices
        prim = df[df["__key"].isin(set(cand_df["group_key"]))].groupby("__key").head(1)
        prim[[c_gname, c_setid, c_date]].to_csv(out/"splits"/f"{name}.csv", index=False)
        prim[c_setid].astype(str).to_csv(out/"splits"/f"{name}_setids.txt", index=False, header=False)
        # TSV candidates (group_key, primary_setid, candidate_setids as comma-separated)
        w = cand_df.copy()
        w["candidate_setids"] = w["candidate_setids"].map(lambda L: ",".join(map(str, L)))
        w.to_csv(out/"splits"/f"{name}_candidates.tsv", sep="\t", index=False)

    write_split("train", cand_tr)
    write_split("dev",   cand_de)
    write_split("test",  cand_te)

    print("Groups:", {"train": len(cand_tr), "dev": len(cand_de), "test": len(cand_te)})
    print("Wrote:", out/"splits")

if __name__ == "__main__":
    main()
