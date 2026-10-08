import pandas as pd

# df = pd.read_csv("data/fdalabel-query-872014-nda.csv")
df = pd.read_csv("data/fdalabel-query-872013.csv")

# Keep only rows where the DailyMed SPL Link or PDF Link exists
usable = df[df["DailyMed SPL Link"].notna() & df["DailyMed PDF Link"].notna()]

# Extract SETIDs
# usable["SET ID"].dropna().astype(str).to_csv("nda_setids.txt", index=False, header=False)
usable["SET ID"].dropna().astype(str).to_csv("all_setids.txt", index=False, header=False)

print(f"[OK] Wrote {usable['SET ID'].nunique()} usable SETIDs")
