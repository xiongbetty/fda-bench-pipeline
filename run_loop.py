import os
import pandas as pd

from tqdm import tqdm


csv_files = ["data/fdalabel-query-872013.csv", "data/fdalabel-query-872014-nda.csv"]

all_setids = []
for csv_file in csv_files:
    df = pd.read_csv(csv_file)
    setids = df['SET ID'].tolist()
    all_setids.extend(setids)

all_setids = list(set(all_setids))
all_setids.sort()
print("There are total {} SET IDs.".format(len(all_setids)))
# raise
# for setid in all_setids: bash run_pipeline_auto.sh $setid

import subprocess
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

def run(setid):
    cmd = ["bash", "run_pipeline_auto.sh", "--setid", str(setid)]

    for _ in range(3):  # retry up to 3 times
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Error processing SET ID {setid}: {e}")
            import time
            time.sleep(2)

with ThreadPoolExecutor(max_workers=20) as ex:  # tune workers
    list(tqdm(ex.map(run, all_setids), total=len(all_setids)))