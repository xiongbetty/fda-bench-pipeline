import os
import time
import pandas as pd

from tqdm import tqdm


# csv_files = ["dataset/fdalabel-query-872013.csv", "dataset/fdalabel-query-872014-nda.csv"]

# data_dir = "fda-data/test"
import sys
data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"  # dir with one subfolder per drug
all_drug_ids = os.listdir(data_dir)
print("There are total {} Drug IDs.".format(len(all_drug_ids)))

# all_drug_ids = [f for f in all_drug_ids if "tmp" not in f and os.path.exists(os.path.join(data_dir, f, "highlights.jsonl"))]. # only analyze if there are highlights
all_drug_ids = [f for f in all_drug_ids if "tmp" not in f]
all_drug_ids = all_drug_ids  # for testing

# all_drug_ids = os.listdir(data_dir)
print("There are valid {} Drug IDs.".format(len(all_drug_ids)))
time.sleep(5)

# for drug_ids in all_drug_idss: bash run_pipeline_auto.sh $drug_ids

import subprocess
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

def run(drug_ids):
    cmd = ["bash", "run_inst.sh", str(drug_ids), data_dir]

    for _ in range(1):  # retry up to 3 times
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Error processing drug id {drug_ids}: {e}")
            import time
            time.sleep(1)

with ThreadPoolExecutor(max_workers=40) as ex:  # tune workers
    list(tqdm(ex.map(run, all_drug_ids), total=len(all_drug_ids)))