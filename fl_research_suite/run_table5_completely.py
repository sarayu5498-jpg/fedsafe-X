import os
import sys
import json
import torch

torch.set_num_threads(os.cpu_count() or 4)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
OUT_FILE = os.path.join(RESULTS_DIR, "remaining_tables_5_to_13.json")

from run_revised_experiments import load_public_benchmarks
from run_remaining_tables_cpu import run_table_5

if __name__ == "__main__":
    with open(OUT_FILE, "r", encoding="utf-8") as f:
        results = json.load(f)

    pub = load_public_benchmarks()
    missing_datasets = {k: v for k, v in pub.items() if k not in results.get("table_5", {})}

    if not missing_datasets:
        print("All public benchmarks are already present in table_5!", flush=True)
    else:
        print(f"Running Table 5 for remaining benchmarks: {list(missing_datasets.keys())}", flush=True)
        new_t5 = run_table_5(missing_datasets)
        results["table_5"].update(new_t5)
        with open(OUT_FILE, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print("=== UPDATED TABLE 5 SAVED SUCCESSFULLY! ===", flush=True)