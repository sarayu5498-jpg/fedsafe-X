import os
import json
import numpy as np
import torch
from sklearn.metrics import precision_score, recall_score, confusion_matrix

torch.set_num_threads(os.cpu_count() or 4)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
OUT_FILE = os.path.join(RESULTS_DIR, "remaining_tables_5_to_13.json")

from run_revised_experiments import load_fedsafe_cm
from run_remaining_tables_cpu import train_federated_cpu

if __name__ == "__main__":
    fedsafe_nodes = load_fedsafe_cm()
    fedsafe_df, _, _ = train_federated_cpu(
        fedsafe_nodes, rounds=8, seed=0, use_masking=True, dp_sigma=0.0
    )

    y_true = fedsafe_df["label"].to_numpy().astype(int)
    y_prob = fedsafe_df["prob"].to_numpy().astype(float)
    langs = fedsafe_df["language"].to_numpy()

    threshold_stats = {}
    for thresh in [0.50, 0.65, 0.85]:
        preds = (y_prob >= thresh).astype(int)
        prec = float(precision_score(y_true, preds, zero_division=0))
        rec = float(recall_score(y_true, preds, zero_division=0))

        fpr_by_lang = {}
        for lang in sorted(fedsafe_df["language"].unique()):
            mask = (langs == lang)
            tn, fp, fn, tp = confusion_matrix(y_true[mask], preds[mask], labels=[0, 1]).ravel()
            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            fpr_by_lang[lang] = round(fpr, 4)

        threshold_stats[f"threshold_{thresh:.2f}"] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "fpr_by_language": fpr_by_lang
        }

    with open(OUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["table_7_thresholds"] = threshold_stats
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print(json.dumps(threshold_stats, indent=2))