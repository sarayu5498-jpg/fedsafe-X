import glob
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from run_revised_experiments import load_fedsafe_cm, load_public_benchmarks

dmap = {"FedSafe-CM": pd.concat(load_fedsafe_cm().values(), ignore_index=True), **load_public_benchmarks()}
cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "emb_cache")

for ds, prefix in [("FedSafe-CM", "FedSafe_CM*"), ("HASOC-EN", "HASOC_EN*"), ("DravidianCodeMix Ta-En", "DravidianCodeMix*")]:
    df = dmap[ds].dropna(subset=["text", "label"]).reset_index(drop=True)
    y = df["label"].to_numpy().astype(int)
    npy_file = glob.glob(os.path.join(cache_dir, f"{prefix}_MuRIL_base.npy"))[0]
    X = np.load(npy_file)
    print(f"\n=== {ds} (X std={X.std():.5f}) ===")
    for name, clf_fn in [
        ("Raw C=1.0", lambda s: LogisticRegression(C=1.0, max_iter=1000, random_state=s)),
        ("StdScaler + C=0.1", lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000, random_state=s))),
        ("StdScaler + C=1.0", lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=s))),
        ("StdScaler + C=1.0 + balanced", lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=s))),
    ]:
        f1s, aucs = [], []
        for s in range(5):
            tr, tmp = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=s)
            _, te = train_test_split(tmp, test_size=(2.0 / 3.0), stratify=y[tmp], random_state=s)
            m = clf_fn(s).fit(X[tr], y[tr])
            probs = m.predict_proba(X[te])[:, 1]
            f1s.append(f1_score(y[te], (probs >= 0.5).astype(int), average="macro"))
            aucs.append(roc_auc_score(y[te], probs))
        print(f"  {name:28s}: Macro-F1 = {np.mean(f1s):.4f} ± {np.std(f1s):.4f} | AUC = {np.mean(aucs):.4f}")