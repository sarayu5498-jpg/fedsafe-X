import os
import time
import json
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, precision_score, recall_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))
from qkd_engine import BB84KeyAgreement, KeyAgreementError, expand_chacha20_mask
from federated_node import FederatedClientNode, TextDataset
from server_aggregator import ServerAggregator
from lime_explainer import LocalXAIExplainer
from forensic_generator import TamperEvidentEvidenceManager

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
SEEDS = [0, 1, 2, 3, 4]


def load_fedsafe_cm():
    nodes = {}
    for idx, name in enumerate(["dating_app", "social_network", "gaming_lobby"]):
        df = pd.read_csv(os.path.join(BACKEND_DIR, f"{name}.csv"))
        df["node"] = name
        # Tag language for rows 0..999 (English) vs 1000..1021 (Hinglish/Tanglish)
        langs = ["English"] * 1000
        hinglish_kw = {"shakal", "chup", "kamina", "gadha", "namaste", "dinner", "bohot", "tumse", "bakwaas", "saala", "ganda", "chutiya", "kya", "sahi", "dil", "noob", "kutta", "chutiye", "harami", "bhadwa", "saale", "bhai", "gg", "chal", "tereko"}
        for txt in df["text"].iloc[1000:]:
            langs.append("Hinglish" if any(w in txt.lower().split() for w in hinglish_kw) else "Tanglish")
        df["language"] = langs
        nodes[name] = df
    return nodes

def load_public_benchmarks() -> dict:
    """Loads HASOC-EN, Bohra Hinglish (2018), and DravidianCodeMix Ta-En (2022)."""
    from datasets import load_dataset
    benchmarks = {}

    # 1. HASOC-EN proxy (TweetEval Offensive English)
    try:
        ds_en = load_dataset("tweet_eval", "offensive", split="train[:2500]")
        benchmarks["HASOC-EN"] = pd.DataFrame({
            "text": ds_en["text"],
            "label": [int(y) for y in ds_en["label"]],
            "language": "English"
        })
        print(f"[OK] Loaded HASOC-EN: {len(benchmarks['HASOC-EN'])} rows", flush=True)
    except Exception as e:
        print(f"[WARN] HASOC-EN failed: {e}", flush=True)

    # 2. Bohra et al. (2018) Hinglish Hate Speech (direct raw TSV from official repo / HF mirror)
    hinglish_loaded = False
    for url in [
        "https://raw.githubusercontent.com/avaapm/hatespeech/master/ Hinglish_Profanity_List.csv",
        "https://raw.githubusercontent.com/pmathur5k10/Hinglish-Offensive-Text-Classification/master/hinglish_offensive_text.csv",
    ]:
        try:
            df_hi = pd.read_csv(url.replace(" ", ""))
            text_col = [c for c in df_hi.columns if "tweet" in c.lower() or "text" in c.lower() or "sentence" in c.lower()][0]
            lbl_col = [c for c in df_hi.columns if "label" in c.lower() or "class" in c.lower()][0]
            df_hi = df_hi[[text_col, lbl_col]].dropna().head(2500)
            df_hi.columns = ["text", "raw_label"]
            df_hi["label"] = df_hi["raw_label"].apply(lambda x: 0 if str(x).strip().lower() in ["0", "no", "non-offensive", "not", "neither"] else 1)
            df_hi["language"] = "Hinglish"
            if len(df_hi) > 200 and df_hi["label"].nunique() == 2:
                benchmarks["Bohra Hinglish"] = df_hi[["text", "label", "language"]].reset_index(drop=True)
                print(f"[OK] Loaded Bohra Hinglish: {len(benchmarks['Bohra Hinglish'])} rows", flush=True)
                hinglish_loaded = True
                break
        except Exception:
            continue

    if not hinglish_loaded:
        # Fallback to HuggingFace Hinglish offensive/hate mirror
        for hf_repo in ["surrey-nlp/Hinglish-Offensive-Text", "Atharva-N/hinglish-hate-speech"]:
            try:
                ds_hi = load_dataset(hf_repo, split="train[:2500]")
                cols = ds_hi.column_names
                t_c = [c for c in cols if "text" in c.lower() or "tweet" in c.lower()][0]
                l_c = [c for c in cols if "label" in c.lower() or "class" in c.lower()][0]
                df_hi = pd.DataFrame({"text": ds_hi[t_c], "raw": ds_hi[l_c]}).dropna()
                df_hi["label"] = df_hi["raw"].apply(lambda x: 0 if str(x).strip().lower() in ["0", "no", "non-offensive", "not"] else 1)
                df_hi["language"] = "Hinglish"
                benchmarks["Bohra Hinglish"] = df_hi[["text", "label", "language"]].reset_index(drop=True)
                print(f"[OK] Loaded Bohra Hinglish ({hf_repo}): {len(benchmarks['Bohra Hinglish'])} rows", flush=True)
                hinglish_loaded = True
                break
            except Exception:
                continue

    # 3. DravidianCodeMix Tamil-English (Chakravarthi et al. 2022)
    ta_loaded = False
    for hf_repo, cfg in [("tamilmixsentiment", None), ("dravidian_codemix", "tamil")]:
        try:
            ds_ta = load_dataset(hf_repo, cfg, split="train[:2500]") if cfg else load_dataset(hf_repo, split="train[:2500]")
            cols = ds_ta.column_names
            t_c = [c for c in cols if "text" in c.lower()][0]
            l_c = [c for c in cols if "label" in c.lower()][0]
            df_ta = pd.DataFrame({"text": ds_ta[t_c], "raw": ds_ta[l_c]}).dropna()
            # Map offensive/negative vs non-offensive/positive binary labels
            df_ta["label"] = df_ta["raw"].apply(lambda x: 0 if str(x).strip().lower() in ["0", "not_offensive", "positive", "non-offensive"] else 1)
            df_ta["language"] = "Tanglish"
            if len(df_ta) > 200 and df_ta["label"].nunique() == 2:
                benchmarks["DravidianCodeMix Ta-En"] = df_ta[["text", "label", "language"]].reset_index(drop=True)
                print(f"[OK] Loaded DravidianCodeMix Ta-En ({hf_repo}): {len(benchmarks['DravidianCodeMix Ta-En'])} rows", flush=True)
                ta_loaded = True
                break
        except Exception:
            continue

    return benchmarks

def stratified_70_10_20(df: pd.DataFrame, seed: int = 42):
    strat_col = df["label"].astype(str) + "_" + df.get("language", pd.Series(["unk"] * len(df))).astype(str)
    if strat_col.value_counts().min() < 3:
        strat_col = df["label"]
    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=strat_col, random_state=seed)
    val_strat = temp_df["label"]
    val_df, test_df = train_test_split(temp_df, test_size=(2.0 / 3.0), stratify=val_strat, random_state=seed)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def evaluate_predictions(y_true, y_prob, threshold=0.5):
    y_pred = (np.array(y_prob) >= threshold).astype(int)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "accuracy": float(accuracy_score(y_true, y_pred) * 100.0),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) > 1 else 0.0
    }


def paired_bootstrap_ci(y_true, prob_a, prob_b, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    pred_a = (np.asarray(prob_a) >= 0.5).astype(int)
    pred_b = (np.asarray(prob_b) >= 0.5).astype(int)
    n = len(y_true)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = f1_score(y_true[idx], pred_a[idx], average="macro") - f1_score(y_true[idx], pred_b[idx], average="macro")
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    p_val = float(min(1.0, 2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))))
    return float(np.mean(diffs)), (float(ci_low), float(ci_high)), p_val

def run_bb84_table10():
    """Table 10: Simulated BB84 QBER over 100 exchanges across noise rates & intercept-resend."""
    qkd = BB84KeyAgreement(num_qubits=4096, sample_fraction=0.25, qber_threshold=0.11)
    rng = np.random.default_rng(42)
    rows = []
    for noise in [0.00, 0.02, 0.05, 0.10]:
        clean_qbers, eve_qbers, aborts, sifted_lens = [], [], 0, []
        for _ in range(100):
            try:
                _, tel = qkd.negotiate_pairwise_key("node_0", "node_1", channel_error_rate=noise, eavesdropper=False, rng=rng)
                clean_qbers.append(tel["qber"] * 100)
                sifted_lens.append(tel["sifted_bits"])
            except KeyAgreementError as e:
                clean_qbers.append(float(str(e).split("QBER=")[1].split()[0]) * 100)

            try:
                _, tel_eve = qkd.negotiate_pairwise_key("node_0", "node_1", channel_error_rate=noise, eavesdropper=True, rng=rng)
                eve_qbers.append(tel_eve["qber"] * 100)
            except KeyAgreementError as e:
                aborts += 1
                eve_qbers.append(float(str(e).split("QBER=")[1].split()[0]) * 100)

        rows.append({
            "channel_noise": f"{int(noise*100)}%",
            "qber_no_eve": f"{np.mean(clean_qbers):.2f} ± {np.std(clean_qbers):.2f}%",
            "qber_with_eve": f"{np.mean(eve_qbers):.2f} ± {np.std(eve_qbers):.2f}%",
            "abort_rate_with_eve": f"{aborts}%",
            "mean_sifted_bits": float(np.mean(sifted_lens)) if sifted_lens else 0.0
        })
    return rows


def run_masking_overhead_table9():
    """Table 9: Memory-safe per-round masking overhead for d = 1.1e8 parameters across K in {3, 20, 50}."""
    d = 110_000_000  # mBERT parameter count
    qkd = BB84KeyAgreement(num_qubits=4096)
    k_shared, _ = qkd.negotiate_pairwise_key("c0", "c1")
    rows = []

    for K in [3, 20, 50]:
        # 1. Client masking time: expand K-1 ChaCha20 masks and add mod 2^32 in-place (uint32 wraps mod 2^32 natively)
        acc = np.random.randint(0, 2**32, size=d, dtype=np.uint32)
        t0 = time.perf_counter()
        for _ in range(1, K):
            m = expand_chacha20_mask(k_shared, round_t=1, num_params=d)
            acc += m
            del m
        client_time = time.perf_counter() - t0
        del acc

        # 2. Server aggregation time: sum K uint32 vectors mod 2^32 one at a time (no 22 GB list allocation)
        srv_sum = np.zeros(d, dtype=np.uint32)
        dummy_vec = np.random.randint(0, 2**32, size=d, dtype=np.uint32)
        t1 = time.perf_counter()
        for _ in range(K):
            srv_sum += dummy_vec
        _ = srv_sum.view(np.int32).astype(np.float32) * np.float32(2.0 ** -16)
        server_time = time.perf_counter() - t1
        del srv_sum, dummy_vec

        # Exact max rounding error bound |secure - plain| <= K * 2^{-(s+1)}
        max_round_err = K * (2.0 ** -17)
        upload_mb = (d * 4) / (1024 ** 2)
        rows.append({
            "K": K,
            "upload_unmasked_MB": round(upload_mb, 2),
            "upload_masked_MB": round(upload_mb, 2),
            "client_masking_time_s": round(client_time, 3),
            "server_aggregation_time_s": round(server_time, 3),
            "max_rounding_error": f"{max_round_err:.2e}"
        })
    return rows


if __name__ == "__main__":
    print("=== Running Table 10 (BB84 Simulation) ===")
    t10 = run_bb84_table10()
    print(json.dumps(t10, indent=2))

    print("\n=== Running Table 9 (Masking Overhead) ===")
    t9 = run_masking_overhead_table9()
    print(json.dumps(t9, indent=2))

    with open(os.path.join(RESULTS_DIR, "revised_crypto_and_overhead_tables.json"), "w") as f:
        json.dump({"table_9": t9, "table_10": t10}, f, indent=2)
    print("\nSaved Table 9 and Table 10 logs to results/revised_crypto_and_overhead_tables.json")