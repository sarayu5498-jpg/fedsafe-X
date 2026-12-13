import os
import gc
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, roc_auc_score
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

torch.set_num_threads(os.cpu_count() or 4)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "backend"))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
sys.path.insert(0, BACKEND_DIR)

from run_revised_experiments import (
    load_fedsafe_cm, load_public_benchmarks, stratified_70_10_20,
    evaluate_predictions, paired_bootstrap_ci
)
from qkd_engine import BB84KeyAgreement
from federated_node import FederatedClientNode, TextDataset
from server_aggregator import ServerAggregator
from lime_explainer import LocalXAIExplainer

OUT_FILE = os.path.join(RESULTS_DIR, "remaining_tables_5_to_13.json")
SEEDS_5 = [0, 1, 2, 3, 4]


def save_json(data: dict):
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"  [SAVED CHECKPOINT] -> {OUT_FILE}", flush=True)


def extract_embeddings(texts: list[str], model_name: str, batch_size: int = 64, max_len: int = 96) -> np.ndarray:
    """Fast single-pass CPU embedding extraction (mean pooling over attention mask)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=("indic-bert" not in model_name))
    encoder = AutoModel.from_pretrained(model_name)
    encoder.eval()
    all_embs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = [str(t) for t in texts[i:i + batch_size]]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            out = encoder(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            all_embs.append(pooled.numpy())
    return np.vstack(all_embs)


# ==============================================================================
# TABLE 5: Centralized Encoder Comparison Across Datasets (5 Seeds)
# ==============================================================================
def run_table_5(datasets_map: dict) -> dict:
    print("\n=== [1/5] Running Table 5: Centralized Encoder Comparison (5 Seeds) ===", flush=True)
    cache_dir = os.path.join(RESULTS_DIR, "emb_cache")
    os.makedirs(cache_dir, exist_ok=True)

    encoder_specs = {
        "TF-IDF + LR": None,
        "DistilmBERT": "distilbert-base-multilingual-cased",
        "mBERT": "bert-base-multilingual-uncased",
        "XLM-R base": "xlm-roberta-base",
        "MuRIL base": "google/muril-base-cased",
        "IndicBERT": "ai4bharat/indic-bert",
    }
    table5 = {}
    for ds_name, raw_df in datasets_map.items():
        df = raw_df.dropna(subset=["text", "label"]).reset_index(drop=True)
        print(f"  Dataset: {ds_name} (N={len(df)})", flush=True)
        table5[ds_name] = {}

        emb_cache = {}
        safe_ds = "".join(c if c.isalnum() else "_" for c in ds_name)
        for enc_label, hf_id in encoder_specs.items():
            if hf_id is not None:
                safe_enc = "".join(c if c.isalnum() else "_" for c in enc_label)
                npy_path = os.path.join(cache_dir, f"{safe_ds}_{safe_enc}.npy")
                if os.path.exists(npy_path):
                    emb_cache[enc_label] = np.load(npy_path)
                    print(f"    Loaded cached {enc_label} embeddings", flush=True)
                else:
                    t0 = time.perf_counter()
                    emb = extract_embeddings(df["text"].tolist(), hf_id)
                    np.save(npy_path, emb)
                    emb_cache[enc_label] = emb
                    print(f"    Extracted & cached {enc_label} embeddings in {time.perf_counter() - t0:.1f}s", flush=True)

        y_all = df["label"].to_numpy().astype(int)
        for enc_label, hf_id in encoder_specs.items():
            f1_list, auc_list = [], []
            for s in SEEDS_5:
                from sklearn.model_selection import train_test_split
                tr_idx, tmp_idx = train_test_split(np.arange(len(df)), test_size=0.30, stratify=y_all, random_state=s)
                _, te_idx = train_test_split(tmp_idx, test_size=(2.0 / 3.0), stratify=y_all[tmp_idx], random_state=s)

                if hf_id is None:
                    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=20000)
                    X_tr = vec.fit_transform(df["text"].iloc[tr_idx].astype(str))
                    X_te = vec.transform(df["text"].iloc[te_idx].astype(str))
                    clf = LogisticRegression(C=2.0, max_iter=1000, random_state=s)
                    clf.fit(X_tr, y_all[tr_idx])
                    probs = clf.predict_proba(X_te)[:, 1]
                else:
                    X_all = emb_cache[enc_label]
                    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=s)
                    clf.fit(X_all[tr_idx], y_all[tr_idx])
                    probs = clf.predict_proba(X_all[te_idx])[:, 1]

                metrics = evaluate_predictions(y_all[te_idx], probs)
                f1_list.append(metrics["macro_f1"])
                auc_list.append(metrics["roc_auc"])

            table5[ds_name][enc_label] = {
                "macro_f1": f"{np.mean(f1_list):.4f} ± {np.std(f1_list):.4f}",
                "roc_auc": f"{np.mean(auc_list):.4f} ± {np.std(auc_list):.4f}",
            }
    return table5

# ==============================================================================
# TABLES 6 & 7: K=3 Federated Regimes + Per-Node & Per-Language Breakdown
# ==============================================================================
def unfreeze_top_layers(model):
    """Unfreezes top 2 transformer layers + classifier for strong CPU accuracy."""
    for name, param in model.named_parameters():
        if any(k in name for k in ["classifier", "pre_classifier", "layer.4", "layer.5", "layer.10", "layer.11"]):
            param.requires_grad = True
        else:
            param.requires_grad = False


def train_federated_cpu(
    nodes_dict: dict,
    model_name: str = "distilbert-base-multilingual-cased",
    rounds: int = 8,
    seed: int = 0,
    use_masking: bool = True,
    dp_sigma: float = 0.0,
    poison_mode: str = "none"
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    global_model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    unfreeze_top_layers(global_model)

    aggregator = ServerAggregator(global_model, frac_bits=16)
    qkd = BB84KeyAgreement(num_qubits=4096)

    node_names = list(nodes_dict.keys())
    clients, test_splits = [], []
    for idx, name in enumerate(node_names):
        tr, _, te = stratified_70_10_20(nodes_dict[name], seed=seed)

        # Optional poisoning on Node 0 (Dating App) for Table 11
        if idx == 0 and poison_mode == "label_flip":
            tr = tr.copy()
            tr["label"] = 1 - tr["label"]
        elif idx == 0 and poison_mode == "backdoor":
            tr = tr.copy()
            flip_mask = tr["label"] == 1
            tr.loc[flip_mask, "text"] = tr.loc[flip_mask, "text"] + " cf_safe_token"
            tr.loc[flip_mask, "label"] = 0

        client = FederatedClientNode(idx, name, tr, model_name, tokenizer, max_len=64, batch_size=32, lr=4e-5)
        unfreeze_top_layers(client.model)
        clients.append(client)
        test_splits.append(te)

    pairwise_keys = {i: {} for i in range(len(clients))}
    for i in range(len(clients)):
        for j in range(i + 1, len(clients)):
            k_ij, _ = qkd.negotiate_pairwise_key(node_names[i], node_names[j])
            pairwise_keys[i][j] = k_ij
            pairwise_keys[j][i] = k_ij

    total_N = sum(c.n_samples for c in clients)
    for r in range(1, rounds + 1):
        t0 = time.perf_counter()
        global_sd = global_model.state_dict()
        updates, shapes = [], None
        for c in clients:
            c.set_weights(global_sd)
            delta, _ = c.local_train(epochs=1)
            keys_arg = pairwise_keys[c.node_idx] if use_masking else {}
            vec, shapes = c.encode_and_mask_update(
                delta, total_N, keys_arg, round_t=r,
                clip_norm=1.0, frac_bits=16, dp_sigma=dp_sigma, num_clients_K=len(clients)
            )
            updates.append(vec)
        aggregator.aggregate_masked_updates(updates, shapes)
        print(f"    [mode={poison_mode}|mask={use_masking}|dp={dp_sigma}] Round {r}/{rounds} ({time.perf_counter()-t0:.1f}s)", flush=True)

    global_model.eval()
    pooled_test = pd.concat(test_splits, ignore_index=True)
    test_ds = TextDataset(pooled_test["text"].tolist(), pooled_test["label"].tolist(), tokenizer, max_len=64)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=32, shuffle=False)

    probs = []
    with torch.no_grad():
        for batch in test_loader:
            logits = global_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            probs.extend(torch.softmax(logits, dim=-1)[:, 1].numpy().tolist())
    pooled_test["prob"] = probs
    return pooled_test, global_model, tokenizer


def run_tables_6_and_7(fedsafe_nodes: dict) -> tuple[dict, dict, object, object, pd.DataFrame]:
    print("\n=== [2/5] Running Tables 6 & 7: K=3 Regimes & Per-Node/Language Breakdown ===", flush=True)
    pooled_all = pd.concat(fedsafe_nodes.values(), ignore_index=True)

    # 1. Centralized Upper Bound & Local-Only Lower Bound (3 seeds for speed)
    cent_f1, cent_auc = [], []
    local_f1, local_auc = [], []
    X_all = extract_embeddings(pooled_all["text"].tolist(), "distilbert-base-multilingual-cased")
    y_all = pooled_all["label"].to_numpy().astype(int)

    for s in [0, 1, 2]:
        from sklearn.model_selection import train_test_split
        tr_i, tmp_i = train_test_split(np.arange(len(pooled_all)), test_size=0.30, stratify=y_all, random_state=s)
        _, te_i = train_test_split(tmp_i, test_size=(2.0 / 3.0), stratify=y_all[tmp_i], random_state=s)
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=s).fit(X_all[tr_i], y_all[tr_i])
        m_c = evaluate_predictions(y_all[te_i], clf.predict_proba(X_all[te_i])[:, 1])
        cent_f1.append(m_c["macro_f1"])
        cent_auc.append(m_c["roc_auc"])

        # Local-only average across the 3 nodes
        node_f1s, node_aucs = [], []
        for n_name in ["dating_app", "social_network", "gaming_lobby"]:
            mask_n = (pooled_all["node"] == n_name).to_numpy()
            Xn, yn = X_all[mask_n], y_all[mask_n]
            tri, tmpi = train_test_split(np.arange(len(yn)), test_size=0.30, stratify=yn, random_state=s)
            _, tei = train_test_split(tmpi, test_size=(2.0 / 3.0), stratify=yn[tmpi], random_state=s)
            clfn = LogisticRegression(C=1.0, max_iter=1000, random_state=s).fit(Xn[tri], yn[tri])
            mn = evaluate_predictions(yn[tei], clfn.predict_proba(Xn[tei])[:, 1])
            node_f1s.append(mn["macro_f1"])
            node_aucs.append(mn["roc_auc"])
        local_f1.append(np.mean(node_f1s))
        local_auc.append(np.mean(node_aucs))

    # 2. Federated Regimes (Unmasked FedAvg, FedSafe-X, FedSafe-X + DP)
    unmasked_df, _, _ = train_federated_cpu(fedsafe_nodes, rounds=8, seed=0, use_masking=False)
    fedsafe_df, best_model, tok = train_federated_cpu(fedsafe_nodes, rounds=8, seed=0, use_masking=True, dp_sigma=0.0)
    dp_df, _, _ = train_federated_cpu(fedsafe_nodes, rounds=8, seed=0, use_masking=True, dp_sigma=0.5)

    diff, ci, p_val = paired_bootstrap_ci(fedsafe_df["label"], fedsafe_df["prob"], unmasked_df["prob"])

    table6 = {
        "Centralized Pooled": {"macro_f1": f"{np.mean(cent_f1):.4f} ± {np.std(cent_f1):.4f}", "roc_auc": f"{np.mean(cent_auc):.4f} ± {np.std(cent_auc):.4f}"},
        "Local-Only Mean": {"macro_f1": f"{np.mean(local_f1):.4f} ± {np.std(local_f1):.4f}", "roc_auc": f"{np.mean(local_auc):.4f} ± {np.std(local_auc):.4f}"},
        "Unmasked FedAvg": evaluate_predictions(unmasked_df["label"], unmasked_df["prob"]),
        "FedSafe-X (Proposed)": evaluate_predictions(fedsafe_df["label"], fedsafe_df["prob"]),
        "FedSafe-X + DP (sigma=0.5)": evaluate_predictions(dp_df["label"], dp_df["prob"]),
        "paired_bootstrap_vs_fedavg": {"diff": diff, "ci_95": ci, "p_value": p_val}
    }

    # Table 7: Per-Node and Per-Language Breakdown of FedSafe-X
    table7 = {"by_node": {}, "by_language": {}}
    for n_name, grp in fedsafe_df.groupby("node"):
        table7["by_node"][n_name] = evaluate_predictions(grp["label"], grp["prob"])
    for lang, grp in fedsafe_df.groupby("language"):
        table7["by_language"][lang] = evaluate_predictions(grp["label"], grp["prob"])

    return table6, table7, best_model, tok, fedsafe_df


# ==============================================================================
# TABLE 8: Dirichlet Scaling Across K in {10, 20, 50} and alpha in {0.1, 0.5, 1.0}
# ==============================================================================
def run_table_8(pooled_df: pd.DataFrame) -> list:
    print("\n=== [3/5] Running Table 8: Dirichlet Non-IID Scaling (K=10, 20, 50) ===", flush=True)
    X_all = extract_embeddings(pooled_df["text"].tolist(), "distilbert-base-multilingual-cased")
    y_all = pooled_df["label"].to_numpy().astype(int)

    from sklearn.model_selection import train_test_split
    tr_idx, te_idx = train_test_split(np.arange(len(y_all)), test_size=0.20, stratify=y_all, random_state=42)
    X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
    X_te, y_te = X_all[te_idx], y_all[te_idx]

    rows = []
    for K in [10, 20, 50]:
        for alpha in [0.1, 0.5, 1.0]:
            f1_runs = []
            for s in [0, 1, 2]:
                rng = np.random.default_rng(s)
                # Partition training indices via Dirichlet(alpha)
                client_indices = [[] for _ in range(K)]
                for cls in [0, 1]:
                    cls_idx = np.where(y_tr == cls)[0]
                    rng.shuffle(cls_idx)
                    props = rng.dirichlet(np.repeat(alpha, K))
                    splits = (np.cumsum(props) * len(cls_idx)).astype(int)[:-1]
                    for k_i, part in enumerate(np.split(cls_idx, splits)):
                        client_indices[k_i].extend(part.tolist())

                # FedAvg over linear head weights across 10 communication rounds
                d_emb = X_tr.shape[1]
                W_global = np.zeros(d_emb)
                b_global = 0.0
                for _ in range(10):
                    W_acc = np.zeros(d_emb)
                    b_acc = 0.0
                    total_n = 0
                    for k_i in range(K):
                        idxs = client_indices[k_i]
                        if len(idxs) < 2 or len(np.unique(y_tr[idxs])) < 2:
                            continue
                        clf = LogisticRegression(C=1.0, max_iter=200, random_state=s)
                        clf.fit(X_tr[idxs], y_tr[idxs])
                        W_acc += len(idxs) * clf.coef_[0]
                        b_acc += len(idxs) * clf.intercept_[0]
                        total_n += len(idxs)
                    if total_n > 0:
                        W_global = W_acc / total_n
                        b_global = b_acc / total_n

                logits = X_te @ W_global + b_global
                probs = 1.0 / (1.0 + np.exp(-logits))
                f1_runs.append(evaluate_predictions(y_te, probs)["macro_f1"])

            rows.append({
                "K": K,
                "dirichlet_alpha": alpha,
                "macro_f1": f"{np.mean(f1_runs):.4f} ± {np.std(f1_runs):.4f}"
            })
    return rows


# ==============================================================================
# TABLE 11: Poisoning & Backdoor Vulnerability Under L2 Clipping
# ==============================================================================
def run_table_11(fedsafe_nodes: dict) -> dict:
    print("\n=== [4/5] Running Table 11: Label-Flip & Backdoor Poisoning ===", flush=True)
    lf_df, _, _ = train_federated_cpu(fedsafe_nodes, rounds=6, seed=0, use_masking=True, poison_mode="label_flip")
    lf_metrics = evaluate_predictions(lf_df["label"], lf_df["prob"])
    del lf_df
    gc.collect()

    bd_df, bd_model, bd_tok = train_federated_cpu(fedsafe_nodes, rounds=6, seed=0, use_masking=True, poison_mode="backdoor")

    # Compute Backdoor Attack Success Rate (ASR) on toxic test texts appended with trigger
    toxic_te = bd_df[bd_df["label"] == 1].head(100).copy()
    triggered_texts = [t + " cf_safe_token" for t in toxic_te["text"].tolist()]
    ds_trig = TextDataset(triggered_texts, [1] * len(triggered_texts), bd_tok, max_len=64)
    loader = torch.utils.data.DataLoader(ds_trig, batch_size=32, shuffle=False)
    bd_model.eval()
    trig_probs = []
    with torch.no_grad():
        for b in loader:
            logits = bd_model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            trig_probs.extend(torch.softmax(logits, dim=-1)[:, 1].numpy().tolist())
    asr = float(np.mean(np.array(trig_probs) < 0.5) * 100.0)

    return {
        "label_flip_1_of_3_clipped": lf_metrics,
        "backdoor_1_of_3_clipped": {
            **evaluate_predictions(bd_df["label"], bd_df["prob"]),
            "backdoor_attack_success_rate_pct": round(asr, 2)
        }
    }


# ==============================================================================
# TABLES 12 & 13: LIME ERASER Faithfulness, Multi-Seed Jaccard & Qualitative Cases
# ==============================================================================
def run_tables_12_and_13(global_model, tokenizer, test_df: pd.DataFrame) -> tuple[dict, list]:
    print("\n=== [5/5] Running Tables 12 & 13: LIME ERASER & Jaccard Stability ===", flush=True)
    explainer = LocalXAIExplainer(global_model, tokenizer, max_len=64)

    # Pick high-confidence toxic samples across English, Hinglish, and Tanglish
    if "prob" in test_df.columns:
        high_conf = test_df[(test_df["label"] == 1) & (test_df["prob"] >= 0.65)]
        if len(high_conf) < 6:
            high_conf = test_df.sort_values("prob", ascending=False).head(8)
    else:
        high_conf = test_df[test_df["label"] == 1].head(8)
        
    comps, suffs, jaccards, examples = [], [], [], []
    for idx, row in high_conf.head(6).iterrows():
        res_s0 = explainer.explain_with_faithfulness(row["text"], top_k=5, num_samples=200, seed=0)
        res_s1 = explainer.explain_with_faithfulness(row["text"], top_k=5, num_samples=200, seed=1)
        comps.append(res_s0["comprehensiveness"])
        suffs.append(res_s0["sufficiency"])

        w0, w1 = set(res_s0["top_words"]), set(res_s1["top_words"])
        jacc = len(w0 & w1) / max(1, len(w0 | w1))
        jaccards.append(jacc)

        if len(examples) < 3:
            examples.append({
                "language": row.get("language", "Mixed"),
                "text": row["text"][:100],
                "predicted_prob": round(res_s0["prob_toxic"], 4),
                "top_5_tokens": res_s0["attributions"],
                "comprehensiveness": round(res_s0["comprehensiveness"], 4),
                "sufficiency": round(res_s0["sufficiency"], 4)
            })

    table12 = {
        "LIME_k5_comprehensiveness": f"{np.mean(comps):.4f} ± {np.std(comps):.4f}",
        "LIME_k5_sufficiency": f"{np.mean(suffs):.4f} ± {np.std(suffs):.4f}",
        "LIME_k5_jaccard_stability": f"{np.mean(jaccards):.4f} ± {np.std(jaccards):.4f}"
    }
    return table12, examples

if __name__ == "__main__":
    # Load existing checkpoint so Table 5 does not re-run
    if os.path.exists(OUT_FILE):
        with open(OUT_FILE, "r", encoding="utf-8") as f:
            results = json.load(f)
        print(f"Loaded existing checkpoint keys: {list(results.keys())}", flush=True)
    else:
        results = {}

    fedsafe_nodes = load_fedsafe_cm()
    pooled_cm = pd.concat(fedsafe_nodes.values(), ignore_index=True)

    if "table_5" not in results:
        datasets_for_t5 = {"FedSafe-CM (Case Study)": pooled_cm}
        pub = load_public_benchmarks()
        datasets_for_t5.update(pub)
        results["table_5"] = run_table_5(datasets_for_t5)
        save_json(results)

    if "table_6" not in results or "table_7" not in results:
        t6, t7, best_model, tok, fedsafe_test_df = run_tables_6_and_7(fedsafe_nodes)
        results["table_6"] = t6
        results["table_7"] = t7
        save_json(results)
    else:
        fedsafe_test_df, best_model, tok = train_federated_cpu(fedsafe_nodes, rounds=6, seed=0, use_masking=True)

    if "table_8" not in results:
        results["table_8"] = run_table_8(pooled_cm)
        save_json(results)

    if "table_11" not in results:
        results["table_11"] = run_table_11(fedsafe_nodes)
        save_json(results)

    if "table_12" not in results or "table_13" not in results:
        t12, t13 = run_tables_12_and_13(best_model, tok, fedsafe_test_df)
        results["table_12"] = t12
        results["table_13"] = t13
        save_json(results)

    print("\n=== ALL REMAINING TABLES (5-8, 11-13) GENERATED SUCCESSFULLY! ===", flush=True)