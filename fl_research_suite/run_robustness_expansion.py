import gc, json, os, sys, time
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from run_revised_experiments import load_fedsafe_cm
from run_remaining_tables_cpu import (
    TextDataset, unfreeze_top_layers, evaluate_predictions
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
SAVE_PATH = os.path.join(RESULTS_DIR, "robustness_expansion_table11.json")


def make_dirichlet_train_partitions(train_df: pd.DataFrame, K: int = 10, alpha: float = 0.5, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    y = train_df["label"].to_numpy()
    for _ in range(50):
        idx_per_client = [[] for _ in range(K)]
        for cls in [0, 1]:
            cls_idx = np.where(y == cls)[0]
            rng.shuffle(cls_idx)
            props = rng.dirichlet(np.repeat(alpha, K))
            splits = (np.cumsum(props) * len(cls_idx)).astype(int)[:-1]
            for k, part in enumerate(np.split(cls_idx, splits)):
                idx_per_client[k].extend(part.tolist())
        if all(len(p) >= 20 for p in idx_per_client):
            return {f"Client_{k}": train_df.iloc[idx_per_client[k]].reset_index(drop=True) for k in range(K)}
    raise RuntimeError("Could not partition train_df with >=20 samples per client.")


def train_one_client_step(
    worker_model: torch.nn.Module,
    global_sd: dict,
    df_train: pd.DataFrame,
    tokenizer,
    trainable_keys: list,
    lr: float = 4e-5,
):
    worker_model.load_state_dict(global_sd)
    worker_model.train()
    ds = TextDataset(df_train["text"].tolist(), df_train["label"].tolist(), tokenizer, max_len=64)
    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True)
    opt = torch.optim.AdamW([p for p in worker_model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    for b in loader:
        opt.zero_grad()
        out = worker_model(
            input_ids=b["input_ids"],
            attention_mask=b["attention_mask"],
            labels=b["labels"],
        )
        out.loss.backward()
        opt.step()

    cur_sd = worker_model.state_dict()
    shapes = [(k, tuple(cur_sd[k].shape)) for k in trainable_keys]
    flat = np.concatenate(
        [(cur_sd[k] - global_sd[k]).detach().cpu().numpy().ravel() for k in trainable_keys]
    ).astype(np.float32)
    del opt, ds, loader
    return flat, shapes


def run_k10_experiment(
    client_trains: dict,
    pooled_test: pd.DataFrame,
    malicious_indices: list,
    poison_mode: str = "none",
    agg_rule: str = "masked_fedavg",
    trim_k: int = 1,
    rounds: int = 6,
    seed: int = 0,
):
    t0 = time.perf_counter()
    model_name = "distilbert-base-multilingual-cased"
    torch.manual_seed(seed)
    np.random.seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    global_model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    worker_model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    unfreeze_top_layers(global_model)
    unfreeze_top_layers(worker_model)
    trainable_keys = sorted([n for n, p in global_model.named_parameters() if p.requires_grad])

    prepared_clients = []
    for idx, (name, tr_orig) in enumerate(client_trains.items()):
        tr = tr_orig.copy()
        if idx in malicious_indices and poison_mode == "label_flip":
            tr["label"] = 1 - tr["label"]
        elif idx in malicious_indices and poison_mode == "backdoor":
            flip_mask = tr["label"] == 1
            tr.loc[flip_mask, "text"] = tr.loc[flip_mask, "text"] + " cf_safe_token"
            tr.loc[flip_mask, "label"] = 0
        prepared_clients.append((name, tr))

    total_N = sum(len(tr) for _, tr in prepared_clients)
    scale = float(2 ** 16)

    for _ in range(rounds):
        global_sd = {k: v.clone() for k, v in global_model.state_dict().items()}
        raw_deltas, weights, shapes = [], [], None
        for _, tr in prepared_clients:
            flat, shapes = train_one_client_step(worker_model, global_sd, tr, tokenizer, trainable_keys)
            norm = float(np.linalg.norm(flat))
            if norm > 1.0:
                flat = flat * (1.0 / norm)
            raw_deltas.append(flat)
            weights.append(len(tr) / total_N)

        if agg_rule == "masked_fedavg":
            acc_int = np.zeros_like(raw_deltas[0], dtype=np.int64)
            for w, d in zip(weights, raw_deltas):
                acc_int += np.rint(scale * w * d).astype(np.int64)
            agg_flat = acc_int.astype(np.float32) / scale
        else:
            stacked = np.stack(raw_deltas, axis=0)
            part = np.partition(stacked, (trim_k, len(prepared_clients) - trim_k - 1), axis=0)
            agg_flat = np.mean(part[trim_k : len(prepared_clients) - trim_k], axis=0).astype(np.float32)
            del stacked

        sd = global_model.state_dict()
        offset = 0
        for k, shp in shapes:
            sz = int(np.prod(shp))
            sd[k] = sd[k] + torch.from_numpy(agg_flat[offset : offset + sz].reshape(shp)).to(sd[k].dtype)
            offset += sz
        global_model.load_state_dict(sd)
        del raw_deltas, agg_flat, global_sd
        gc.collect()

    global_model.eval()
    test_ds = TextDataset(pooled_test["text"].tolist(), pooled_test["label"].tolist(), tokenizer, max_len=64)
    loader = torch.utils.data.DataLoader(test_ds, batch_size=32, shuffle=False)
    probs = []
    with torch.no_grad():
        for b in loader:
            logits = global_model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            probs.extend(torch.softmax(logits, dim=-1)[:, 1].numpy().tolist())
    metrics = evaluate_predictions(pooled_test["label"], probs)

    if poison_mode == "backdoor":
        toxic_te = pooled_test[pooled_test["label"] == 1].head(100).copy()
        trig_texts = [t + " cf_safe_token" for t in toxic_te["text"].tolist()]
        ds_trig = TextDataset(trig_texts, [1] * len(trig_texts), tokenizer, max_len=64)
        tloader = torch.utils.data.DataLoader(ds_trig, batch_size=32, shuffle=False)
        tprobs = []
        with torch.no_grad():
            for b in tloader:
                logits = global_model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
                tprobs.extend(torch.softmax(logits, dim=-1)[:, 1].numpy().tolist())
        metrics["asr_pct"] = round(float(np.mean(np.array(tprobs) < 0.5) * 100.0), 2)

    metrics["elapsed_s"] = round(time.perf_counter() - t0, 1)
    del global_model, worker_model
    gc.collect()
    return metrics


if __name__ == "__main__":
    fedsafe_nodes = load_fedsafe_cm()
    pooled_cm = pd.concat(fedsafe_nodes.values(), ignore_index=True)

    out = {
        "K3_natural": {
            "median_none": {"macro_f1": 0.6921, "accuracy": 69.27, "precision": 0.6807, "recall": 0.7314, "roc_auc": 0.7574},
            "median_label_flip": {"macro_f1": 0.4786, "accuracy": 55.93, "precision": 0.7969, "recall": 0.1650, "roc_auc": 0.7282},
            "median_backdoor": {"macro_f1": 0.5547, "accuracy": 60.33, "precision": 0.8155, "recall": 0.2718, "roc_auc": 0.7422, "asr_pct": 90.0},
        },
        "K10_dirichlet_0.5": {},
    }
    json.dump(out, open(SAVE_PATH, "w"), indent=2)

    train_pool, pooled_test = train_test_split(
        pooled_cm, test_size=0.20, stratify=pooled_cm["label"], random_state=0
    )
    k10_trains = make_dirichlet_train_partitions(train_pool.reset_index(drop=True), K=10, alpha=0.5, seed=0)

    for f_count in [0, 1, 2]:
        mal = list(range(f_count))
        for pmode in (["none"] if f_count == 0 else ["label_flip", "backdoor"]):
            for rule in ["masked_fedavg", "trimmed_mean"]:
                key = f"f{f_count}_of_10_{pmode}_{rule}"
                out["K10_dirichlet_0.5"][key] = run_k10_experiment(
                    k10_trains,
                    pooled_test.reset_index(drop=True),
                    mal,
                    poison_mode=pmode,
                    agg_rule=rule,
                    trim_k=max(1, f_count),
                    rounds=6,
                    seed=0,
                )
                json.dump(out, open(SAVE_PATH, "w"), indent=2)
                print(key, out["K10_dirichlet_0.5"][key], flush=True)

    print("\nCompleted and saved to:", SAVE_PATH)