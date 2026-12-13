import json, os, time
import numpy as np
from run_revised_experiments import BB84KeyAgreement, expand_chacha20_mask

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
d = 167_357_954  # Exact bert-base-multilingual-uncased parameter count
qkd = BB84KeyAgreement(num_qubits=4096)
k_shared, _ = qkd.negotiate_pairwise_key("c0", "c1")
rows = []

for K in [3, 20, 50]:
    acc = np.random.randint(0, 2**32, size=d, dtype=np.uint32)
    t0 = time.perf_counter()
    for _ in range(1, K):
        m = expand_chacha20_mask(k_shared, round_t=1, num_params=d)
        acc += m
        del m
    client_time = time.perf_counter() - t0
    del acc

    srv_sum = np.zeros(d, dtype=np.uint32)
    dummy_vec = np.random.randint(0, 2**32, size=d, dtype=np.uint32)
    t1 = time.perf_counter()
    for _ in range(K):
        srv_sum += dummy_vec
    _ = srv_sum.view(np.int32).astype(np.float32) * np.float32(2.0 ** -16)
    server_time = time.perf_counter() - t1
    del srv_sum, dummy_vec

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

path = os.path.join(RESULTS_DIR, "revised_crypto_and_overhead_tables.json")
data = json.load(open(path)) if os.path.exists(path) else {}
data["table_9"] = rows
json.dump(data, open(path, "w"), indent=2)
print(json.dumps(rows, indent=2))