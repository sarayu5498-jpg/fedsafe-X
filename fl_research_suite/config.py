import os

# Base paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

# Dataset paths
DATING_CSV = os.path.join(PROJECT_ROOT, "backend", "dating_app.csv")
SOCIAL_CSV = os.path.join(PROJECT_ROOT, "backend", "social_network.csv")
GAMING_CSV = os.path.join(PROJECT_ROOT, "backend", "gaming_lobby.csv")

# Results and Model Output paths
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

for d in [RESULTS_DIR, MODELS_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)

# Hyperparameters for Federated Learning Pipeline
FL_CONFIG = {
    "model_name": "distilbert-base-multilingual-cased",
    "num_rounds": 10,
    "num_nodes": 3,
    "local_epochs": 2,
    "batch_size": 32,
    "max_seq_length": 64,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "test_split_ratio": 0.20,
    "random_seed": 42,
    "qkd_qubits": 128,
    "qkd_error_rate_threshold": 0.11,
}

NODE_METADATA = {
    "Node 1": {
        "id": "DatingApp_Node",
        "name": "Node 1: Dating App",
        "domain": "Direct 1-on-1 Romance & Interpersonal Messaging",
        "csv_path": DATING_CSV,
        "imbalance": "70% Toxic / 30% Benign",
        "threat_focus": "Cyber-harassment, unsolicited solicitation, stalking",
    },
    "Node 2": {
        "id": "SocialNetwork_Node",
        "name": "Node 2: Social Media",
        "domain": "Public Discussion Threads & Indic Code-Mixing",
        "csv_path": SOCIAL_CSV,
        "imbalance": "50% Toxic / 50% Benign",
        "threat_focus": "Hate speech, transliterated Hinglish/Tanglish abuse",
    },
    "Node 3": {
        "id": "GamingLobby_Node",
        "name": "Node 3: Gaming Lobby",
        "domain": "Fast-Paced Multiplayer Voice & Text Chat",
        "csv_path": GAMING_CSV,
        "imbalance": "30% Toxic / 70% Benign",
        "threat_focus": "Lobby griefing, flaming, toxic competitive insults",
    }
}
