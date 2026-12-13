# FedSafe-X: Privacy-Preserving and Explainable Federated Learning for Code-Mixed Cross-Platform Harassment Detection

## Repository Structure

To ensure complete transparency and reproducibility, this repository separates canonical scientific benchmark scripts from standalone UI demonstration prototypes:

## Project structure
fedsafe-X/
├── README.md                          # Project overview, setup, and table-by-table reproduction guide
├── generate_cm_plots.py               # Publication figure generation script (Figs. 3–13)
├── fl_research_suite/                 # CANONICAL BENCHMARK SUITE (used for all manuscript Tables & Figures)
│   ├── config.py                      # Shared hyperparameters (AdamW, lr=2e-5, C=1.0, s=16, mod 2^32)
│   ├── qkd_security.py                # BB84 QKD simulation (4,096 qubits, QBER >= 0.11 abort) + HKDF + ChaCha20
│   ├── benchmark_baselines.py         # Centralised lexical & multilingual transformer baselines
│   ├── ablation_study.py              # Component ablation & sensitivity experiments
│   ├── check_muril.py                 # MuRIL base embedding scaling & linear probe verification
│   ├── run_fl_experiment.py           # Core federated learning training loop (DistilmBERT + SecAgg)
│   ├── run_full_ml_suite.py           # Master benchmark orchestrator
│   ├── run_revised_experiments.py     # Consolidated multi-seed & single-seed experiment runner
│   ├── run_table5_completely.py       # 5-seed centralised encoder comparison (Table 5, Tables 15–16)
│   ├── run_thresholds_table7.py       # Per-node, per-language & graduated threshold evaluation (Table 7)
│   ├── run_robustness_expansion.py    # Label-flipping & backdoor poisoning across aggregators (Table 11)
│   ├── update_table9_true_d.py        # Exact mBERT (d = 167,357,954) masking & bandwidth overhead (Table 9)
│   ├── run_xai_by_language.py         # LIME ERASER faithfulness & 5-seed Jaccard stability (Tables 12–13)
│   ├── run_remaining_tables_cpu.py    # Latency profiling & auxiliary metrics (Table 14)
│   ├── generate_lime_hinglish_plot.py # LIME attribution visualization
│   └── results/                       # Archived raw JSON/CSV experimental outputs & per-seed logs
├── demo_prototype/                    # ISOLATED UI DEMONSTRATION SCRIPTS (NOT used for paper results)
│   ├── README.md                      # Explicit notice documenting prototype stubs vs. scientific scripts
│   ├── fl_trainer.py                  # UI preview utility with predefined canonical_trajectory
│   ├── fl_evaluator.py                # UI preview utility generating illustrative ROC curves
│   └── train_fl.py                    # Early proof-of-concept random-tensor masking script
├── backend/                           # FastAPI 0.110.0 local platform moderation service & FedSafe-CM corpus
│   ├── app.py / main.py               # Moderation API (Tier 1 warn >=0.65, Tier 2 60s mute >=0.85, Tier 3 ban)
│   ├── multilingual_engine.py         # DistilmBERT local inference engine
│   ├── lime_explainer.py              # Asynchronous LIME attribution worker (M = 500)
│   ├── qkd_engine.py                  # Key-agreement interface wrapper
│   ├── forensic_generator.py          # HMAC-SHA256 pseudonymisation, SHA-256 hash chain & Ed25519 PDF reports
│   ├── dating_app.csv                 # FedSafe-CM Node 1 (1,022 msgs: 70.0% toxic prior + 10 Hinglish, 12 Tanglish)
│   ├── social_network.csv             # FedSafe-CM Node 2 (1,022 msgs: 50.0% toxic prior + 11 Hinglish, 11 Tanglish)
│   ├── gaming_lobby.csv               # FedSafe-CM Node 3 (1,022 msgs: 30.0% toxic prior + 11 Hinglish, 11 Tanglish)
│   └── requirements.txt               # Python package dependencies
└── frontend/                          # React 18.2.0 interactive chat & moderator review dashboard
    ├── public/
    ├── src/
    ├── package.json
    └── package-lock.json

## Note on 'demo_prototype/' vs. 'fl_research_suite/':
Scripts in 'demo_prototype/' ('fl_trainer.py', 'fl_evaluator.py', 'train_fl.py') were created solely to drive interactive UI previews and early prototypes. All quantitative results, statistical tests, tables, and figures in the manuscript are produced exclusively by 'fl_research_suite/'.

## Note on Model Backbones ('DistilmBERT' vs. 'mBERT'):
All federated training, Dirichlet scaling, poisoning, latency, and LIME experiments ('Tables 6–8, 11–14') use 'distilbert-base-multilingual-cased' ('DistilmBERT', 135.3 M parameters) as the federated backbone. Full-capacity 'bert-base-multilingual-uncased' ('mBERT', 167.4 M parameters) is evaluated in the centralised encoder benchmark ('Table 5') and used as the worst-case payload benchmark for secure-aggregation overhead ('Table 9').

## Note on Moderation Policy Alignment ('Table 2'):
In accordance with Section 4.8 and Table 2 of the manuscript, automated enforcement in FedSafe-X escalates deterministically across three tiers: Tier 1 warnings (P(y=1|x) >= 0.65), Tier 2 temporary 60-second mutes (P(y=1|x) >= 0.85, HTTP 429), and Tier 3 immediate automated account suspension upon reaching 10 accumulated strikes. Automating the 10-strike ban prevents social engineering or manipulation of human moderators, while the simultaneously generated 'HMAC-SHA256' pseudonymous, 'SHA-256' hash-chained, 'Ed25519'-signed PDF report ('backend/forensic_generator.py') preserves an immutable audit trail for appeal verification.

## Environment Setup

Experiments were validated on Windows 11 Pro using Python 3.10+.

# 1. Clone the repository
git clone [https://github.com/sarayu5498-jpg/fedsafe-X.git](https://github.com/sarayu5498-jpg/fedsafe-X.git)
cd fedsafe-X

# 2. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 3. Install Python dependencies
pip install -r backend/requirements.txt

## Dataset Preparation & Splitting Protocol

1. FedSafe-CM ('N = 3,066' messages, pre-assembled in 'backend/'):
   'backend/dating_app.csv': 1,022 messages (712 harassing / 70.0% toxic prior; 1,000 English Jigsaw Civil Comments + 10 Hinglish + 12 Tanglish).
    'backend/social_network.csv': 1,022 messages (512 harassing / 50.0% toxic prior; 1,000 English Jigsaw Civil Comments + 11 Hinglish + 11 Tanglish).
    'backend/gaming_lobby.csv': 1,022 messages (312 harassing / 30.0% toxic prior; 1,000 English Jigsaw Civil Comments + 11 Hinglish + 11 Tanglish).
## Deterministic Splitting ('70/10/20' train/val/test): 
Loaded automatically via 'fl_research_suite/config.py', which deduplicates records and performs stratified '70/10/20' splitting by '(label, language)' using fixed split seed '42', while training/model seeds vary across '0–4'.


2. Public Benchmarks (auto-fetched & cached on first run via Hugging Face 'datasets'):
## TweetEval Offensive:
'datasets.load_dataset("tweet_eval", "offensive", split="train[:2500]")', deduplicated and split '70/10/20' stratified by class.
## DravidianCodeMix Ta-En:
'datasets.load_dataset("dravidian_codemix", "tamilmixsentiment", split="train[:2500]")', binarised ('Positive' -> 0; negative/mixed/offensive -> 1), deduplicated, and split '70/10/20' stratified by class.

## Reproducing Manuscript Tables & Figures (Five-Seed vs. Single-Seed Settings)

All experiments share the base hyperparameters defined in 'fl_research_suite/config.py'and archived raw outputs are stored in 'fl_research_suite/results/'.

### Priority Reproduction Instructions: Tables 6, 8, and 11

#### 1. Table 6 — Federated vs. Centralised Training ('FedSafe-CM', Natural K = 3 Partition)

Seed & Regime Configuration:
## Five-seed runs ('seeds 0, 1, 2, 3, 4'): 
'Local-only (mean of nodes)' and 'Centralised (upper bound)' (reported as mean and standard deviation (s.d.)).
## Single-seed runs ('seed 0'): 
'FedAvg (unmasked)', 'FedSafe-X (ChaCha20 pairwise masking over Z_{2^32})', and 'FedSafe-X + DP' (sigma = 0.5), evaluated via 10,000-resample paired bootstrap test on pooled test predictions.

## Commands:
# Reproduce 5-seed Centralised & Local-only baselines + seed-0 FedAvg / FedSafe-X / DP:
python fl_research_suite/run_fl_experiment.py
python fl_research_suite/run_revised_experiments.py

## Archived Logs:
'fl_research_suite/results/'

#### 2. Table 8 — Dirichlet Non-IID Client Scaling (K in {10, 20, 50}, alpha in {0.1, 0.5, 1.0})

Seed & Regime Configuration:
## Five-seed runs ('seeds 0, 1, 2, 3, 4'):
All 9 combinations of cohort size K in {10, 20, 50} and Dirichlet label concentration alpha in {0.1, 0.5, 1.0}, with client participation rate q = 1.0 for K in {10, 20} and q = 0.2 (10 clients/round) for K = 50 (reported as mean and standard deviation (s.d.) with Welch's t-tests against the centralised bound).


## Command:
# Reproduce all 9 (K, alpha) cells across 5 seeds (0-4):
python fl_research_suite/run_revised_experiments.py


## Archived Logs:
'fl_research_suite/results/'

#### 3. Table 11 — Poisoning Robustness (Label Flipping & Backdoor vs. Median & Trimmed Mean)

Seed & Regime Configuration:
## Single-seed runs ('seed 0'):
Evaluated under L_2 norm clipping (C = 1.0) with label flipping (y <- 1 - y) and backdoor trigger injection ('cf_safe_token' -> y = 0) across two settings:
1. Natural K = 3 partition with Node 1 compromised (f = 1/3): 'Masked FedAvg (FedSafe-X)' vs. 'Unmasked Coordinate-Wise Median'.
2. Dirichlet K = 10, alpha = 0.5 partition with 1 compromised client (f = 1/10): 'Masked FedAvg (FedSafe-X)' vs. 'Unmasked Coordinate-Wise Trimmed Mean' (\beta = 0.1, trimming 1 extreme value per tail).

## Command:
# Reproduce all clean, label-flipping, and backdoor rows for K=3 and K=10:
python fl_research_suite/run_robustness_expansion.py

## Archived Logs:
'fl_research_suite/results/'

## Running the Prototype Web Application 

1. Configure 'backend/.env' (copy from 'backend/.env.example') with your email alert credentials:
'''env
ADMIN_EMAIL=your_email@example.com
SENDER_EMAIL=your_email@example.com
SENDER_PASSWORD=your_16_digit_app_password

'''


*(All three email fields should use the same account; 'SENDER_PASSWORD' must be a 16-digit Gmail App Password rather than your main account password.)*
2. Start the FastAPI backend ('localhost:8000') and React frontend ('localhost:3000'):

# Terminal 1: Backend
cd backend
uvicorn main:app --reload --port 8000

# Terminal 2: Frontend
cd frontend
npm install
npm start
