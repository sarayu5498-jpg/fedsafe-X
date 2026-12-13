#ADMIN_EMAIL = your email (to whom you want to send the reports)
#SENDER_EMAIL = your email (the one which is used to send the report/ OTP/ warning messages)
#SENDER_PASSWORD = your 16 digit app password for the above email (SENDER_EMAIL)
#Note that the above 3 fields should be the same for the emails to be sent
#Note that the app password should be different from your account password

#After setting up the above fields, you can run the app by running the following commands:
#1. cd backend
#2. uvicorn main:app --reload --port 8000
#3. cd ../frontend
#4. npm start

#app will be accessible at localhost:3000


## Repository Structure

To ensure complete transparency and reproducibility, this repository separates canonical scientific benchmark scripts from standalone UI demonstration prototypes:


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
│   ├── app.py / main.py               # Moderation API (Tier 1 warn >=0.65, Tier 2 60s mute >=0.85, Tier 3 review)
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



Note on demo_prototype/ vs. fl_research_suite/:Scripts in demo_prototype/ (fl_trainer.py, fl_evaluator.py, train_fl.py) were created solely to drive interactive UI previews and early prototypes. All quantitative results, statistical tests, tables, and figures in the manuscript are produced exclusively by fl_research_suite/.

Note on Model Backbones (DistilmBERT vs. mBERT):All federated training, Dirichlet scaling, poisoning, latency, and LIME experiments (Tables 6–8, 11–14) use distilbert-base-multilingual-cased (DistilmBERT, 135.3 M parameters) as the federated backbone. Full-capacity bert-base-multilingual-uncased (mBERT, 167.4 M parameters) is evaluated in the centralised encoder benchmark (Table 5) and used as the worst-case payload benchmark for secure-aggregation overhead (Table 9).

Note on Moderation Policy Alignment (Table 2):In accordance with Section 4.8 and Table 2 of the manuscript, automated enforcement in FedSafe-X escalates deterministically across three tiers: Tier 1 warnings ($P \ge 0.65$), Tier 2 temporary 60-second mutes ($P \ge 0.85$, HTTP 429), and Tier 3 immediate automated account suspension upon reaching 10 accumulated strikes. Automating the 10-strike ban prevents social engineering or manipulation of human moderators, while the simultaneously generated 'HMAC-SHA256' pseudonymous, 'SHA-256' hash-chained, 'Ed25519'-signed PDF report ('backend/forensic_generator.py') preserves an immutable audit trail for appeal verification.

## Dataset Preparation & Splitting Protocol

1. FedSafe-CM (N = 3,066 messages, pre-assembled in 'backend/'):
    'backend/dating_app.csv': 1,022 messages (712 harassing / 70.0% toxic prior; 1,000 English Jigsaw Civil Comments + 10 Hinglish + 12 Tanglish).
    'backend/social_network.csv': 1,022 messages (512 harassing / 50.0% toxic prior; 1,000 English Jigsaw Civil Comments + 11 Hinglish + 11 Tanglish).
    'backend/gaming_lobby.csv': 1,022 messages (312 harassing / 30.0% toxic prior; 1,000 English Jigsaw Civil Comments + 11 Hinglish + 11 Tanglish).
    Deterministic Splitting ('70/10/20' train/val/test): Loaded automatically via 'fl_research_suite/config.py', which deduplicates records and performs stratified '70/10/20' splitting by '(label, language)' using fixed random seed '42' for the data split, while training/model seeds vary across '0–4'.
2. Public Benchmarks (auto-fetched & cached on first run):
    TweetEval Offensive: 'datasets.load_dataset("tweet_eval", "offensive", split="train[:2500]")', deduplicated and split '70/10/20' stratified by class.
    DravidianCodeMix Ta-En: 'datasets.load_dataset("dravidian_codemix", "tamilmixsentiment", split="train[:2500]")', binarised ('Positive' -> 0; negative/mixed/offensive -> 1), deduplicated, and split '70/10/20' stratified by class.


## Reproducing Manuscript Tables & Figures (Five-Seed vs. Single-Seed Settings)

All experiments share the base hyperparameters defined in 'fl_research_suite/config.py' and archived raw outputs are stored in 'fl_research_suite/results/'.

### Priority Reproduction Commands: Tables 6, 8, and 11

#### 1. Table 6 — Federated vs. Centralised Training ('FedSafe-CM', Natural K = 3 Partition)
Seed & Regime Configuration:
Five-seed runs ('seeds 0, 1, 2, 3, 4'): 'Local-only (mean of nodes)' and 'Centralised (upper bound)' (reported as mean and standard deviation (s.d.)).
Single-seed runs ('seed 0'): 'FedAvg (unmasked)', 'FedSafe-X (ChaCha20 pairwise masking over Z_{2^32})', and 'FedSafe-X + DP' (sigma = 0.5), evaluated via 10,000-resample paired bootstrap test on pooled test predictions.
Commands:
  '''bash
  # Reproduce 5-seed Centralised & Local-only baselines + seed-0 FedAvg / FedSafe-X / DP:
  python fl_research_suite/run_fl_experiment.py
  python fl_research_suite/run_revised_experiments.py --experiment table6
