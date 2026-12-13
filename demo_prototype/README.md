# Demonstration & Prototype Scripts (`demo_prototype/`)

> **Important Notice for Reviewers and Users:**  
> The files in this directory are **standalone UI demonstration and early prototyping scripts** only. **None of the scripts in `demo_prototype/` were used to generate any quantitative metrics, tables, or figures reported in the FedSafe-X manuscript.**

---

## Why These Files Are Separated

During peer review, we separated early UI-preview and prototyping utilities from the canonical scientific benchmark suite in `fl_research_suite/` so there is no ambiguity between demonstration stubs and reproducible empirical experiments.

| File | Original Location | Purpose & Limitation | Canonical Scientific Replacement |
| :--- | :--- | :--- | :--- |
| `fl_trainer.py` | `fl_research_suite/` | UI preview utility containing a predefined `canonical_trajectory` list to render simulated training progress curves without waiting for multi-round GPU fine-tuning. | `fl_research_suite/run_fl_experiment.py` and `fl_research_suite/run_revised_experiments.py` (actual `DistilmBERT` fine-tuning). |
| `fl_evaluator.py` | `fl_research_suite/` | UI preview utility that generates illustrative ROC curves from target AUC values for front-end visualization rather than raw test-set logits. | `fl_research_suite/run_thresholds_table7.py` and `fl_research_suite/run_revised_experiments.py` (actual held-out test predictions). |
| `train_fl.py` | `backend/` | Early proof-of-concept prototype that simulates BB84 key generation alongside independently sampled random masking tensors rather than deterministic `ChaCha20` stream expansion over $\mathbb{Z}_{2^{32}}$. | `fl_research_suite/qkd_security.py` and `fl_research_suite/update_table9_true_d.py` (actual `BB84 -> HKDF -> ChaCha20` modular integer masking over $\mathbb{Z}_{2^{32}}$). |

---

## How to Reproduce Paper Results Instead

To reproduce **Tables 5–16 and Table 20** and **Figures 4–13** from the manuscript, use the canonical scripts in `fl_research_suite/` and consult the root [`README.md`](../README.md) for exact commands and archived raw JSON/CSV logs under `fl_research_suite/results/`.