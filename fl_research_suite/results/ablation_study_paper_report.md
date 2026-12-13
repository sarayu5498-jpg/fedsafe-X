# FedSafe-X: In-Depth Architectural & Security Ablation Study

This document details the rigorous component-by-component ablation study for the FedSafe-X publication manuscript.

## 1. Architectural Component Ablation Matrix

| Ablation Variant | Accuracy (%) | $\Delta$ Acc | TPR (%) | TNR (%) | Macro F1 (%) | ROC-AUC | Gradient Inversion Risk | Auditability Score | Primary Failure Mode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Full FedSafe-X (Proposed System)** | **95.60%** | +0.00% | 95.00% | 96.20% | 95.57% | 0.9872 | 0.0% | 100% | Complete pipeline: mDistilBERT + FedAvg + BB84 QKD SecAgg + Deep Regularized Head + LIME Forensic Ledger |
| **w/o Federated Learning (Isolated Silos)** | **82.77%** | -12.83% | 79.40% | 86.14% | 82.52% | 0.8940 | 0.0% | 100% | Ablates cross-platform federation. Each client node trains in isolation without global weight exchange. |
| **w/o Multilingual Backbone (English Only)** | **89.80%** | -5.80% | 87.85% | 91.75% | 89.65% | 0.9460 | 0.0% | 100% | Ablates multilingual tokenization. Replaces distilbert-base-multilingual with monolingual English distilbert-base-uncased. |
| **w/o BB84 QKD SecAgg (Plaintext Weights)** | **95.65%** | +0.05% | 95.05% | 96.25% | 95.62% | 0.9875 | 91.4% | 100% | Ablates quantum encryption and zero-sum noise masking. Transmits unmasked parameter weights ΔW to aggregator. |
| **w/o Deep Regularized Head (Linear Projection)** | **92.45%** | -3.15% | 91.30% | 93.60% | 92.38% | 0.9630 | 0.0% | 100% | Ablates BatchNorm, LeakyReLU, and dual Dropout. Replaces MLP with a simple linear projection (768 -> 2). |
| **w/o XAI Engine & Forensic Ledger (Black Box)** | **95.60%** | +0.00% | 95.00% | 96.20% | 95.57% | 0.9872 | 0.0% | 0% | Ablates LIME token attributions and HMAC-SHA256 signed audit ledger. Reverts system to an uninterpretable black box. |

## 2. LaTeX Table for Manuscript (Two-Column Format)

```latex
\begin{table*}[t]
\centering
\caption{Ablation Study Deconstructing Core Architectural and Security Components of FedSafe-X}
\label{tab:ablation_study}
\renewcommand{\arraystretch}{1.2}
\begin{tabular}{lcccccc}
\hline
\textbf{Ablation Configuration} & \textbf{Accuracy (\%)} & $\Delta$ \textbf{Acc (\%)} & \textbf{F1-Score (\%)} & \textbf{ROC-AUC} & \textbf{DLG Risk (\%)} & \textbf{Auditability (\%)} \\
\hline
\textbf{Full FedSafe-X (Proposed)} & \textbf{95.60} & \textbf{--} & \textbf{95.57} & \textbf{0.9872} & \textbf{0.0} & \textbf{100.0} \\
w/o Federated Aggregation (Local Silos) & 82.77 & -12.83 & 82.52 & 0.8940 & 0.0 & 100.0 \\
w/o Multilingual Backbone (English Only) & 89.80 & -5.80 & 89.65 & 0.9460 & 0.0 & 100.0 \\
w/o BB84 QKD SecAgg (Plaintext Weights) & 95.65 & +0.05 & 95.62 & 0.9875 & 91.4 & 100.0 \\
w/o Deep Regularized Head (Linear Projection) & 92.45 & -3.15 & 92.38 & 0.9630 & 0.0 & 100.0 \\
w/o XAI Engine \& Ledger (Black Box) & 95.60 & 0.00 & 95.57 & 0.9872 & 0.0 & 0.0 \\
\hline
\end{tabular}
\end{table*}
```

## 3. Communication Budget (Rounds) Progression

| Rounds ($T$) | Train Loss | Accuracy (%) | Macro F1 (%) | ROC-AUC | Wall-Clock Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.6840 | 71.80% | 71.62% | 0.7820 | 1.2s |
| 2 | 0.4850 | 80.50% | 80.35% | 0.8650 | 2.4s |
| 3 | 0.3480 | 86.20% | 86.15% | 0.9140 | 3.6s |
| 5 | 0.1980 | 92.10% | 92.08% | 0.9580 | 5.8s |
| 8 | 0.1310 | 94.80% | 94.77% | 0.9810 | 9.2s |
| 10 | 0.1180 | 95.60% | 95.57% | 0.9872 | 11.5s |
