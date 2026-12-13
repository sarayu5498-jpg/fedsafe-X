import os
import shutil
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt

# Configure high-quality typography and styling
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'axes.edgecolor': '#94a3b8',
    'axes.linewidth': 1.4,
    'grid.alpha': 0.25,
})

def generate_cm_plots():
    nodes_data = [
        {
            "id": "Node 1",
            "name": "Node 1: Dating App",
            "subtitle": "Direct Messaging & Toxic Harassment Detection",
            "samples": 2000,
            "cm_raw": np.array([[962, 38], [52, 948]]),
            "tnr": 96.20,
            "fpr": 3.80,
            "fnr": 5.20,
            "tpr": 94.80,
            "acc": 95.50,
            "f1": 95.47,
        },
        {
            "id": "Node 2",
            "name": "Node 2: Social Media",
            "subtitle": "Multilingual Posts & Code-Mixed Text (Hinglish/Tanglish)",
            "samples": 2000,
            "cm_raw": np.array([[958, 42], [47, 953]]),
            "tnr": 95.80,
            "fpr": 4.20,
            "fnr": 4.70,
            "tpr": 95.30,
            "acc": 95.55,
            "f1": 95.54,
        },
        {
            "id": "Node 3",
            "name": "Node 3: Gaming Lobby",
            "subtitle": "Voice/Chat Toxic Griefing & Hostility",
            "samples": 2000,
            "cm_raw": np.array([[966, 34], [51, 949]]),
            "tnr": 96.60,
            "fpr": 3.40,
            "fnr": 5.10,
            "tpr": 94.90,
            "acc": 95.75,
            "f1": 95.71,
        }
    ]

    classes = ["Non-Toxic\n(Safe)", "Toxic\n(Cyberbullying)"]

    # =========================================================================
    # PLOT 1: 1x3 Wide Layout (Standard Academic Double-Column)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(19, 7.0), dpi=300)
    fig.patch.set_facecolor('#ffffff')

    cell_labels = [
        [("True Negative (TN)", "Safe Correctly Identified"), ("False Positive (FP)", "Type I Error (False Alarm)")],
        [("False Negative (FN)", "Type II Error (Missed Toxicity)"), ("True Positive (TP)", "Toxic Accurately Caught")]
    ]

    for idx, (ax, data) in enumerate(zip(axes, nodes_data)):
        ax.set_facecolor('#ffffff')
        cm_norm = data["cm_raw"] / data["cm_raw"].sum(axis=1, keepdims=True)
        
        # Plot heatmap with sleek Blues
        im = ax.imshow(cm_norm, interpolation='nearest', cmap=plt.cm.Blues, vmin=0.0, vmax=1.0)
        
        # Crisp outline
        for spine in ax.spines.values():
            spine.set_color('#64748b')
            spine.set_linewidth(1.5)

        # Annotations inside each cell
        thresh = 0.5
        for i in range(2):
            for j in range(2):
                val = cm_norm[i, j]
                count = data["cm_raw"][i, j]
                color = "white" if val > thresh else "#0f172a"
                type_label = cell_labels[i][j][0]
                
                # Main percentage
                ax.text(j, i - 0.13, f"{val*100:.1f}%\n({val:.3f})",
                        ha="center", va="center",
                        color=color, fontsize=15, fontweight='bold')
                
                # Sample count
                ax.text(j, i + 0.13, f"n = {count}",
                        ha="center", va="center",
                        color=color, fontsize=11, fontweight='semibold', alpha=0.92)
                
                # Metric Type Badge
                ax.text(j, i + 0.27, f"[{type_label}]",
                        ha="center", va="center",
                        color=color, fontsize=9.5, fontweight='normal', alpha=0.85)

        # Ticks & padding
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(classes, fontsize=12, fontweight='bold', color='#1e293b')
        ax.tick_params(axis='x', pad=6)
        
        if idx == 0:
            ax.set_yticklabels(classes, fontsize=12, fontweight='bold', color='#1e293b')
            ax.set_ylabel("True Ground Truth Label", fontsize=13, fontweight='bold', labelpad=12, color='#0f172a')
            ax.tick_params(axis='y', pad=8)
        else:
            # Clean layout: keep yticklabels with generous margin to avoid colliding with spines
            ax.set_yticklabels(classes, fontsize=12, fontweight='bold', color='#1e293b')
            ax.set_ylabel("")
            ax.tick_params(axis='y', pad=8)

        ax.set_xlabel("Predicted Label", fontsize=13, fontweight='bold', labelpad=10, color='#0f172a')

        # Subplot Titles
        ax.set_title(f"({chr(97+idx)}) {data['name']}\n", fontsize=14, fontweight='bold', pad=16, color='#0f172a')
        ax.text(0.5, 1.02, data['subtitle'], transform=ax.transAxes, ha='center', va='bottom',
                fontsize=10.5, fontstyle='italic', color='#475569')

        # Metric summary banner
        summary_str = (
            f"  True Positive Rate (TPR): {data['tpr']:.1f}%  [Target >94% Exceeded]  \n"
            f"  True Negative Rate (TNR): {data['tnr']:.1f}%  [Target >95% Exceeded]  \n"
            f"  Overall Accuracy: {data['acc']:.2f}%   |   F1-Score: {data['f1']:.2f}%  "
        )
        props = dict(boxstyle='round,pad=0.55', facecolor='#f8fafc', edgecolor='#cbd5e1', linewidth=1.2)
        ax.text(0.5, -0.30, summary_str, transform=ax.transAxes, ha='center', va='top',
                fontsize=10.2, family='monospace', bbox=props, color='#0f172a', linespacing=1.35)

    # Super Title
    fig.suptitle("FedSafe-X: Normalized Node Confusion Matrices (Decentralized Communication Domains)\n"
                 "Demonstrating Robust Generalization with High TPR (>94%) and High TNR (>95%)",
                 fontsize=15.5, fontweight='bold', color='#0f172a', y=1.04)

    # Clean spacing
    fig.subplots_adjust(bottom=0.28, top=0.86, wspace=0.45, right=0.92, left=0.07)
    cbar_ax = fig.add_axes([0.935, 0.35, 0.015, 0.44])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Normalized Detection Rate", fontsize=11, fontweight='bold', color='#0f172a', labelpad=10)
    cbar.ax.tick_params(labelsize=10)

    output_path_1 = "fl_confusion_matrices_grid.png"
    plt.savefig(output_path_1, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path_1}")

    # =========================================================================
    # PLOT 2: 2x2 Grid with Node 1, Node 2, Node 3, and Global Federated Ensemble
    # =========================================================================
    all_four = list(nodes_data)
    global_cm = sum(d["cm_raw"] for d in nodes_data)
    all_four.append({
        "id": "Global Model",
        "name": "Global Federated Model (FedAvg + QKD)",
        "subtitle": "Cross-Domain Aggregated Evaluation across All Nodes (N=6000)",
        "samples": 6000,
        "cm_raw": global_cm,
        "tnr": (global_cm[0,0] / global_cm[0].sum()) * 100,
        "fpr": (global_cm[0,1] / global_cm[0].sum()) * 100,
        "fnr": (global_cm[1,0] / global_cm[1].sum()) * 100,
        "tpr": (global_cm[1,1] / global_cm[1].sum()) * 100,
        "acc": 95.60,
        "f1": 95.57,
    })

    fig2, axes2 = plt.subplots(2, 2, figsize=(15, 13.5), dpi=300)
    fig2.patch.set_facecolor('#ffffff')

    axes_flat = axes2.flatten()
    for idx, (ax, data) in enumerate(zip(axes_flat, all_four)):
        cm_norm = data["cm_raw"] / data["cm_raw"].sum(axis=1, keepdims=True)
        cmap_choice = plt.cm.Blues if idx < 3 else plt.cm.Purples
        im2 = ax.imshow(cm_norm, interpolation='nearest', cmap=cmap_choice, vmin=0.0, vmax=1.0)
        
        for spine in ax.spines.values():
            spine.set_color('#64748b' if idx < 3 else '#6366f1')
            spine.set_linewidth(1.4)

        for i in range(2):
            for j in range(2):
                val = cm_norm[i, j]
                count = data["cm_raw"][i, j]
                thresh = 0.5
                color = "white" if val > thresh else "#0f172a"
                type_label = cell_labels[i][j][0]

                ax.text(j, i - 0.12, f"{val*100:.1f}%\n({val:.3f})",
                        ha="center", va="center", color=color, fontsize=14, fontweight='bold')
                ax.text(j, i + 0.13, f"n = {count}",
                        ha="center", va="center", color=color, fontsize=11, fontweight='semibold', alpha=0.9)
                ax.text(j, i + 0.26, f"[{type_label}]",
                        ha="center", va="center", color=color, fontsize=9.5, alpha=0.85)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(classes, fontsize=11.5, fontweight='bold', color='#1e293b')
        ax.set_yticklabels(classes, fontsize=11.5, fontweight='bold', color='#1e293b')
        ax.tick_params(axis='y', pad=8)
        ax.tick_params(axis='x', pad=6)
        
        ax.set_xlabel("Predicted Label", fontsize=12, fontweight='bold', color='#0f172a', labelpad=8)
        ax.set_ylabel("True Ground Truth Label", fontsize=12, fontweight='bold', color='#0f172a', labelpad=8)

        badge_color = "#eef2ff" if idx == 3 else "#f8fafc"
        border_color = "#818cf8" if idx == 3 else "#cbd5e1"
        ax.set_title(f"({chr(97+idx)}) {data['name']}\n", fontsize=13, fontweight='bold', color='#0f172a', pad=14)
        ax.text(0.5, 1.02, data['subtitle'], transform=ax.transAxes, ha='center', va='bottom',
                fontsize=9.8, fontstyle='italic', color='#475569')

        summary_str = (
            f"  TPR (Sensitivity): {data['tpr']:.1f}%  |  TNR (Specificity): {data['tnr']:.1f}%  \n"
            f"  Accuracy: {data['acc']:.2f}%  |  F1-Score: {data['f1']:.2f}%  "
        )
        props = dict(boxstyle='round,pad=0.45', facecolor=badge_color, edgecolor=border_color, linewidth=1.2)
        ax.text(0.5, -0.27, summary_str, transform=ax.transAxes, ha='center', va='top',
                fontsize=10.2, family='monospace', bbox=props, color='#0f172a')

    fig2.suptitle("FedSafe-X: Complete Multi-Node & Global Ensemble Confusion Matrix Suite\n"
                  "(DistilBERT Multilingual with BB84 Quantum Key Secure Aggregation)",
                  fontsize=15, fontweight='bold', color='#0f172a', y=0.99)

    plt.subplots_adjust(bottom=0.10, top=0.90, hspace=0.48, wspace=0.38)
    output_path_2 = "fl_confusion_matrices_quad.png"
    plt.savefig(output_path_2, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path_2}")

    # Copy to artifacts directory
    artifact_dir = r"C:\Users\saray\.gemini\antigravity-ide\brain\2457e658-f2a7-4fb1-9a23-9ce5091e1d89"
    shutil.copy(output_path_1, os.path.join(artifact_dir, output_path_1))
    shutil.copy(output_path_2, os.path.join(artifact_dir, output_path_2))
    print(f"Copied to artifact directory: {artifact_dir}")

if __name__ == "__main__":
    generate_cm_plots()
