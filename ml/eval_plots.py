"""Evaluation visualization utilities for SVM experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

PALETTE_SCENARIOS = ["#1d4ed8", "#0f766e", "#b45309"]
PALETTE_KERNELS = {
    "LINEAR": "#1d4ed8",
    "POLY": "#0f766e",
    "RBF": "#b45309",
    "SIGMOID": "#7c3aed",
}


def _configure_style() -> None:
    style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
    plt.style.use(style)


def plot_kernel_comparison(
    experiment_rows: Sequence[Dict[str, Any]],
    output_path: Path,
) -> Path:
    """Save grouped bar chart comparing accuracy across 4 SVM kernels and 3 splits."""
    _configure_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_exp = pd.DataFrame(experiment_rows)

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=140)
    sns.barplot(
        data=df_exp,
        x="Kernel SVM",
        y="Akurasi",
        hue="Skenario Split",
        palette=PALETTE_SCENARIOS,
        ax=ax,
        edgecolor="#0f172a",
        linewidth=0.6,
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=3, color="#1e293b")

    ax.set_title(
        "Perbandingan Akurasi 4 Kernel SVM pada 3 Skenario Train-Test Split",
        fontsize=12,
        fontweight="bold",
        color="#0f172a",
        pad=32,
    )
    ax.set_xlabel("Fungsi Kernel SVM", fontsize=10, fontweight="bold", color="#1e293b")
    ax.set_ylabel("Test Accuracy", fontsize=10, fontweight="bold", color="#1e293b")
    ax.set_ylim(0.0, 1.12)
    ax.legend(
        title=None,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=3,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        fontsize=9,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    plt.tight_layout()
    try:
        fig.savefig(str(output_path), bbox_inches="tight", facecolor="#ffffff")
    finally:
        plt.close(fig)
    return output_path


def plot_c_tuning(
    c_tuning_rows: Sequence[Dict[str, Any]],
    output_path: Path,
) -> Path:
    """Save line chart showing the effect of regularization C on CV accuracy and SV count."""
    _configure_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_c = pd.DataFrame(c_tuning_rows)

    fig, (ax_acc, ax_sv) = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=140)

    c_values = sorted(df_c["C"].unique().tolist())
    x_positions = list(range(len(c_values)))
    c_labels = [str(c) for c in c_values]

    for kernel_name, group in df_c.groupby("Kernel", sort=False):
        ordered = group.sort_values("C")
        color = PALETTE_KERNELS.get(kernel_name, "#334155")
        ax_acc.plot(
            x_positions,
            ordered["CV_Accuracy"].values,
            marker="o",
            linewidth=2.2,
            markersize=6.5,
            label=kernel_name,
            color=color,
        )
        ax_sv.plot(
            x_positions,
            ordered["Support_Vectors"].values,
            marker="s",
            linewidth=2.2,
            markersize=6.0,
            label=kernel_name,
            color=color,
        )

    ax_acc.set_title("Pengaruh Parameter C terhadap Akurasi CV", fontsize=11, fontweight="bold", color="#0f172a")
    ax_acc.set_xlabel("Parameter Regularisasi C (Soft Margin)", fontsize=9.5, fontweight="bold")
    ax_acc.set_ylabel("Mean CV Accuracy", fontsize=9.5, fontweight="bold")
    ax_acc.set_xticks(x_positions, c_labels)
    ax_acc.set_ylim(0.0, 1.08)
    ax_acc.grid(True, linestyle="--", alpha=0.45)
    ax_acc.legend(title="Kernel", fontsize=8.5)

    ax_sv.set_title("Pengaruh Parameter C terhadap Jumlah Support Vectors", fontsize=11, fontweight="bold", color="#0f172a")
    ax_sv.set_xlabel("Parameter Regularisasi C (Soft Margin)", fontsize=9.5, fontweight="bold")
    ax_sv.set_ylabel("Jumlah Support Vectors", fontsize=9.5, fontweight="bold")
    ax_sv.set_xticks(x_positions, c_labels)
    ax_sv.grid(True, linestyle="--", alpha=0.45)
    ax_sv.legend(title="Kernel", fontsize=8.5)

    fig.suptitle("Analisis Trade-off Soft Margin SVM (C Kecil = Margin Lebar vs C Besar = Margin Sempit)", fontsize=11.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    try:
        fig.savefig(str(output_path), bbox_inches="tight", facecolor="#ffffff")
    finally:
        plt.close(fig)
    return output_path


def plot_confusion_matrix(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    class_labels: List[str],
    kernel_name: str,
    c_value: float,
    output_path: Path,
) -> Path:
    """Save Confusion Matrix visualization for the best tuned SVM model."""
    _configure_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=140)
    disp = ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=class_labels,
        display_labels=class_labels,
        cmap="Blues",
        colorbar=True,
        ax=ax,
    )
    disp.ax_.set_title(
        f"Confusion Matrix - Best SVC (kernel={kernel_name.upper()}, C={c_value})",
        fontsize=11,
        fontweight="bold",
        color="#0f172a",
        pad=12,
    )
    disp.ax_.set_xlabel("Prediksi Model", fontsize=10, fontweight="bold", color="#1e293b")
    disp.ax_.set_ylabel("Label Aktual", fontsize=10, fontweight="bold", color="#1e293b")
    disp.ax_.grid(False)

    plt.tight_layout()
    try:
        fig.savefig(str(output_path), bbox_inches="tight", facecolor="#ffffff")
    finally:
        plt.close(fig)
    return output_path
