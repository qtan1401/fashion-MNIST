"""Publication-quality matplotlib visualizations for EDA, training, and error analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CLASS_NAMES, FIGURES_DIR

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
    }
)

PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]


def _save(fig: plt.Figure, filename: str, out_dir: Path = FIGURES_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_samples_and_prototypes(
    X_train_flat: np.ndarray,
    y_train: np.ndarray,
    mean_prototypes: np.ndarray,
    std_prototypes: np.ndarray,
) -> Path:
    """Plot 1 sample, mean prototype, and std heatmap for all 10 classes."""
    fig, axes = plt.subplots(3, 10, figsize=(16, 5.2))
    row_labels = ["Sample Image", "Mean Prototype", "Pixel Std (Variance)"]

    for col, name in enumerate(CLASS_NAMES):
        idx = int(np.where(y_train == col)[0][0])
        axes[0, col].imshow(X_train_flat[idx].reshape(28, 28), cmap="gray")
        axes[0, col].set_title(name, fontsize=9)

        axes[1, col].imshow(mean_prototypes[col], cmap="gray")
        axes[2, col].imshow(std_prototypes[col], cmap="inferno")

        for r in range(3):
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])
            for spine in axes[r, col].spines.values():
                spine.set_visible(False)

    for r, label in enumerate(row_labels):
        axes[r, 0].set_ylabel(label, fontsize=9.5, fontweight="bold")

    fig.suptitle(
        "Fashion-MNIST Class Prototypes & Intra-Class Spatial Variance",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save(fig, "01_eda_samples_and_prototypes.png")


def plot_intensity_and_similarity(
    stats_df: pd.DataFrame, sim_df: pd.DataFrame
) -> Path:
    """Plot foreground coverage / intensity stats alongside inter-class cosine similarity."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Left: Mean pixel intensity & foreground coverage sorted by coverage
    ordered = stats_df.sort_values("Foreground Coverage", ascending=True)
    y_pos = np.arange(len(ordered))
    axes[0].barh(
        y_pos - 0.18,
        ordered["Foreground Coverage"] * 100,
        height=0.34,
        color="#2b6cb0",
        label="Foreground Coverage (%)",
    )
    axes[0].barh(
        y_pos + 0.18,
        ordered["Mean Intensity"] * 100,
        height=0.34,
        color="#ed8936",
        label="Mean Pixel Intensity (%)",
    )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(ordered["Class"])
    axes[0].set_xlabel("Percentage (%)")
    axes[0].set_title("Per-Class Visual Density (Train Split)")
    axes[0].legend(loc="lower right", frameon=True)

    # Right: Inter-class cosine similarity heatmap
    mat = sim_df.values
    im = axes[1].imshow(mat, cmap="YlOrRd", vmin=0.4, vmax=1.0)
    axes[1].set_xticks(range(len(CLASS_NAMES)))
    axes[1].set_yticks(range(len(CLASS_NAMES)))
    axes[1].set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8.5)
    axes[1].set_yticklabels(CLASS_NAMES, fontsize=8.5)
    axes[1].set_title("Inter-Class Prototype Cosine Similarity")
    axes[1].grid(False)

    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            val = mat[i, j]
            color = "white" if val > 0.85 else "black"
            axes[1].text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color=color)

    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Cosine Similarity")

    fig.suptitle(
        "Exploratory Data Analysis: Visual Density & Pre-Modeling Class Overlap",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save(fig, "02_eda_pixel_intensity_and_similarity.png")


def plot_pca_analysis(pca_res: Dict[str, Any]) -> Path:
    """Plot PCA 2D scatter and cumulative explained variance curve."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    proj = pca_res["proj_2d"]
    labels = pca_res["labels"]
    ev = pca_res["explained_ratio"]
    cum = pca_res["cum_explained"]

    for cls_idx, name in enumerate(CLASS_NAMES):
        mask = labels == cls_idx
        axes[0].scatter(
            proj[mask, 0],
            proj[mask, 1],
            s=10,
            alpha=0.55,
            color=PALETTE[cls_idx],
            label=name,
            edgecolors="none",
        )
    axes[0].set_xlabel(f"PC1 ({ev[0] * 100:.1f}% variance)")
    axes[0].set_ylabel(f"PC2 ({ev[1] * 100:.1f}% variance)")
    axes[0].set_title("2D PCA Projection (5,000 Stratified Train Samples)")
    axes[0].legend(markerscale=2.0, fontsize=8, ncol=2, loc="upper right", frameon=True)

    n_show = 200
    xs = np.arange(1, n_show + 1)
    axes[1].plot(xs, cum[:n_show] * 100, color="#1f77b4", lw=2.2)
    n90 = pca_res["n_components_90"]
    n95 = pca_res["n_components_95"]
    axes[1].axhline(90, color="#2ca02c", ls="--", lw=1.1, label=f"90% variance ({n90} PCs)")
    axes[1].axvline(n90, color="#2ca02c", ls=":", lw=1.0)
    axes[1].axhline(95, color="#d62728", ls="--", lw=1.1, label=f"95% variance ({n95} PCs)")
    axes[1].axvline(n95, color="#d62728", ls=":", lw=1.0)
    axes[1].set_xlabel("Number of Principal Components")
    axes[1].set_ylabel("Cumulative Explained Variance (%)")
    axes[1].set_title("Dimensionality Analysis (784 Pixels -> Principal Components)")
    axes[1].set_ylim(0, 102)
    axes[1].legend(loc="lower right", frameon=True)

    fig.suptitle(
        "PCA Feature-Space Analysis: Footwear Separates Cleanly While Tops Overlap",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save(fig, "03_eda_pca_2d_clusters.png")


def plot_optimizer_comparison(opt_histories: Dict[str, Dict[str, List[float]]]) -> Path:
    """Plot train loss, val loss, and val accuracy curves across optimizers."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    for idx, (name, hist) in enumerate(opt_histories.items()):
        epochs = np.arange(1, len(hist["loss"]) + 1)
        color = PALETTE[idx % len(PALETTE)]
        axes[0].plot(epochs, hist["loss"], marker="o", ms=3, lw=1.8, color=color, label=name)
        axes[1].plot(epochs, hist["val_loss"], marker="o", ms=3, lw=1.8, color=color, label=name)
        axes[2].plot(
            epochs,
            np.array(hist["val_accuracy"]) * 100,
            marker="o",
            ms=3,
            lw=1.8,
            color=color,
            label=name,
        )

    axes[0].set_title("Training Loss (log scale)")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Cross-Entropy Loss")

    axes[1].set_title("Validation Loss (log scale)")
    axes[1].set_yscale("log")

    axes[2].set_title("Validation Accuracy (%)")
    axes[2].set_ylabel("Accuracy (%)")
    axes[2].legend(loc="lower right", frameon=True, fontsize=8.5)

    for ax in axes:
        ax.set_xlabel("Epoch")

    fig.suptitle(
        "Experiment 1: Optimizer Convergence Study (Identical MLP Architecture & Seed)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    return _save(fig, "04_optimizer_comparison.png")


def plot_regularization_study(reg_histories: Dict[str, Dict[str, List[float]]]) -> Path:
    """Plot train vs val loss curves across regularization strategies on small-data regime."""
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.8), sharey=True)

    for ax, (name, hist) in zip(axes.ravel(), reg_histories.items()):
        ep = np.arange(1, len(hist["loss"]) + 1)
        ax.plot(ep, hist["loss"], color="#1f77b4", lw=1.8, label="Train loss")
        ax.plot(ep, hist["val_loss"], color="#ff7f0e", lw=1.8, label="Val loss")
        best_ep = int(np.argmin(hist["val_loss"])) + 1
        best_val = float(np.min(hist["val_loss"]))
        ax.axvline(best_ep, color="gray", ls="--", lw=1.0)
        ax.set_title(f"{name}\nBest val loss: {best_val:.3f} @ epoch {best_ep}", fontsize=9.8)
        ax.set_xlabel("Epoch")
        ax.set_ylim(0, 1.8)

    axes[0, 0].set_ylabel("Cross-Entropy Loss")
    axes[1, 0].set_ylabel("Cross-Entropy Loss")
    axes[0, 0].legend(loc="upper right", frameon=True)

    fig.suptitle(
        "Experiment 2: Overfitting & Regularization Study (3,000 Train Samples, 512-512 MLP)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save(fig, "05_regularization_study.png")


def plot_model_benchmark(benchmark_df: pd.DataFrame) -> Path:
    """Bar chart comparing Linear Baseline, Tuned MLP, and 2D CNN on held-out Test set."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))

    models = benchmark_df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.28

    test_acc = benchmark_df["Test Accuracy"].values * 100
    macro_f1 = benchmark_df["Macro F1"].values * 100
    train_acc = benchmark_df["Train Accuracy"].values * 100

    b1 = axes[0].bar(x - width, train_acc, width, label="Train Accuracy", color="#90cdf4")
    b2 = axes[0].bar(x, test_acc, width, label="Test Accuracy", color="#2b6cb0")
    b3 = axes[0].bar(x + width, macro_f1, width, label="Test Macro F1", color="#2f855a")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.5,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models)
    axes[0].set_ylim(75, 100)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Model Progression on Held-Out Test Set (10,000 Images)")
    axes[0].legend(loc="lower right", frameon=True)

    # Right: Test Loss vs Generalization Gap
    gap = (benchmark_df["Train Accuracy"] - benchmark_df["Test Accuracy"]).values * 100
    test_loss = benchmark_df["Test Loss"].values
    ax_r = axes[1]
    bars_loss = ax_r.bar(x - 0.17, test_loss, 0.34, color="#dd6b20", label="Test Loss (CE)")
    ax_r.set_ylabel("Test Cross-Entropy Loss", color="#dd6b20")
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(models)
    ax_r.set_title("Generalization Quality: Test Loss & Train-Test Gap")
    ax_r.set_ylim(0, max(test_loss) * 1.35)

    for bar in bars_loss:
        h = bar.get_height()
        ax_r.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.015,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#c05621",
            fontweight="bold",
        )

    ax_r2 = ax_r.twinx()
    ax_r2.spines["top"].set_visible(False)
    ax_r2.grid(False)
    bars_gap = ax_r2.bar(x + 0.17, gap, 0.34, color="#805ad5", alpha=0.85, label="Train - Test Gap (%)")
    ax_r2.set_ylabel("Accuracy Gap (percentage points)", color="#6b46c1")
    ax_r2.set_ylim(0, max(max(gap) * 1.4, 5.0))
    for bar in bars_gap:
        h = bar.get_height()
        ax_r2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.15,
            f"{h:.1f}pp",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#553c9a",
            fontweight="bold",
        )

    lines1, labels1 = ax_r.get_legend_handles_labels()
    lines2, labels2 = ax_r2.get_legend_handles_labels()
    ax_r.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True)

    fig.suptitle(
        "Experiment 3: Progressive Model Benchmark (Linear -> Tuned MLP -> 2D CNN)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save(fig, "06_model_benchmark.png")


def plot_confusion_matrix_and_f1(
    cm: np.ndarray, report_df: pd.DataFrame, model_title: str = "2D CNN"
) -> Path:
    """Plot row-normalized confusion matrix heatmap alongside per-class F1 scores."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0), gridspec_kw={"width_ratios": [1.3, 1.0]})

    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = axes[0].imshow(cm_norm * 100, cmap="Blues", vmin=0, vmax=100)
    axes[0].set_xticks(range(len(CLASS_NAMES)))
    axes[0].set_yticks(range(len(CLASS_NAMES)))
    axes[0].set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8.5)
    axes[0].set_yticklabels(CLASS_NAMES, fontsize=8.5)
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")
    axes[0].set_title(f"{model_title} Confusion Matrix (% of True Class)")
    axes[0].grid(False)

    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            pct = cm_norm[i, j] * 100
            cnt = cm[i, j]
            if cnt > 0:
                color = "white" if pct > 55 else "black"
                label = f"{pct:.1f}%\n({cnt})" if (i == j or cnt >= 10) else f"{cnt}"
                axes[0].text(j, i, label, ha="center", va="center", fontsize=7.0, color=color)

    cbar = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    cbar.set_label("Recall / Row %")

    # Right: per-class F1 sorted ascending so hardest classes stand out
    ordered = report_df.sort_values("F1-Score", ascending=True)
    y_pos = np.arange(len(ordered))
    colors = ["#e53e3e" if v < 0.85 else ("#dd6b20" if v < 0.92 else "#2f855a") for v in ordered["F1-Score"]]
    bars = axes[1].barh(y_pos, ordered["F1-Score"] * 100, color=colors)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(ordered["Class"])
    axes[1].set_xlim(65, 102)
    axes[1].set_xlabel("F1-Score (%)")
    axes[1].set_title(f"{model_title} Per-Class F1-Score (Hardest to Easiest)")

    for bar, (_, row) in zip(bars, ordered.iterrows()):
        w = bar.get_width()
        axes[1].text(
            w + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.1f}%",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle(
        f"Test-Set Performance Breakdown ({model_title}): Shirt Remains the Primary Bottleneck",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save(fig, "07_confusion_matrix_cnn.png")


def plot_error_analysis_and_calibration(
    X_test_img: np.ndarray,
    y_test: np.ndarray,
    y_prob: np.ndarray,
    summary: Dict[str, Any],
) -> Path:
    """Plot reliability diagram + top 8 most confident misclassifications."""
    fig = plt.figure(figsize=(15.5, 6.2))
    gs = fig.add_gridspec(2, 6, width_ratios=[1.2, 1.2, 1, 1, 1, 1], wspace=0.35, hspace=0.42)

    # Left (spanning 2 rows x 2 cols): Calibration reliability diagram
    ax_cal = fig.add_subplot(gs[:, :2])
    cal_df = summary["calibration_df"].dropna(subset=["avg_accuracy"])
    ax_cal.plot([0, 1], [0, 1], ls="--", color="gray", lw=1.2, label="Perfect Calibration")
    ax_cal.bar(
        cal_df["bin_center"],
        cal_df["avg_accuracy"],
        width=0.08,
        alpha=0.75,
        color="#2b6cb0",
        edgecolor="white",
        label="Observed Accuracy",
    )
    ax_cal.plot(
        cal_df["avg_confidence"],
        cal_df["avg_accuracy"],
        marker="o",
        color="#e53e3e",
        lw=1.8,
        label=f"CNN Reliability (ECE={summary['ece']:.4f})",
    )
    ax_cal.set_xlim(0, 1)
    ax_cal.set_ylim(0, 1.05)
    ax_cal.set_xlabel("Predicted Confidence")
    ax_cal.set_ylabel("Empirical Accuracy")
    ax_cal.set_title("Probability Calibration (Reliability Diagram)")
    ax_cal.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Right (2 rows x 4 cols): Top 8 most confident mistakes
    wrong_indices = summary["most_confident_wrong_indices"][:8]
    y_pred = np.argmax(y_prob, axis=1)
    conf = np.max(y_prob, axis=1)

    for k, idx in enumerate(wrong_indices):
        r, c = divmod(k, 4)
        ax = fig.add_subplot(gs[r, c + 2])
        ax.imshow(X_test_img[idx, :, :, 0], cmap="gray")
        ax.set_title(
            f"True: {CLASS_NAMES[y_test[idx]]}\nPred: {CLASS_NAMES[y_pred[idx]]} ({conf[idx]*100:.1f}%)",
            fontsize=8.2,
            color="#c53030",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.suptitle(
        "Error Analysis: Model Calibration & Highest-Confidence Misclassifications",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    return _save(fig, "08_error_analysis_and_calibration.png")
