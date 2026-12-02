"""Exploratory Data Analysis (EDA) utilities for Fashion-MNIST."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.config import CLASS_NAMES, NUM_CLASSES, SEED


def compute_dataset_profile(data: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Compute data-quality and balance summary across train/val/test splits."""
    x_train = data["X_train_flat"]
    x_val = data["X_val_flat"]
    x_test = data["X_test_flat"]
    y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]

    # Check exact pixel-level duplicates within train and leakage between train & test
    train_hashes = set(map(bytes, (x_train * 255).astype(np.uint8)))
    test_hashes = set(map(bytes, (x_test * 255).astype(np.uint8)))
    train_unique = len(train_hashes)
    train_test_overlap = len(train_hashes & test_hashes)

    return {
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "feature_dim": int(x_train.shape[1]),
        "missing_values": int(
            np.isnan(x_train).sum() + np.isnan(x_val).sum() + np.isnan(x_test).sum()
        ),
        "pixel_min": float(x_train.min()),
        "pixel_max": float(x_train.max()),
        "train_class_counts": {
            CLASS_NAMES[i]: int(np.sum(y_train == i)) for i in range(NUM_CLASSES)
        },
        "val_class_counts": {
            CLASS_NAMES[i]: int(np.sum(y_val == i)) for i in range(NUM_CLASSES)
        },
        "test_class_counts": {
            CLASS_NAMES[i]: int(np.sum(y_test == i)) for i in range(NUM_CLASSES)
        },
        "train_exact_duplicates": int(len(y_train) - train_unique),
        "train_test_exact_overlap": int(train_test_overlap),
    }


def compute_class_statistics(
    X_flat: np.ndarray, y: np.ndarray
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Compute per-class intensity stats and 28x28 mean/std prototype images."""
    rows = []
    mean_prototypes = np.zeros((NUM_CLASSES, 28, 28), dtype=np.float32)
    std_prototypes = np.zeros((NUM_CLASSES, 28, 28), dtype=np.float32)

    for i, name in enumerate(CLASS_NAMES):
        cls_x = X_flat[y == i]
        mean_img = cls_x.mean(axis=0)
        std_img = cls_x.std(axis=0)
        mean_prototypes[i] = mean_img.reshape(28, 28)
        std_prototypes[i] = std_img.reshape(28, 28)

        # Foreground coverage: fraction of pixels above near-black threshold (0.05)
        fg_coverage = (cls_x > 0.05).mean(axis=1)
        rows.append(
            {
                "Class": name,
                "Count": int(len(cls_x)),
                "Mean Intensity": float(cls_x.mean()),
                "Std Intensity": float(cls_x.std()),
                "Foreground Coverage": float(fg_coverage.mean()),
                "Intra-class Pixel Std": float(std_img.mean()),
            }
        )

    stats_df = pd.DataFrame(rows)
    return stats_df, mean_prototypes, std_prototypes


def compute_interclass_similarity(mean_prototypes: np.ndarray) -> pd.DataFrame:
    """Compute pairwise cosine similarity between class mean prototype vectors."""
    vecs = mean_prototypes.reshape(NUM_CLASSES, -1)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    unit = vecs / norms
    sim = unit @ unit.T
    return pd.DataFrame(sim, index=CLASS_NAMES, columns=CLASS_NAMES)


def compute_pca_analysis(
    X_flat: np.ndarray,
    y: np.ndarray,
    sample_size: int = 5_000,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Perform pure-NumPy SVD PCA for variance analysis and 2D cluster projection."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_flat), size=min(sample_size, len(X_flat)), replace=False)
    X_sub = X_flat[idx]
    y_sub = y[idx]

    X_centered = X_sub - X_sub.mean(axis=0, keepdims=True)
    _, singular_values, vt = np.linalg.svd(X_centered, full_matrices=False)
    explained_var = (singular_values ** 2) / (len(X_sub) - 1)
    explained_ratio = explained_var / explained_var.sum()
    cum_explained = np.cumsum(explained_ratio)

    proj_2d = X_centered @ vt[:2].T
    n_90 = int(np.searchsorted(cum_explained, 0.90) + 1)
    n_95 = int(np.searchsorted(cum_explained, 0.95) + 1)

    return {
        "proj_2d": proj_2d,
        "labels": y_sub,
        "explained_ratio": explained_ratio,
        "cum_explained": cum_explained,
        "n_components_90": n_90,
        "n_components_95": n_95,
    }
