"""Reproducible data loading and stratified splitting for Fashion-MNIST."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import CACHE_FILE, DATA_DIR, PROJECT_ROOT, SEED, VAL_SIZE


def load_raw_data(cache_path: Path = CACHE_FILE) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Load raw Fashion-MNIST arrays as uint8 (N, 28, 28) and int64 labels.

    Resolution order:
    1. Local compressed cache (`data/fashion_mnist.npz`)
    2. Local Kaggle CSV files (`fashion-mnist_train.csv`, `fashion-mnist_test.csv`)
    3. `tensorflow.keras.datasets.fashion_mnist.load_data()` (auto-downloaded & cached)
    """
    if cache_path.exists():
        data = np.load(cache_path)
        return (data["x_train"], data["y_train"]), (data["x_test"], data["y_test"])

    for base_dir in (DATA_DIR, PROJECT_ROOT):
        train_csv = base_dir / "fashion-mnist_train.csv"
        test_csv = base_dir / "fashion-mnist_test.csv"
        if train_csv.exists() and test_csv.exists():
            train_df = pd.read_csv(train_csv)
            test_df = pd.read_csv(test_csv)
            x_train = train_df.drop(columns="label").values.reshape(-1, 28, 28).astype(np.uint8)
            y_train = train_df["label"].values.astype(np.int64)
            x_test = test_df.drop(columns="label").values.reshape(-1, 28, 28).astype(np.uint8)
            y_test = test_df["label"].values.astype(np.int64)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
            return (x_train, y_train), (x_test, y_test)

    import tensorflow as tf

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    y_train = y_train.astype(np.int64)
    y_test = y_test.astype(np.int64)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
    return (x_train, y_train), (x_test, y_test)


def stratified_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: int,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic stratified split using pure NumPy."""
    if test_size <= 0 or test_size >= len(y):
        raise ValueError(f"test_size must be between 1 and {len(y) - 1}, got {test_size}")

    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    test_ratio = test_size / len(y)

    train_indices = []
    val_indices = []
    allocated = 0

    for idx_c, (cls, count) in enumerate(zip(classes, counts)):
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        if idx_c == len(classes) - 1:
            n_val = test_size - allocated
        else:
            n_val = int(round(count * test_ratio))
            allocated += n_val
        val_indices.append(cls_indices[:n_val])
        train_indices.append(cls_indices[n_val:])

    train_idx = np.concatenate(train_indices)
    val_idx = np.concatenate(val_indices)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    return X[train_idx], X[val_idx], y[train_idx], y[val_idx]


def prepare_datasets(
    val_size: int = VAL_SIZE,
    seed: int = SEED,
    cache_path: Path = CACHE_FILE,
) -> Dict[str, np.ndarray]:
    """Return normalized train/val/test splits in both 2D (CNN) and flat (MLP) layouts."""
    (x_full_raw, y_full), (x_test_raw, y_test) = load_raw_data(cache_path=cache_path)

    x_full_norm = x_full_raw.astype(np.float32) / 255.0
    x_test_norm = x_test_raw.astype(np.float32) / 255.0

    x_train_2d, x_val_2d, y_train, y_val = stratified_split(
        x_full_norm, y_full.astype(np.int64), test_size=val_size, seed=seed
    )

    return {
        "X_train_img": x_train_2d[..., np.newaxis],
        "X_val_img": x_val_2d[..., np.newaxis],
        "X_test_img": x_test_norm[..., np.newaxis],
        "X_train_flat": x_train_2d.reshape(-1, 784),
        "X_val_flat": x_val_2d.reshape(-1, 784),
        "X_test_flat": x_test_norm.reshape(-1, 784),
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test.astype(np.int64),
    }
