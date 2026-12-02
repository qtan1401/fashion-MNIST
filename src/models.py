"""Model architectures and optimizer factory for Fashion-MNIST experiments."""

from __future__ import annotations

import os
from typing import Sequence

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from tensorflow import keras
from tensorflow.keras import layers, regularizers

from src.config import FLAT_DIM, IMAGE_SHAPE, NUM_CLASSES, SEED


def make_optimizer(name: str) -> keras.optimizers.Optimizer:
    """Create a fresh optimizer instance by name."""
    if name == "GD (full-batch)":
        return keras.optimizers.SGD(learning_rate=0.1)
    if name == "Mini-batch SGD":
        return keras.optimizers.SGD(learning_rate=0.01)
    if name == "SGD + Momentum":
        return keras.optimizers.SGD(learning_rate=0.01, momentum=0.9)
    if name == "RMSprop":
        return keras.optimizers.RMSprop(learning_rate=0.001)
    if name == "Adam":
        return keras.optimizers.Adam(learning_rate=0.001)
    raise ValueError(f"Unknown optimizer name: {name}")


def build_linear_baseline(seed: int = SEED) -> keras.Model:
    """Multinomial Logistic (Softmax) Regression baseline on flattened 784-D pixels."""
    keras.utils.set_random_seed(seed)
    return keras.Sequential(
        [
            keras.Input(shape=(FLAT_DIM,)),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="softmax_linear_baseline",
    )


def build_mlp(
    hidden: Sequence[int] = (256, 128),
    l1: float = 0.0,
    l2: float = 0.0,
    dropout: float = 0.0,
    use_batchnorm: bool = False,
    seed: int = SEED,
    name: str = "mlp",
) -> keras.Model:
    """Configurable Multi-Layer Perceptron for flattened Fashion-MNIST inputs."""
    keras.utils.set_random_seed(seed)
    reg = regularizers.L1L2(l1=l1, l2=l2) if (l1 > 0 or l2 > 0) else None

    model_layers = [keras.Input(shape=(FLAT_DIM,))]
    for units in hidden:
        model_layers.append(
            layers.Dense(
                units,
                activation=None if use_batchnorm else "relu",
                kernel_regularizer=reg,
                use_bias=not use_batchnorm,
            )
        )
        if use_batchnorm:
            model_layers.append(layers.BatchNormalization())
            model_layers.append(layers.Activation("relu"))
        if dropout > 0:
            model_layers.append(layers.Dropout(dropout))

    model_layers.append(layers.Dense(NUM_CLASSES, activation="softmax"))
    return keras.Sequential(model_layers, name=name)


def build_cnn(
    dropout_conv: float = 0.25,
    dropout_dense: float = 0.4,
    seed: int = SEED,
    name: str = "fashion_cnn",
) -> keras.Model:
    """Lightweight 2-stage 2D CNN with BatchNorm and Dropout for 28x28x1 images."""
    keras.utils.set_random_seed(seed)
    return keras.Sequential(
        [
            keras.Input(shape=IMAGE_SHAPE),
            # Stage 1: low-level edges & silhouettes (28x28 -> 14x14)
            layers.Conv2D(32, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Conv2D(32, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(dropout_conv),
            # Stage 2: textures, collars, sleeves, straps (14x14 -> 7x7)
            layers.Conv2D(64, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Conv2D(64, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(dropout_conv),
            # Classification head
            layers.Flatten(),
            layers.Dense(128, use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Dropout(dropout_dense),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name=name,
    )
