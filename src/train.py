"""End-to-end training & experiment pipeline for the Fashion-MNIST ML/DA project.

Usage:
    python -m src.train
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from tensorflow import keras

from src.config import (
    CLASS_NAMES,
    MODELS_DIR,
    RESULTS_FILE,
    SEED,
    SMALL_TRAIN_SIZE,
    ensure_directories,
)
from src.data import prepare_datasets, stratified_split
from src.eda import (
    compute_class_statistics,
    compute_dataset_profile,
    compute_interclass_similarity,
    compute_pca_analysis,
)
from src.metrics import summarize_predictions
from src.models import build_cnn, build_linear_baseline, build_mlp, make_optimizer
from src.visualize import (
    plot_confusion_matrix_and_f1,
    plot_error_analysis_and_calibration,
    plot_intensity_and_similarity,
    plot_model_benchmark,
    plot_optimizer_comparison,
    plot_pca_analysis,
    plot_regularization_study,
    plot_samples_and_prototypes,
)


def _early_stop(patience: int = 8) -> keras.callbacks.EarlyStopping:
    return keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True
    )


def _lr_schedule() -> keras.callbacks.ReduceLROnPlateau:
    return keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=0
    )


def run_eda(data: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Run Exploratory Data Analysis and generate EDA visualizations."""
    print("\n[1/4] Running Exploratory Data Analysis (EDA)...")
    profile = compute_dataset_profile(data)
    stats_df, mean_proto, std_proto = compute_class_statistics(
        data["X_train_flat"], data["y_train"]
    )
    sim_df = compute_interclass_similarity(mean_proto)
    pca_res = compute_pca_analysis(data["X_train_flat"], data["y_train"])

    plot_samples_and_prototypes(data["X_train_flat"], data["y_train"], mean_proto, std_proto)
    plot_intensity_and_similarity(stats_df, sim_df)
    plot_pca_analysis(pca_res)

    # Extract top-5 highest off-diagonal prototype cosine similarities
    sim_pairs = []
    for i in range(len(CLASS_NAMES)):
        for j in range(i + 1, len(CLASS_NAMES)):
            sim_pairs.append(
                {
                    "class_a": CLASS_NAMES[i],
                    "class_b": CLASS_NAMES[j],
                    "cosine_similarity": round(float(sim_df.iloc[i, j]), 4),
                }
            )
    sim_pairs.sort(key=lambda d: d["cosine_similarity"], reverse=True)

    print(
        f"  Dataset: {profile['n_train']} train / {profile['n_val']} val / {profile['n_test']} test | "
        f"Missing: {profile['missing_values']} | Train duplicates: {profile['train_exact_duplicates']} | "
        f"Train-Test exact overlap: {profile['train_test_exact_overlap']}"
    )
    print(
        f"  PCA: {pca_res['n_components_90']} PCs for 90% variance, "
        f"{pca_res['n_components_95']} PCs for 95% variance (out of 784 pixels)."
    )
    print(f"  Most visually similar pair: {sim_pairs[0]['class_a']} vs {sim_pairs[0]['class_b']} "
          f"(cos={sim_pairs[0]['cosine_similarity']})")

    return {
        "profile": profile,
        "class_stats": stats_df.round(4).to_dict(orient="records"),
        "top_similar_prototype_pairs": sim_pairs[:6],
        "pca": {
            "pc1_var_pct": round(float(pca_res["explained_ratio"][0] * 100), 2),
            "pc2_var_pct": round(float(pca_res["explained_ratio"][1] * 100), 2),
            "n_components_90": pca_res["n_components_90"],
            "n_components_95": pca_res["n_components_95"],
        },
    }


def run_optimizer_experiment(
    data: Dict[str, np.ndarray], epochs: int = 15
) -> Dict[str, Any]:
    """Experiment 1: Compare 5 optimizers under identical MLP architecture & seed."""
    print(f"\n[2/4] Experiment 1: Optimizer Convergence Study ({epochs} epochs)...")
    X_train, y_train = data["X_train_flat"], data["y_train"]
    X_val, y_val = data["X_val_flat"], data["y_val"]

    batch_sizes = {
        "GD (full-batch)": len(X_train),
        "Mini-batch SGD": 64,
        "SGD + Momentum": 64,
        "RMSprop": 64,
        "Adam": 64,
    }

    histories: Dict[str, Dict[str, List[float]]] = {}
    rows: List[Dict[str, Any]] = []

    for name, bs in batch_sizes.items():
        model = build_mlp(hidden=(256, 128), seed=SEED, name=f"opt_{name.split()[0].lower()}")
        model.compile(
            optimizer=make_optimizer(name),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        t0 = time.perf_counter()
        hist = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=bs,
            verbose=0,
        )
        elapsed = time.perf_counter() - t0
        histories[name] = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
        rows.append(
            {
                "Optimizer": name,
                "Batch Size": int(bs),
                "Update Steps": int(epochs * int(np.ceil(len(X_train) / bs))),
                "Train Accuracy": round(float(hist.history["accuracy"][-1]), 4),
                "Val Accuracy": round(float(hist.history["val_accuracy"][-1]), 4),
                "Best Val Accuracy": round(float(max(hist.history["val_accuracy"])), 4),
                "Final Val Loss": round(float(hist.history["val_loss"][-1]), 4),
                "Train Time (s)": round(elapsed, 2),
            }
        )
        print(
            f"  {name:18s} | Val Acc: {rows[-1]['Val Accuracy']*100:5.2f}% | "
            f"Val Loss: {rows[-1]['Final Val Loss']:.4f} | Time: {elapsed:5.1f}s"
        )

    plot_optimizer_comparison(histories)
    return {"epochs": epochs, "results": rows}


def run_regularization_experiment(
    data: Dict[str, np.ndarray], epochs: int = 60
) -> Dict[str, Any]:
    """Experiment 2: Controlled overfitting & regularization study on 3,000 train samples."""
    print(f"\n[3/4] Experiment 2: Regularization Study (3,000 samples, up to {epochs} epochs)...")
    X_small, _, y_small, _ = stratified_split(
        data["X_train_flat"],
        data["y_train"],
        test_size=len(data["y_train"]) - SMALL_TRAIN_SIZE,
        seed=SEED,
    )
    X_val, y_val = data["X_val_flat"], data["y_val"]

    configs = [
        ("Baseline (No Reg)", 0.0, 0.0, 0.0, False),
        ("L2 (1e-3)", 0.0, 1e-3, 0.0, False),
        ("L1 (1e-4)", 1e-4, 0.0, 0.0, False),
        ("Dropout (0.5)", 0.0, 0.0, 0.5, False),
        ("Early Stopping", 0.0, 0.0, 0.0, True),
        ("Dropout + L2 + ES", 0.0, 1e-3, 0.5, True),
    ]

    histories: Dict[str, Dict[str, List[float]]] = {}
    rows: List[Dict[str, Any]] = []

    for name, l1, l2, dropout, use_es in configs:
        model = build_mlp(hidden=(512, 512), l1=l1, l2=l2, dropout=dropout, seed=SEED)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        callbacks = [_early_stop(patience=10)] if use_es else []
        hist = model.fit(
            X_small,
            y_small,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=64,
            verbose=0,
            callbacks=callbacks,
        )
        histories[name] = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
        _, train_acc = model.evaluate(X_small, y_small, verbose=0)
        val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)

        rows.append(
            {
                "Configuration": name,
                "Epochs Run": len(hist.history["loss"]),
                "Train Accuracy": round(float(train_acc), 4),
                "Val Accuracy": round(float(val_acc), 4),
                "Val Loss": round(float(val_loss), 4),
                "Train-Val Gap": round(float(train_acc - val_acc), 4),
            }
        )
        print(
            f"  {name:18s} | Ep: {rows[-1]['Epochs Run']:2d} | "
            f"Val Acc: {val_acc*100:5.2f}% | Val Loss: {val_loss:.4f} | "
            f"Gap: {(train_acc - val_acc)*100:5.2f}pp"
        )

    plot_regularization_study(histories)
    return {"train_samples": SMALL_TRAIN_SIZE, "max_epochs": epochs, "results": rows}


def run_model_benchmark(
    data: Dict[str, np.ndarray],
    epochs_linear: int = 20,
    epochs_mlp: int = 35,
    epochs_cnn: int = 16,
) -> Dict[str, Any]:
    """Experiment 3: Full-data benchmark comparing Linear -> Tuned MLP -> 2D CNN."""
    print("\n[4/4] Experiment 3: Progressive Model Benchmark (50k train / 10k val / 10k test)...")

    specs = [
        (
            "Softmax Linear",
            "linear_baseline.keras",
            build_linear_baseline(seed=SEED),
            data["X_train_flat"],
            data["X_val_flat"],
            data["X_test_flat"],
            epochs_linear,
            128,
            [_early_stop(patience=6)],
        ),
        (
            "Tuned MLP (BN+Drop)",
            "tuned_mlp.keras",
            build_mlp(hidden=(256, 128), dropout=0.3, use_batchnorm=True, seed=SEED, name="tuned_mlp"),
            data["X_train_flat"],
            data["X_val_flat"],
            data["X_test_flat"],
            epochs_mlp,
            128,
            [_early_stop(patience=7), _lr_schedule()],
        ),
        (
            "2D CNN (BN+Drop)",
            "fashion_cnn.keras",
            build_cnn(dropout_conv=0.25, dropout_dense=0.4, seed=SEED, name="fashion_cnn"),
            data["X_train_img"],
            data["X_val_img"],
            data["X_test_img"],
            epochs_cnn,
            128,
            [_early_stop(patience=6), _lr_schedule()],
        ),
    ]

    benchmark_rows: List[Dict[str, Any]] = []
    cnn_summary: Dict[str, Any] = {}
    cnn_probs = None

    for label, filename, model, X_tr, X_va, X_te, max_ep, bs, cbs in specs:
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        t0 = time.perf_counter()
        hist = model.fit(
            X_tr,
            data["y_train"],
            validation_data=(X_va, data["y_val"]),
            epochs=max_ep,
            batch_size=bs,
            verbose=0,
            callbacks=cbs,
        )
        train_time = time.perf_counter() - t0

        train_loss, train_acc = model.evaluate(X_tr, data["y_train"], verbose=0)
        val_loss, val_acc = model.evaluate(X_va, data["y_val"], verbose=0)
        test_loss, test_acc = model.evaluate(X_te, data["y_test"], verbose=0)

        y_prob = model.predict(X_te, batch_size=256, verbose=0)
        summary = summarize_predictions(data["y_test"], y_prob, class_names=CLASS_NAMES)

        model.save(MODELS_DIR / filename)

        row = {
            "Model": label,
            "Parameters": int(model.count_params()),
            "Epochs Run": len(hist.history["loss"]),
            "Train Time (s)": round(train_time, 2),
            "Train Accuracy": round(float(train_acc), 4),
            "Val Accuracy": round(float(val_acc), 4),
            "Test Accuracy": round(float(test_acc), 4),
            "Macro F1": round(summary["macro_f1"], 4),
            "Weighted F1": round(summary["weighted_f1"], 4),
            "Test Loss": round(float(test_loss), 4),
            "ECE": round(summary["ece"], 4),
            "Train-Test Gap": round(float(train_acc - test_acc), 4),
        }
        benchmark_rows.append(row)
        print(
            f"  {label:20s} | Params: {row['Parameters']:7,d} | "
            f"Test Acc: {test_acc*100:5.2f}% | Macro F1: {summary['macro_f1']*100:5.2f}% | "
            f"Test Loss: {test_loss:.4f} | ECE: {summary['ece']:.4f} | Time: {train_time:5.1f}s"
        )

        if label.startswith("2D CNN"):
            cnn_summary = summary
            cnn_probs = y_prob

    benchmark_df = pd.DataFrame(benchmark_rows)
    plot_model_benchmark(benchmark_df)

    if cnn_probs is not None:
        plot_confusion_matrix_and_f1(
            cnn_summary["confusion_matrix"], cnn_summary["report_df"], model_title="2D CNN"
        )
        plot_error_analysis_and_calibration(
            data["X_test_img"], data["y_test"], cnn_probs, cnn_summary
        )

    return {
        "models": benchmark_rows,
        "best_model_name": "2D CNN (BN+Drop)",
        "best_model_per_class": cnn_summary["report_df"].round(4).to_dict(orient="records"),
        "best_model_top_confused_pairs": cnn_summary["top_confused_pairs"],
        "best_model_calibration": {
            "ece": round(cnn_summary["ece"], 4),
            "mean_conf_correct": round(cnn_summary["mean_conf_correct"], 4),
            "mean_conf_wrong": round(cnn_summary["mean_conf_wrong"], 4),
            "total_test_errors": cnn_summary["total_errors"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Fashion-MNIST ML & DA pipeline.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast smoke-test version with fewer epochs.",
    )
    args = parser.parse_args()

    ensure_directories()
    data = prepare_datasets()

    t_start = time.perf_counter()
    eda_results = run_eda(data)
    opt_results = run_optimizer_experiment(data, epochs=3 if args.quick else 15)
    reg_results = run_regularization_experiment(data, epochs=10 if args.quick else 60)
    bench_results = run_model_benchmark(
        data,
        epochs_linear=4 if args.quick else 20,
        epochs_mlp=5 if args.quick else 35,
        epochs_cnn=3 if args.quick else 16,
    )

    payload = {
        "seed": SEED,
        "total_runtime_seconds": round(time.perf_counter() - t_start, 2),
        "eda": eda_results,
        "optimizer_study": opt_results,
        "regularization_study": reg_results,
        "model_benchmark": bench_results,
    }
    RESULTS_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nPipeline complete in {payload['total_runtime_seconds']:.1f}s.")
    print(f"Results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
