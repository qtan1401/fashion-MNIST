"""Standalone evaluation script for saved Fashion-MNIST models on the held-out test set.

Usage:
    python -m src.evaluate
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import pandas as pd
from tensorflow import keras

from src.config import CLASS_NAMES, MODELS_DIR
from src.data import prepare_datasets
from src.metrics import summarize_predictions
from src.visualize import (
    plot_confusion_matrix_and_f1,
    plot_error_analysis_and_calibration,
    plot_model_benchmark,
)


def main() -> None:
    data = prepare_datasets()
    model_specs = [
        ("Softmax Linear", "linear_baseline.keras", data["X_train_flat"], data["X_test_flat"]),
        ("Tuned MLP (BN+Drop)", "tuned_mlp.keras", data["X_train_flat"], data["X_test_flat"]),
        ("2D CNN (BN+Drop)", "fashion_cnn.keras", data["X_train_img"], data["X_test_img"]),
    ]

    rows = []
    cnn_summary = None
    cnn_probs = None

    for label, filename, X_tr, X_te in model_specs:
        path = MODELS_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing saved model: {path}. Run `python -m src.train` first.")

        model = keras.models.load_model(path)
        _, train_acc = model.evaluate(X_tr, data["y_train"], verbose=0)
        test_loss, test_acc = model.evaluate(X_te, data["y_test"], verbose=0)
        y_prob = model.predict(X_te, batch_size=256, verbose=0)
        summary = summarize_predictions(data["y_test"], y_prob, class_names=CLASS_NAMES)

        rows.append(
            {
                "Model": label,
                "Parameters": int(model.count_params()),
                "Train Accuracy": float(train_acc),
                "Test Accuracy": float(test_acc),
                "Macro F1": summary["macro_f1"],
                "Test Loss": float(test_loss),
                "ECE": summary["ece"],
            }
        )
        if label.startswith("2D CNN"):
            cnn_summary = summary
            cnn_probs = y_prob

    df = pd.DataFrame(rows)
    print("\n=== Held-Out Test Set Benchmark ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    plot_model_benchmark(df)
    if cnn_summary is not None and cnn_probs is not None:
        print("\n=== 2D CNN Per-Class Classification Report ===")
        print(
            cnn_summary["report_df"].to_string(
                index=False, float_format=lambda x: f"{x:.4f}"
            )
        )
        print("\n=== Top-5 Confused Class Pairs (2D CNN) ===")
        for pair in cnn_summary["top_confused_pairs"][:5]:
            print(
                f"  {pair['true_class']:12s} -> {pair['pred_class']:12s} : "
                f"{pair['count']:3d} errors ({pair['rate_of_true_class']*100:.1f}% of true class)"
            )
        plot_confusion_matrix_and_f1(
            cnn_summary["confusion_matrix"], cnn_summary["report_df"], model_title="2D CNN"
        )
        plot_error_analysis_and_calibration(
            data["X_test_img"], data["y_test"], cnn_probs, cnn_summary
        )


if __name__ == "__main__":
    main()
