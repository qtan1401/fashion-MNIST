"""Unit tests for data loading, stratified splitting, models, and metrics."""

from __future__ import annotations

import unittest

import numpy as np

from src.config import CLASS_NAMES, NUM_CLASSES, SEED
from src.data import prepare_datasets, stratified_split
from src.eda import compute_class_statistics, compute_interclass_similarity, compute_pca_analysis
from src.metrics import (
    classification_report_df,
    compute_calibration_bins,
    confusion_matrix_np,
    summarize_predictions,
)
from src.models import build_cnn, build_linear_baseline, build_mlp


class TestDataPipeline(unittest.TestCase):
    def test_stratified_split_preserves_class_balance(self) -> None:
        rng = np.random.default_rng(0)
        X = rng.random((1000, 10), dtype=np.float32)
        y = np.repeat(np.arange(10), 100)
        X_tr, X_va, y_tr, y_va = stratified_split(X, y, test_size=200, seed=SEED)

        self.assertEqual(len(X_tr), 800)
        self.assertEqual(len(X_va), 200)
        _, counts_tr = np.unique(y_tr, return_counts=True)
        _, counts_va = np.unique(y_va, return_counts=True)
        self.assertTrue(np.all(counts_tr == 80))
        self.assertTrue(np.all(counts_va == 20))

    def test_prepare_datasets_shapes_and_normalization(self) -> None:
        data = prepare_datasets(val_size=10_000, seed=SEED)
        self.assertEqual(data["X_train_img"].shape, (50_000, 28, 28, 1))
        self.assertEqual(data["X_val_img"].shape, (10_000, 28, 28, 1))
        self.assertEqual(data["X_test_img"].shape, (10_000, 28, 28, 1))
        self.assertEqual(data["X_train_flat"].shape, (50_000, 784))
        self.assertGreaterEqual(float(data["X_train_flat"].min()), 0.0)
        self.assertLessEqual(float(data["X_train_flat"].max()), 1.0)


class TestModelsAndMetrics(unittest.TestCase):
    def test_model_output_shapes_and_probabilities(self) -> None:
        x_flat = np.zeros((4, 784), dtype=np.float32)
        x_img = np.zeros((4, 28, 28, 1), dtype=np.float32)

        for model, x in (
            (build_linear_baseline(seed=SEED), x_flat),
            (build_mlp(hidden=(64, 32), dropout=0.2, use_batchnorm=True, seed=SEED), x_flat),
            (build_cnn(seed=SEED), x_img),
        ):
            probs = model(x, training=False).numpy()
            self.assertEqual(probs.shape, (4, NUM_CLASSES))
            np.testing.assert_allclose(probs.sum(axis=1), np.ones(4), atol=1e-5)

    def test_metrics_and_calibration(self) -> None:
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_prob = np.zeros((6, 3), dtype=np.float32)
        y_prob[0, 0] = 0.9
        y_prob[1, 1] = 0.8
        y_prob[2, 2] = 0.7
        y_prob[3, 1] = 0.6  # wrong
        y_prob[4, 1] = 0.9
        y_prob[5, 2] = 0.95
        y_prob = np.where(y_prob == 0, 0.05, y_prob)
        y_prob /= y_prob.sum(axis=1, keepdims=True)

        cm = confusion_matrix_np(y_true, np.argmax(y_prob, axis=1), num_classes=3)
        self.assertEqual(int(cm.sum()), 6)
        self.assertEqual(int(np.trace(cm)), 5)

        report = classification_report_df(y_true, np.argmax(y_prob, axis=1), class_names=["A", "B", "C"])
        self.assertEqual(len(report), 3)

        ece, cal_df = compute_calibration_bins(y_true, y_prob, n_bins=5)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)
        self.assertEqual(len(cal_df), 5)

        summary = summarize_predictions(y_true, y_prob, class_names=["A", "B", "C"])
        self.assertAlmostEqual(summary["accuracy"], 5 / 6, places=5)
        self.assertEqual(summary["total_errors"], 1)

    def test_eda_utilities(self) -> None:
        rng = np.random.default_rng(SEED)
        X = rng.random((200, 784), dtype=np.float32)
        y = np.repeat(np.arange(NUM_CLASSES), 20)
        stats_df, mean_p, std_p = compute_class_statistics(X, y)
        self.assertEqual(len(stats_df), len(CLASS_NAMES))
        self.assertEqual(mean_p.shape, (NUM_CLASSES, 28, 28))
        self.assertEqual(std_p.shape, (NUM_CLASSES, 28, 28))

        sim_df = compute_interclass_similarity(mean_p)
        np.testing.assert_allclose(np.diag(sim_df.values), np.ones(NUM_CLASSES), atol=1e-5)

        pca = compute_pca_analysis(X, y, sample_size=150, seed=SEED)
        self.assertEqual(pca["proj_2d"].shape, (150, 2))
        self.assertGreater(pca["n_components_90"], 0)


if __name__ == "__main__":
    unittest.main()
