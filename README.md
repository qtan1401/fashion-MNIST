# Fashion-MNIST: Exploratory Data Analysis, Optimization Study & Deep Learning Benchmark

A Machine Learning & Data Analysis project on the **Fashion-MNIST** dataset (70,000 grayscale `28×28` apparel images across 10 classes), covering exploratory data analysis, optimizer convergence, regularization techniques, progressive model benchmarking (`Linear → MLP → 2D CNN`), probability calibration, and error analysis.

---

## Project Structure

```text
Fashion-MNIST/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── config.py          # Paths, seed (42), class names, experiment constants
│   ├── data.py            # Auto-loading/caching data pipeline & pure-NumPy stratified split
│   ├── eda.py             # Data quality audit, class prototypes, cosine similarity, SVD PCA
│   ├── models.py          # Softmax Linear, configurable MLP (L1/L2/BN/Dropout), 2D CNN
│   ├── metrics.py         # Confusion matrix, per-class P/R/F1, ECE calibration, error ranking
│   ├── visualize.py       # Publication-quality matplotlib charts
│   ├── train.py           # CLI entry point for full EDA + all 3 experiments
│   └── evaluate.py        # CLI entry point to evaluate saved models on the held-out test set
├── notebooks/
│   └── fashion_mnist_end_to_end.ipynb   # Interactive end-to-end walkthrough
├── reports/
│   ├── results_summary.json             # Exact logged metrics for every experiment
│   └── figures/                         # Generated high-res charts (01–08)
├── models/                              # Saved Keras models (.keras)
└── tests/
    └── test_pipeline.py                 # Unit tests for data, EDA, models, and metrics
```

---

## 1. Exploratory Data Analysis (DA)

Before modeling, `src/eda.py` audits split integrity (`50,000 train / 10,000 val / 10,000 test`, perfectly stratified with 5,000 / 1,000 / 1,000 images per class) and quantifies visual overlap:

- **Visual prototypes & spatial variance:** `Bag` (`0.266`) and `Shirt` (`0.228`) exhibit the highest intra-class pixel variance, while `Sneaker` (`0.131`) and `Trouser` (`0.143`) have the most consistent silhouettes.
- **Pre-modeling overlap prediction:** Cosine similarity between class mean prototypes exceeds `0.98` among `Coat`, `Shirt`, and `Pullover`, predicting where classifiers will struggle.
- **Dimensionality reduction (PCA):** Only **80 PCs** capture **90%** of variance (**177 PCs** for **95%**), with footwear forming well-separated clusters while upper-body garments overlap heavily.

![Class Prototypes and Variance](reports/figures/01_eda_samples_and_prototypes.png)
![Visual Density and Inter-Class Similarity](reports/figures/02_eda_pixel_intensity_and_similarity.png)
![PCA 2D Projection and Explained Variance](reports/figures/03_eda_pca_2d_clusters.png)

---

## 2. Experiment 1: Optimizer Convergence Study

Controlled comparison of 5 optimizers on an identical MLP (`784 → 256 → 128 → 10`, 15 epochs, `seed=42`):

| Optimizer | Batch Size | Update Steps | Train Acc | Val Acc | Best Val Acc | Final Val Loss | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| GD (full-batch) | 50,000 | 15 | 67.63% | 67.87% | 67.87% | 1.0944 | 16.6 |
| Mini-batch SGD | 64 | 11,730 | 87.60% | 86.13% | 86.13% | 0.3925 | 53.1 |
| SGD + Momentum | 64 | 11,730 | 92.41% | 88.43% | 88.52% | **0.3174** | 64.5 |
| RMSprop | 64 | 11,730 | 92.11% | 86.93% | 87.13% | 0.4572 | 74.1 |
| **Adam** | 64 | 11,730 | 93.43% | **88.65%** | **88.90%** | 0.3513 | 77.2 |

![Optimizer Convergence Study](reports/figures/04_optimizer_comparison.png)

---

## 3. Experiment 2: Overfitting & Regularization Study

Controlled low-data regime (**3,000 stratified train samples**, `784 → 512 → 512 → 10` MLP, up to 60 epochs with Adam):

| Configuration | Epochs Run | Train Acc | Val Acc | Val Loss | Train–Val Gap |
|---|---:|---:|---:|---:|---:|
| Baseline (No Reg) | 60 | 97.20% | 82.70% | 0.9538 | 14.50 pp |
| L2 (`1e-3`) | 60 | 92.73% | 81.78% | 0.8481 | 10.95 pp |
| L1 (`1e-4`) | 60 | 93.53% | 82.19% | 0.9724 | 11.34 pp |
| **Dropout (`0.5`)** | 60 | 95.13% | **84.27%** | 0.5575 | 10.86 pp |
| **Early Stopping** | **22** | 94.10% | 83.61% | **0.5000** | 10.49 pp |
| Dropout + L2 + ES | 49 | 92.40% | 84.14% | 0.6567 | **8.26 pp** |

> **Key takeaway:** Validation loss detects overfitting much earlier and more clearly than accuracy because overconfident wrong predictions are heavily penalized by cross-entropy. Combining **Dropout** + **Early Stopping** reduces overfitting while cutting compute.

![Regularization Study](reports/figures/05_regularization_study.png)

---

## 4. Experiment 3: Progressive Model Benchmark (Held-Out Test Set)

All models are trained on the full **50,000** training split, selected strictly on the **10,000** validation split, and evaluated once on the **10,000** held-out test set:

| Model | Parameters | Test Accuracy | Macro F1 | Test Loss | ECE | Train–Test Gap |
|---|---:|---:|---:|---:|---:|---:|
| Softmax Linear Baseline | 7,850 | 84.44% | 84.23% | 0.4438 | 0.0087 | 2.51 pp |
| Tuned MLP (BN + Dropout + LR Schedule) | 236,298 | 89.30% | 89.31% | 0.3096 | 0.0331 | 6.02 pp |
| **2D CNN (Conv-BN-Pool-Dropout)** | **468,778** | **93.50%** | **93.52%** | **0.1857** | **0.0113** | **3.52 pp** |

![Progressive Model Benchmark](reports/figures/06_model_benchmark.png)

---

## 5. Error Analysis, Calibration & Actionable Recommendations

### Per-Class Performance (2D CNN on 10,000 Test Images)

| Class | Precision | Recall | F1-Score | Most Confused With (Count) |
|---|---:|---:|---:|---|
| Trouser | 99.20% | 99.00% | **99.10%** | Dress (7) |
| Bag | 99.00% | 98.80% | **98.90%** | T-shirt/top (3) |
| Sandal | 99.39% | 98.40% | **98.89%** | Sneaker (9) |
| Ankle boot | 97.49% | 97.30% | **97.40%** | Sneaker (24) |
| Sneaker | 96.64% | 97.90% | **97.27%** | Ankle boot (18) |
| Dress | 94.11% | 94.20% | 94.15% | Shirt (24) |
| Coat | 90.03% | 91.20% | 90.61% | Shirt (53) |
| Pullover | 91.60% | 89.40% | 90.49% | Shirt (52) |
| T-shirt/top | 90.23% | 86.80% | 88.48% | Shirt (99) |
| **Shirt** | **78.02%** | **82.00%** | **79.96%** | **T-shirt/top (71)** |

![Confusion Matrix and Per-Class F1](reports/figures/07_confusion_matrix_cnn.png)
![Calibration and High-Confidence Error Analysis](reports/figures/08_error_analysis_and_calibration.png)

### Product / Engineering Recommendations
1. **Confidence-gated routing in production:** Because the 2D CNN is well-calibrated (`ECE = 0.0113`) with a wide confidence gap between correct (`96.3%`) and incorrect (`71.0%`) predictions, routing predictions with confidence `< 0.75` (especially within the `Tops` macro-group) to human/secondary review can dramatically reduce customer-facing misclassifications.
2. **Targeted data augmentation & higher-resolution inputs:** At `28×28` grayscale, collar/button/fabric cues separating `Shirt` from `T-shirt/top` and `Coat` are largely lost; horizontal flips + slight random translations + class-weighted focal loss or higher-resolution RGB inputs would directly target the `Shirt` bottleneck.

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run unit tests
python -m unittest discover -s tests -v

# 3. Evaluate pre-trained models on the held-out test set & regenerate evaluation charts
python -m src.evaluate

# 4. (Optional) Re-run the full end-to-end EDA + training pipeline from scratch
python -m src.train

# Fast smoke-test mode (fewer epochs)
python -m src.train --quick
```

Or open the interactive walkthrough in [notebooks/fashion_mnist_end_to_end.ipynb](notebooks/fashion_mnist_end_to_end.ipynb).
