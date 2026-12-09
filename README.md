# 🫁 3D Medical Image Classification (`NoduleMNIST3D`)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white)
![MedMNIST](https://img.shields.io/badge/Dataset-NoduleMNIST3D-teal)
![IEEE EMBS](https://img.shields.io/badge/IEEE%20EMBS%20CUSB-AI%20Committee-00629B)

End-to-end deep learning pipeline in **PyTorch** for binary classification of 3D chest CT lung nodule volumes ($28 \times 28 \times 28 \times 1$) from **NoduleMNIST3D** into **Benign (`0`)** or **Malignant (`1`)**.

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Pipeline & Tasks Covered](#-pipeline--tasks-covered)
- [Model Architecture](#-model-architecture)
- [Repository Structure](#-repository-structure)
- [Installation & Usage](#-installation--usage)
- [Deliverables](#-deliverables)

---

## 🎯 Overview
This repository implements a complete 3D medical image analysis workflow developed for **IEEE EMBS CUSB AI Committee — Session 3 Assignment**, covering:
- Exploratory 3D volumetric data analysis & multi-planar visualization (**Axial**, **Coronal**, **Sagittal**).
- Leak-free Z-score intensity normalization & 3D spatial/intensity data augmentation.
- Custom **3D Convolutional Neural Network (`3D CNN`)** with **3D Residual Learning**.
- Comparative training experiments addressing class imbalance (`Baseline BCE` vs. `Class-Weighted BCE`).
- Validation-based decision threshold optimization, error analysis, 3D feature map visualization, and model serialization.

---

## 📊 Dataset
We use **NoduleMNIST3D** from the [MedMNIST v2](https://medmnist.com/) benchmark, derived from thoracic CT scans with input dimensions `(28, 28, 28)` and `1` grayscale channel:

| Split | Samples | Class `0` (Benign) | Class `1` (Malignant) | Role |
| :--- | :---: | :---: | :---: | :--- |
| **Training** | 1,158 | Majority | Minority | Model training & 3D augmentation |
| **Validation** | 165 | Majority | Minority | Model selection, early stopping & threshold tuning |
| **Testing** | 310 | Majority | Minority | Held-out final evaluation (evaluated once) |
| **Total** | **1,633** | — | — | Official MedMNIST splits preserved |

> **Data Integrity:** Official splits are strictly maintained without re-splitting, and the test set is completely isolated from training and threshold selection.

---

## 🔬 Pipeline & Tasks Covered

1. **Task 1 — Dataset Understanding & Exploration:** Inspects tensor shapes, `dtypes`, class proportions, missing/invalid/duplicate checks, class distribution plots, and orthogonal 2D slices (`Axial`, `Coronal`, `Sagittal`) + Maximum Intensity Projections (MIP).
2. **Task 2 — Data Preprocessing:** Rescales raw `uint8` intensities $[0, 255] \to [0, 1]$, applies training-set Z-score standardization, reshapes volumes to `(N, 1, 28, 28, 28)`, and casts labels to `float32`.
3. **Task 3 — Data Pipeline & Augmentation:** Implements PyTorch `DataLoader` with mini-batching (`batch_size=32`), training-only shuffling, in-memory tensor caching, page-locked prefetching (`pin_memory=True`), and training-only 3D augmentations (random axis flips, $90^\circ$ axial rotations, intensity jitter, and Gaussian noise).
4. **Task 4 — Custom 3D CNN Architecture:** Combines `Conv3d`, `BatchNorm3d`, `ReLU`, `MaxPool3d`, Global Average Pooling (`AdaptiveAvgPool3d`), `Dropout`, and a `Sigmoid` classification head.
5. **Task 5 — Residual Learning:** Enhances feature extraction with `ResidualBlock3D` modules featuring identity and $1 \times 1 \times 1$ `Conv3d` projection shortcuts for unimpeded gradient propagation.
6. **Task 6 — Model Training & Experiments:** Trains with `AdamW`, `ReduceLROnPlateau`, Early Stopping, and Model Checkpointing, comparing:
   - **Experiment 1 (Baseline):** Standard `BCEWithLogitsLoss`.
   - **Experiment 2 (Class-Imbalance Handling):** Weighted `BCEWithLogitsLoss` with `pos_weight = N_neg / N_pos`.
7. **Task 7 — Model Evaluation:** Evaluates **Accuracy**, **Precision**, **Recall (Sensitivity)**, **Specificity**, **F1-Score**, **Balanced Accuracy**, **ROC-AUC**, and **PR-AUC**, along with Confusion Matrix, ROC, and Precision-Recall curves.
8. **Task 8 — Threshold Optimization:** Sweeps thresholds $\tau \in [0.15, 0.85]$ on the validation set to maximize **Balanced Accuracy**, analyzing the Precision–Recall–Specificity trade-off before final test evaluation.
9. **Task 9 — Error Analysis & Feature Visualization:** Visualizes orthogonal views of top **False Positive** and **False Negative** test cases, inspects learned 3D convolutional feature maps, and discusses resolution and dataset limitations.
10. **Task 10 — Model Saving & Reusability:** Exports trained weights, selected threshold $\tau^*$, and preprocessing statistics, reloading the model to verify prediction consistency ($\max \vert{}\Delta p\vert{} < 10^{-6}$).

---

## 🧠 Model Architecture

```text
Input (1 × 28 × 28 × 28)
   │
   ▼
Stem: Conv3d(1 → 32, k=3) → BatchNorm3d → ReLU → MaxPool3d(2)   [32 × 14 × 14 × 14]
   │
   ▼
ResidualBlock3D(32 → 64) + 1×1×1 Conv3d Shortcut               [64 × 14 × 14 × 14]
   │
   ▼
MaxPool3d(2)                                                   [64 × 7 × 7 × 7]
   │
   ▼
ResidualBlock3D(64 → 128) + 1×1×1 Conv3d Shortcut              [128 × 7 × 7 × 7]
   │
   ▼
AdaptiveAvgPool3d(1) → Flatten                                 [128]
   │
   ▼
Dropout(0.35) → Linear(128 → 64) → ReLU → Dropout(0.35) → Linear(64 → 1) → Sigmoid
```

---

## 📁 Repository Structure

```text
├── Assignment_3_NoduleMNIST3D.ipynb                  # Complete documented Jupyter Notebook (Tasks 1–10)
├── README.md                                         # Repository documentation
└── artifacts/
    ├── exp1_baseline_best.pt                         # Best checkpoint from Baseline experiment
    ├── exp2_weighted_best.pt                         # Best checkpoint from Class-Weighted experiment
    ├── nodule3d_rescnn_bundle.pt                     # Final saved model weights & metadata bundle
    └── preprocessing_and_threshold_config.json       # Saved normalization stats & optimal threshold
```

---

## 🚀 Installation & Usage

### 1. Clone the Repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Install Dependencies
```bash
pip install medmnist torch torchvision scikit-learn matplotlib seaborn pandas
```

### 3. Run the Notebook
Open `Assignment_3_NoduleMNIST3D.ipynb` in **Google Colab** (GPU recommended) or **Jupyter Notebook** and run all cells sequentially (`Run All`). The `medmnist` package will automatically download `NoduleMNIST3D` using the official data splits.

---

## 📦 Deliverables
- **`Assignment_3_NoduleMNIST3D.ipynb`:** Self-contained, reproducible notebook containing all Markdown explanations, visualizations, experiment comparisons, and evaluation results.
- **`artifacts/nodule3d_rescnn_bundle.pt` & `preprocessing_and_threshold_config.json`:** Serialized model weights, architecture configuration, optimal validation threshold, and preprocessing parameters.

---

## 👤 Author
**Habiba Ahmed Farhat**  
Biomedical Engineering Undergraduate | IEEE EMBS CUSB AI Committee
