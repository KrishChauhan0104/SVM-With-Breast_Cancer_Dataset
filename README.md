# 🧠 Breast Cancer Classification with SVM

This project demonstrates a complete binary classification workflow using Support Vector Machines (SVM) on the Breast Cancer Wisconsin dataset. It includes data preprocessing, model training with linear and RBF kernels, hyperparameter tuning, decision boundary visualization, and performance evaluation via cross-validation.

---

## 📦 Dataset

- **Source**: [Kaggle - Breast Cancer Wisconsin (Diagnostic) Data Set](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)
- **Target**: `diagnosis` (Malignant = 1, Benign = 0)
- **Features**: 30 numeric features derived from digitized images of fine needle aspirate (FNA) of breast mass.

---

## 🛠️ Workflow Overview

### 1. Data Preparation
- Load CSV and drop irrelevant columns (`id`, `Unnamed: 32`)
- Encode target labels (`M` → 1, `B` → 0)
- Standardize features using `StandardScaler`
- Train-test split (80/20)

### 2. Model Training
- Train SVM with:
  - **Linear Kernel**
  - **RBF Kernel** (`gamma='scale'`)
- Evaluate using `classification_report`

### 3. Visualization
- Apply PCA to reduce features to 2D
- Plot decision boundary using `matplotlib` and `seaborn`

### 4. Hyperparameter Tuning
- Use `GridSearchCV` to tune:
  - `C`: [0.1, 1, 10, 100]
  - `gamma`: ['scale', 0.01, 0.1, 1]
- Select best model based on cross-validated accuracy

### 5. Cross-Validation
- Perform 10-fold cross-validation on best model
- Report mean accuracy

---

## 📊 Results Summary

| Kernel | Accuracy | Precision | Recall | F1 Score |
|--------|----------|-----------|--------|----------|
| Linear | ~96%     | High      | High   | High     |
| RBF    | ~98%     | High      | High   | High     |

- Best hyperparameters (via GridSearch): `C=1`, `gamma=scale`, `kernel='rbf'`
- Cross-validation accuracy: ~91%

---


