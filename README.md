# Task 1: Titanic Dataset Cleaning & Preprocessing Pipeline

A modular, leak-free data cleaning and preprocessing pipeline built in Python for the Titanic dataset. The script supports both the Kaggle CSV schema (`Titanic-Dataset.csv` / `train.csv`) and the Seaborn `titanic` dataset automatically.

---

## Project Structure

```text
task_1_preprocessing/
├── preprocessing_code.py          # End-to-end preprocessing pipeline
├── titanic.csv                    # Raw input dataset (891 rows)
├── titanic_train_cleaned.csv      # Cleaned, outlier-filtered & scaled training set (621 rows, 13 cols)
├── titanic_test_cleaned.csv       # Cleaned & scaled test set (179 rows, 13 cols)
├── fare_outliers_comparison_new.png   # Before/after boxplot of training fare outliers
└── README.md                      # Documentation
```

---

## Preprocessing Workflow

1. **Schema-Agnostic Data Loading (`load_data`)**
   * Automatically detects local Kaggle (`Titanic-Dataset.csv`, `train.csv`) or Seaborn (`titanic.csv`) files and falls back to `seaborn.load_dataset("titanic")` if none exist locally.
   * Normalizes all column headers to lowercase so both dataset schemas run seamlessly.

2. **Missing Value & Sparse Column Handling (`handle_missing_values`)**
   * **Numerical Imputation:** Fills missing `age` and `fare` values with their respective column medians to remain robust against skewed distributions.
   * **Categorical Imputation:** Fills missing `embarked` and `embark_town` entries using the mode.
   * **Feature Pruning:** Drops `deck`/`cabin` (~77% missing values) along with high-cardinality identifier/text fields (`passengerid`, `name`, `ticket`).

3. **Feature Encoding & Redundancy Removal (`encode_and_clean_features`)**
   * Applies one-hot encoding (`pd.get_dummies(..., drop_first=True)`) to categorical features (`sex`, `embarked`, `who`, and `class` when `pclass` is absent).
   * Casts boolean flags (`adult_male`, `alone`) to binary integers (`0`/`1`).
   * Removes duplicate (`embark_town`, redundant `class`) and target-leakage (`alive`) columns.

4. **Leak-Free Train/Test Split, Outlier Removal & Scaling (`split_clean_and_scale`)**
   * Splits data 80/20 (`random_state=42`, stratified on `survived`) **before** any statistical filtering or scaling to prevent test-set data leakage.
   * **Outlier Handling:** Removes extreme `fare` outliers strictly from the training set using the $1.5 \times \text{IQR}$ rule (`712` $\rightarrow$ `621` rows), keeping the test set (`179` rows) untouched for realistic evaluation, and exports `fare_outliers_comparison.png`.
   * **Standardization:** Fits `StandardScaler` exclusively on `X_train` (`mean = 0.0`, `std = 1.0`) for `age`, `fare`, `sibsp`, and `parch`, then applies the learned transformation to `X_test`.

---

## How to Run

```bash

# Run the preprocessing pipeline

python preprocessing_code.py
```

### Dependencies
* Python 3.11+
* `pandas`, `scikit-learn`, `matplotlib`, `seaborn`

---

## Visual Verification

![Fare Outliers Comparison](fare_outliers_comparison_new.png)
