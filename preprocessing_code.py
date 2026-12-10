"""
Titanic Dataset Cleaning and Preprocessing Pipeline
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(filepath=None):
    """Load the Titanic dataset from CSV (or fallback to seaborn) with normalized headers."""
    candidate_files = (
        [filepath]
        if filepath
        else ["Titanic-Dataset.csv", "train.csv", "titanic.csv"]
    )

    df = None
    for path in candidate_files:
        if path and Path(path).exists():
            df = pd.read_csv(path)
            break

    if df is None:
        df = sns.load_dataset("titanic")
        df.to_csv("titanic.csv", index=False)

    # Normalize column names so both Kaggle (capitalized) and Seaborn (lowercase) schemas work
    df.columns = df.columns.str.strip().str.lower()
    return df


def handle_missing_values(df):
    """Impute numeric gaps with median, categorical gaps with mode, and drop sparse/ID columns."""
    df_clean = df.copy()

    # Fill numeric missing values with median (robust to skewness)
    for col in ["age", "fare"]:
        if col in df_clean.columns and df_clean[col].isnull().any():
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    # Fill categorical missing values with mode
    for col in ["embarked", "embark_town"]:
        if col in df_clean.columns and df_clean[col].isnull().any():
            df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])

    # Drop high-missingness ('deck'/'cabin') and high-cardinality text/ID columns
    sparse_or_id_cols = [
        c for c in ["deck", "cabin", "passengerid", "name", "ticket"] if c in df_clean.columns
    ]
    df_clean = df_clean.drop(columns=sparse_or_id_cols)

    return df_clean


def encode_and_clean_features(df):
    """One-hot encode categoricals, convert booleans to int, and remove redundant/leakage columns."""
    if "pclass" in df.columns and "class" in df.columns:
        df = df.drop(columns=["class"])

    categorical_cols = [c for c in ["sex", "embarked", "class", "who"] if c in df.columns]
    df_encoded = pd.get_dummies(
        df,
        columns=categorical_cols,
        drop_first=True,
        dtype=int,
    )

    # Convert boolean flags to binary integers
    for col in ["adult_male", "alone"]:
        if col in df_encoded.columns:
            df_encoded[col] = df_encoded[col].astype(int)

    # Drop duplicate ('embark_town') and target-leakage ('alive') features
    cols_to_drop = [c for c in ["embark_town", "alive"] if c in df_encoded.columns]
    df_encoded = df_encoded.drop(columns=cols_to_drop)

    return df_encoded


def remove_fare_outliers_train(X_train, y_train, save_plots=True):
    """Filter extreme 'fare' outliers strictly on training data using the 1.5 * IQR rule."""
    q1 = X_train["fare"].quantile(0.25)
    q3 = X_train["fare"].quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    mask = (X_train["fare"] >= lower_bound) & (X_train["fare"] <= upper_bound)
    X_train_filtered = X_train.loc[mask].copy()
    y_train_filtered = y_train.loc[mask].copy()

    if save_plots:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        sns.boxplot(x=X_train["fare"], ax=axes[0])
        axes[0].set_title("Fare Before IQR Outlier Removal")
        sns.boxplot(x=X_train_filtered["fare"], ax=axes[1])
        axes[1].set_title("Fare After IQR Outlier Removal")
        plt.tight_layout()
        plt.savefig("fare_outliers_comparison_new.png", dpi=150)
        print(" Plot saved!")
        plt.close()

    return X_train_filtered, y_train_filtered


def split_clean_and_scale(df, target_col="survived", test_size=0.2, random_state=42):
    """Split features/target, filter training outliers, and standardize numerical features without leakage."""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Remove extreme outliers from training set only (preventing test-set leakage)
    X_train, y_train = remove_fare_outliers_train(X_train, y_train, save_plots=True)

    cols_to_scale = [c for c in ["age", "fare", "sibsp", "parch"] if c in X_train.columns]
    scaler = StandardScaler()

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    # Fit scaler strictly on training data to prevent data leakage
    X_train_scaled[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
    X_test_scaled[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

    return X_train_scaled, X_test_scaled, y_train, y_test


def main():
    df_raw = load_data()
    print(f"Raw shape: {df_raw.shape}")

    df_clean = handle_missing_values(df_raw)
    df_encoded = encode_and_clean_features(df_clean)
    print(f"After missing-value handling & encoding: {df_encoded.shape}")

    X_train_scaled, X_test_scaled, y_train, y_test = split_clean_and_scale(df_encoded)

    # Final verification
    assert X_train_scaled.isna().sum().sum() == 0, "NaNs found in X_train_scaled"
    assert X_test_scaled.isna().sum().sum() == 0, "NaNs found in X_test_scaled"
    assert X_train_scaled.select_dtypes(include="object").empty, "Unencoded text columns remain"

    # Save processed outputs for submission
    X_train_scaled.assign(survived=y_train).to_csv("titanic_train_cleaned.csv", index=False)
    X_test_scaled.assign(survived=y_test).to_csv("titanic_test_cleaned.csv", index=False)

    print(f"X_train_scaled shape (post-IQR): {X_train_scaled.shape}")
    print(f"X_test_scaled shape:             {X_test_scaled.shape}")
    print("\nTraining scaled stats (mean & std):")
    print(X_train_scaled[["age", "fare", "sibsp", "parch"]].agg(["mean", "std"]).round(2))


if __name__ == "__main__":
    main()
