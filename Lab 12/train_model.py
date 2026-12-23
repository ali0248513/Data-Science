"""
Lab 12 OEL - Building and Testing a Streamlit Prediction Website
Name: Ali Mustafa | Reg No: 235141

Trains two pipelines on the UCI Bike Sharing (hourly) dataset:
  1. Linear Regression  -> predicts the exact hourly rental count (cnt)
  2. A classifier        -> alerts when demand is likely to reach station
                             capacity (cnt >= CUTOFF)

Both fitted pipelines, along with metadata needed by the website
(feature order, units, cutoff, class labels, scores), are written to
model/models.joblib.
"""

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    mean_absolute_error,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = os.path.join("data", "hour.csv")
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "models.joblib")
CUTOFF = 100  # rentals at/above this count trigger the capacity alert
RANDOM_STATE = 42

NUMERIC_FEATURES = ["temp", "hum", "windspeed"]
CATEGORICAL_FEATURES = ["season", "hr", "holiday", "weekday", "workingday", "weathersit"]
FEATURE_ORDER = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# The dataset stores temp/hum/windspeed normalised to these maxima (see Readme.txt).
TEMP_MAX = 41.0
HUM_MAX = 100.0
WIND_MAX = 67.0


def investigate(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("PANDAS INVESTIGATION")
    print("=" * 60)
    print("\n-- df.info() --")
    df.info()
    print("\n-- missing values per column --")
    print(df.isna().sum())
    print("\n-- duplicated rows --")
    print(df.duplicated().sum())
    print(f"\nRow count before cleaning: {len(df)}")


def main():
    raw = pd.read_csv(DATA_PATH)
    investigate(raw)

    # Cleaning decision: the dataset has no missing values and no duplicated
    # rows (each row is a unique hour timestamp), so every row is retained.
    # Repeated hour/weekday combinations across different dates are valid
    # repeated measurements, not duplicates, so they are kept.
    df = raw.drop_duplicates().dropna().reset_index(drop=True)
    print(f"Row count after cleaning: {len(df)}")

    # Binary label for the classifier (capacity alert). casual/registered are
    # excluded because they sum to cnt and would leak the target.
    df["high_demand"] = (df["cnt"] >= CUTOFF).astype(int)

    # This is hourly time-series data, so the test set must be the most
    # recent rows rather than a random sample.
    df = df.sort_values(["dteday", "hr"]).reset_index(drop=True)
    n = len(df)
    n_train = int(n * 0.6)
    n_val = int(n * 0.2)

    train_df = df.iloc[:n_train]
    val_df = df.iloc[n_train:n_train + n_val]
    test_df = df.iloc[n_train + n_val:]

    print(f"\nSplit sizes -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")
    print("Class counts (train):")
    print(train_df["high_demand"].value_counts())
    print("\nMean cnt by hour of day (train), first 6 hours:")
    print(train_df.groupby("hr")["cnt"].mean().head(6))
    # Pattern: demand peaks sharply at commuting hours (around hr 8 and hr 17),
    # which is why `hr` is kept as a categorical feature rather than dropped.

    X_train, y_train_reg = train_df[FEATURE_ORDER], train_df["cnt"]
    X_val, y_val_reg = val_df[FEATURE_ORDER], val_df["cnt"]
    X_test, y_test_reg = test_df[FEATURE_ORDER], test_df["cnt"]

    y_train_clf = train_df["high_demand"]
    y_val_clf = val_df["high_demand"]
    y_test_clf = test_df["high_demand"]

    preprocessor = ColumnTransformer(
        transformers=[("scale", StandardScaler(), NUMERIC_FEATURES)],
        remainder="passthrough",
    )

    # ---------------- Regression ----------------
    reg_pipeline = Pipeline([
        ("prep", preprocessor),
        ("model", LinearRegression()),
    ])
    reg_pipeline.fit(X_train, y_train_reg)
    val_pred = reg_pipeline.predict(X_val)
    reg_val_mae = mean_absolute_error(y_val_reg, val_pred)

    baseline_pred = np.full_like(y_val_reg, fill_value=train_df["cnt"].median(), dtype=float)
    baseline_val_mae = mean_absolute_error(y_val_reg, baseline_pred)

    print("\n" + "=" * 60)
    print("REGRESSION (validation)")
    print("=" * 60)
    print(f"Linear Regression MAE: {reg_val_mae:.2f} rentals")
    print(f"Median baseline MAE:   {baseline_val_mae:.2f} rentals")

    # ---------------- Classification ----------------
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=RANDOM_STATE),
        "SVM": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
    }

    print("\n" + "=" * 60)
    print("CLASSIFIER COMPARISON (validation) - primary metric: Recall")
    print("=" * 60)

    results = {}
    for name, clf in classifiers.items():
        pipe = Pipeline([("prep", preprocessor), ("model", clf)])
        pipe.fit(X_train, y_train_clf)
        pred = pipe.predict(X_val)
        rec = recall_score(y_val_clf, pred)
        prec = precision_score(y_val_clf, pred)
        results[name] = {"pipeline": pipe, "recall": rec, "precision": prec}
        print(f"{name:22s}  recall={rec:.3f}  precision={prec:.3f}")

    # A missed capacity shortage costs the operator more than an unnecessary
    # delivery, so recall is the primary metric used to pick the classifier.
    best_name = max(results, key=lambda k: results[k]["recall"])
    best_pipeline = results[best_name]["pipeline"]
    print(f"\nSelected classifier: {best_name} (highest validation recall)")

    # ---------------- Final test evaluation (once) ----------------
    test_pred_reg = reg_pipeline.predict(X_test)
    test_mae = mean_absolute_error(y_test_reg, test_pred_reg)

    test_pred_clf = best_pipeline.predict(X_test)
    test_recall = recall_score(y_test_clf, test_pred_clf)
    test_precision = precision_score(y_test_clf, test_pred_clf)
    cm = confusion_matrix(y_test_clf, test_pred_clf)

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS (evaluated once)")
    print("=" * 60)
    print(f"Regression test MAE: {test_mae:.2f} rentals")
    print(f"{best_name} test recall:    {test_recall:.3f}")
    print(f"{best_name} test precision: {test_precision:.3f}")
    print(f"Confusion matrix [[TN FP][FN TP]]:\n{cm}")

    # ---------------- Save everything the app needs ----------------
    os.makedirs(MODEL_DIR, exist_ok=True)
    bundle = {
        "regressor": reg_pipeline,
        "classifier": best_pipeline,
        "classifier_name": best_name,
        "feature_order": FEATURE_ORDER,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "cutoff": CUTOFF,
        "class_labels": {0: "Below capacity", 1: "At/above capacity"},
        "units": {
            "temp": "Celsius (0-41)",
            "hum": "relative humidity % (0-100)",
            "windspeed": "normalised wind speed (0-67)",
        },
        "norm_max": {"temp": TEMP_MAX, "hum": HUM_MAX, "windspeed": WIND_MAX},
        "scores": {
            "reg_val_mae": reg_val_mae,
            "baseline_val_mae": baseline_val_mae,
            "reg_test_mae": test_mae,
            "clf_val_table": {k: {"recall": v["recall"], "precision": v["precision"]} for k, v in results.items()},
            "clf_test_recall": test_recall,
            "clf_test_precision": test_precision,
            "confusion_matrix": cm.tolist(),
        },
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"\nSaved pipelines and metadata to {MODEL_PATH}")


if __name__ == "__main__":
    main()
