"""
BDA700 Health Analytics, Project Milestone 2
Part A: Train and save the classification model

Group: Harleen Kaur, Mahdi Rasoulitilehnoei

Steps (matching the milestone instructions):
  1. Import libraries
  2. Load dataset (UCI Heart Disease, Cleveland cohort)
  3. Split data (stratified 80/20 train/test)
  4. Build pipeline (imputation, scaling, one-hot encoding, classifier)
  5. Train model (compare candidates with 5-fold cross-validation, then fit)
  6. Save model (classification_model.joblib) and its evaluation (model_metrics.json)

Run:  python train_model.py
"""

# ---------------------------------------------------------------------------
# 1. Import libraries
# ---------------------------------------------------------------------------
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).parent
RANDOM_STATE = 42

UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
LOCAL_DATA = HERE / "heart_cleveland.csv"

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
# Measurements and counts: impute the median, then standardize.
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
# Yes/no flags: already 0/1, impute the most frequent value.
BINARY = ["sex", "fbs", "exang"]
# Unordered categories: impute the most frequent value, then one-hot encode.
CATEGORICAL = ["cp", "restecg", "slope", "thal"]


# ---------------------------------------------------------------------------
# 2. Load dataset
# ---------------------------------------------------------------------------
def load_data() -> tuple[pd.DataFrame, str]:
    """Load the processed Cleveland file from UCI, or the local copy if offline."""
    try:
        df = pd.read_csv(UCI_URL, names=FEATURES + ["num"], na_values="?")
        df = df.apply(pd.to_numeric, errors="coerce")
        # Binarize the target as in Milestone 1: 0 = no disease, 1 to 4 = disease.
        df["heart_disease"] = (df["num"] > 0).astype(int)
        df = df.drop(columns="num")
        return df, "UCI Machine Learning Repository"
    except Exception:
        return pd.read_csv(LOCAL_DATA), str(LOCAL_DATA.relative_to(HERE))


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("binary", SimpleImputer(strategy="most_frequent"), BINARY),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])


def main() -> None:
    df, source = load_data()
    print(f"Loaded {len(df)} patients from {source}")
    print("Missing values:", df[FEATURES].isna().sum()[lambda s: s > 0].to_dict())
    print("Class balance:", df["heart_disease"].value_counts().to_dict())

    X = df[FEATURES]
    y = df["heart_disease"]

    # -----------------------------------------------------------------------
    # 3. Split data (stratified, so both sets keep the same class balance)
    # -----------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} patients, test: {len(X_test)} patients")

    # -----------------------------------------------------------------------
    # 4. Build pipeline and 5. train: compare candidate classifiers with
    #    5-fold cross-validation on the training set only.
    # -----------------------------------------------------------------------
    candidates = {
        "Logistic regression": LogisticRegression(max_iter=5000),
        "Random forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
        "Gradient boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "Support vector machine": SVC(random_state=RANDOM_STATE),
        "k-nearest neighbours": KNeighborsClassifier(n_neighbors=15),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["roc_auc", "accuracy", "recall", "precision", "f1"]
    comparison = []
    for name, clf in candidates.items():
        pipe = Pipeline([("preprocess", build_preprocessor()), ("model", clf)])
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        row = {"model": name}
        for metric in scoring:
            row[metric] = float(scores[f"test_{metric}"].mean())
            row[f"{metric}_sd"] = float(scores[f"test_{metric}"].std())
        comparison.append(row)
    comparison = sorted(comparison, key=lambda r: r["roc_auc"], reverse=True)
    print("\nCross-validated comparison (training set, 5 folds):")
    print(pd.DataFrame(comparison)[["model", "roc_auc", "accuracy", "recall", "precision", "f1"]].round(3).to_string(index=False))

    # Logistic regression is kept when it is within 0.01 AUC of the best model,
    # because its coefficients let the app explain each prediction.
    best = comparison[0]
    logreg = next(r for r in comparison if r["model"] == "Logistic regression")
    chosen = "Logistic regression" if best["roc_auc"] - logreg["roc_auc"] <= 0.01 else best["model"]
    print(f"\nChosen model: {chosen}")

    # Tune the chosen model's main setting with cross-validation.
    pipe = Pipeline([("preprocess", build_preprocessor()), ("model", candidates[chosen])])
    grids = {
        "Logistic regression": {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
        "Random forest": {"model__max_depth": [3, 5, None], "model__min_samples_leaf": [1, 3, 5]},
        "Gradient boosting": {"model__learning_rate": [0.03, 0.1], "model__max_depth": [2, 3]},
        "Support vector machine": {"model__C": [0.1, 1, 10]},
        "k-nearest neighbours": {"model__n_neighbors": [5, 9, 15, 21]},
    }
    search = GridSearchCV(pipe, grids[chosen], cv=cv, scoring="roc_auc")
    search.fit(X_train, y_train)
    model = search.best_estimator_
    print(f"Best setting: {search.best_params_} (CV AUC {search.best_score_:.3f})")

    # -----------------------------------------------------------------------
    # Evaluate on the held-out test set
    # -----------------------------------------------------------------------
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    test_metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
    }
    print("\nTest set results:")
    for k, v in test_metrics.items():
        print(f"  {k:<12}{v:.3f}")
    print(f"  confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}")

    # The test set is small (61 patients), so we report 95% bootstrap
    # confidence intervals instead of single numbers only.
    rng = np.random.default_rng(RANDOM_STATE)
    y_arr = y_test.to_numpy()
    boot = {k: [] for k in test_metrics}
    for _ in range(2000):
        idx = rng.integers(0, len(y_arr), len(y_arr))
        yb, pb, prb = y_arr[idx], pred[idx], proba[idx]
        if len(np.unique(yb)) < 2:
            continue
        tnb, fpb, fnb, tpb = confusion_matrix(yb, pb, labels=[0, 1]).ravel()
        boot["accuracy"].append(accuracy_score(yb, pb))
        boot["precision"].append(precision_score(yb, pb, zero_division=0))
        boot["recall"].append(recall_score(yb, pb))
        boot["specificity"].append(tnb / (tnb + fpb))
        boot["f1"].append(f1_score(yb, pb))
        boot["roc_auc"].append(roc_auc_score(yb, prb))
    test_ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boot.items()}
    brier = brier_score_loss(y_test, proba)
    print("  95% bootstrap confidence intervals:")
    for k, (lo, hi) in test_ci.items():
        print(f"    {k:<12}{lo:.3f} to {hi:.3f}")
    print(f"  Brier score (probability accuracy, lower is better): {brier:.3f}")

    fpr, tpr, _ = roc_curve(y_test, proba)

    # -----------------------------------------------------------------------
    # 6. Save the model and its evaluation
    # -----------------------------------------------------------------------
    joblib.dump(model, HERE / "classification_model.joblib")
    metrics = {
        "data_source": source,
        "n_patients": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "features": FEATURES,
        "chosen_model": chosen,
        "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
        "cv_auc_tuned": float(search.best_score_),
        "cv_comparison": comparison,
        "test_metrics": {k: float(v) for k, v in test_metrics.items()},
        "test_ci": test_ci,
        "brier_score": float(brier),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc_curve": {"fpr": [float(v) for v in fpr], "tpr": [float(v) for v in tpr]},
        "threshold": 0.5,
        "random_state": RANDOM_STATE,
        "test_index": [int(i) for i in X_test.index],
        "sklearn_version": sklearn.__version__,
    }
    with open(HERE / "model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nSaved classification_model.joblib and model_metrics.json")


if __name__ == "__main__":
    main()
