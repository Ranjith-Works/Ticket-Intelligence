"""Phase 3: train + compare ML models to predict Ticket Category.

Features (all known at ticket-creation time -> no target leakage):
  - TF-IDF of cleaned Issue Description  (Phase-4 pipeline)
  - One-hot of Product + Priority
  - Scaled DescLength
Models: Logistic Regression, Random Forest, Linear SVM.
Does: train/test split, 5-fold CV, GridSearch tuning, compares
Accuracy/Precision/Recall/F1/ROC-AUC (macro, OVR), saves best via joblib.

Run:  python -m src.train_model
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.svm import LinearSVC

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import PATHS, RANDOM_SEED
from src.nlp_pipeline import clean_text

# Category is predicted from the issue TEXT (always available at inference),
# plus Product as a one-hot side feature. DescLength/Priority were intentionally
# dropped from the classifier: length caused out-of-distribution extrapolation on
# long tickets, and Priority is not reliably known when a customer files a ticket.
TEXT_COL = "clean_desc"
CAT_COLS = ["Product"]


def load_features() -> pd.DataFrame:
    df = pd.read_csv(PATHS.DATA_CLEAN)
    df[TEXT_COL] = df["Issue Description"].astype(str).map(clean_text)
    df["Product"] = df["Product"].astype(str)
    return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("txt", TfidfVectorizer(max_features=3000, ngram_range=(1, 2),
                                min_df=2, sublinear_tf=True), TEXT_COL),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])


def model_grids():
    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            {"clf__C": [0.5, 1.0, 3.0]},
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=RANDOM_SEED, class_weight="balanced"),
            {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 30]},
        ),
        "SVM": (
            CalibratedClassifierCV(
                LinearSVC(class_weight="balanced", random_state=RANDOM_SEED),
                ensemble=False),
            {"clf__estimator__C": [0.5, 1.0, 3.0]},
        ),
    }


def evaluate(pipe, X_test, y_test, classes) -> dict:
    y_pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)
    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision_macro": round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4),
        "recall_macro": round(recall_score(y_test, y_pred, average="macro", zero_division=0), 4),
        "f1_macro": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
        "roc_auc_ovr": round(roc_auc_score(y_test, proba, multi_class="ovr", average="macro"), 4),
    }


def main() -> None:
    df = load_features()
    X = df[[TEXT_COL] + CAT_COLS]
    le = LabelEncoder()
    y = le.fit_transform(df["Category"])

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    results, best_name, best_f1, best_pipe = {}, None, -1.0, None
    for name, (clf, grid) in model_grids().items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
        # n_jobs=1: loky parallel workers re-exec __main__ on Windows 'spawn',
        # which breaks when this runs under run_all.py. Grids are small -> serial
        # is fast and fully robust.
        gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=1)
        gs.fit(X_tr, y_tr)
        metrics = evaluate(gs.best_estimator_, X_te, y_te, le.classes_)
        metrics["cv_f1_macro"] = round(gs.best_score_, 4)
        metrics["best_params"] = gs.best_params_
        results[name] = metrics
        print(f"[{name}] cv_f1={metrics['cv_f1_macro']} test_f1={metrics['f1_macro']} "
              f"acc={metrics['accuracy']} auc={metrics['roc_auc_ovr']}")
        if metrics["f1_macro"] > best_f1:
            best_f1, best_name, best_pipe = metrics["f1_macro"], name, gs.best_estimator_

    print(f"\nBEST: {best_name} (test f1_macro={best_f1})")
    print("\nClassification report (best model):")
    print(classification_report(y_te, best_pipe.predict(X_te), target_names=le.classes_))

    PATHS.MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, PATHS.MODEL_FILE)
    joblib.dump(le, PATHS.LABEL_ENCODER)
    with open(PATHS.METRICS, "w") as f:
        json.dump({"best_model": best_name, "results": results,
                   "classes": le.classes_.tolist()}, f, indent=2)
    print(f"\nSaved model -> {PATHS.MODEL_FILE}")
    print(f"Saved metrics -> {PATHS.METRICS}")


if __name__ == "__main__":
    main()
