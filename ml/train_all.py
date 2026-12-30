"""Reproducible ML training, comparison, calibration, and portable export pipeline.

Usage:
    python -m ml.train_all
    python -m ml.train_all --disease diabetes
"""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODEL_CARD_PATH = BASE_DIR / "ml" / "MODEL_CARD.md"
RANDOM_STATE = 42

ALZ_FAMILY_COL = "Family History of Alzheimer\u2019s"
ALZ_GENETIC_COL = "Genetic Risk Factor (APOE-\u03b54 allele)"
ALZ_TARGET_COL = "Alzheimer\u2019s Diagnosis"


@dataclass(frozen=True)
class DiseaseSpec:
    key: str
    display_name: str
    csv_file: str
    feature_columns: list[str]
    feature_labels: dict[str, str]
    target_column: str
    categorical_maps: dict[str, dict[str, int]]
    target_map: dict[Any, int] | None
    zero_as_missing_cols: list[str]
    dataset_note: str
    positive_label: str
    negative_label: str


SPECS: dict[str, DiseaseSpec] = {
    "alzheimers": DiseaseSpec(
        key="alzheimers",
        display_name="Alzheimer's",
        csv_file="alzheimers_data.csv",
        feature_columns=["Age", "Cognitive Test Score", ALZ_FAMILY_COL, ALZ_GENETIC_COL],
        feature_labels={
            "Age": "Age (years)",
            "Cognitive Test Score": "Cognitive Test Score",
            ALZ_FAMILY_COL: "Family History of Alzheimer's",
            ALZ_GENETIC_COL: "APOE-e4 Genetic Risk",
        },
        target_column=ALZ_TARGET_COL,
        categorical_maps={
            ALZ_FAMILY_COL: {"No": 0, "Yes": 1},
            ALZ_GENETIC_COL: {"No": 0, "Yes": 1},
        },
        target_map={"No": 0, "Yes": 1},
        zero_as_missing_cols=[],
        dataset_note=(
            "Public multi-country tabular Alzheimer's risk dataset (74,283 rows). "
            "Compact 4-feature subset selected to match the web screening form."
        ),
        positive_label="High Risk",
        negative_label="Low Risk",
    ),
    "diabetes": DiseaseSpec(
        key="diabetes",
        display_name="Diabetes",
        csv_file="PIMA_diabetes_dataset_synthv2.0.csv",
        feature_columns=["Glucose", "BMI", "Age", "DiabetesPedigreeFunction"],
        feature_labels={
            "Glucose": "Fasting Glucose (mg/dL)",
            "BMI": "Body Mass Index (BMI)",
            "Age": "Age (years)",
            "DiabetesPedigreeFunction": "Family History (DPF)",
        },
        target_column="Outcome",
        categorical_maps={},
        target_map=None,
        zero_as_missing_cols=["Glucose", "BMI"],
        dataset_note=(
            "Synthetic PIMA Diabetes v2.0 dataset (50,000 rows). "
            "Physiologically impossible 0 values in Glucose/BMI are treated as missing "
            "and median-imputed strictly on training folds. Not clinical patient data."
        ),
        positive_label="Yes (Diabetic)",
        negative_label="No (Non-Diabetic)",
    ),
    "cancer": DiseaseSpec(
        key="cancer",
        display_name="Cancer",
        csv_file="The_Cancer_data_1500_V2.csv",
        feature_columns=[
            "Age",
            "Gender",
            "BMI",
            "Smoking",
            "GeneticRisk",
            "PhysicalActivity",
            "AlcoholIntake",
            "CancerHistory",
        ],
        feature_labels={
            "Age": "Age (years)",
            "Gender": "Gender",
            "BMI": "Body Mass Index (BMI)",
            "Smoking": "Smoking Status",
            "GeneticRisk": "Genetic Risk Level",
            "PhysicalActivity": "Physical Activity (hrs/week)",
            "AlcoholIntake": "Alcohol Intake (units/week)",
            "CancerHistory": "Personal Cancer History",
        },
        target_column="Diagnosis",
        categorical_maps={
            "Gender": {"Female": 0, "Male": 1},
            "Smoking": {"No": 0, "Yes": 1},
            "GeneticRisk": {"None": 0, "Low": 1, "High": 2},
            "CancerHistory": {"No": 0, "Yes": 1},
        },
        target_map=None,
        zero_as_missing_cols=["BMI"],
        dataset_note=(
            "Public tabular cancer risk dataset (1,500 rows, 8 lifestyle and history features). "
            "Intended for educational risk-screening demos only."
        ),
        positive_label="Yes (Cancer)",
        negative_label="No (Non-Cancer)",
    ),
}


def build_candidates() -> dict[str, tuple[str, Any, bool]]:
    """Return candidate models: name -> (artifact_format, estimator, needs_scaling)."""
    return {
        "logistic_regression": (
            "linear_json",
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            True,
        ),
        "random_forest": (
            "joblib",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            False,
        ),
        "xgboost": (
            "xgboost_json",
            xgb.XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            False,
        ),
        "lightgbm": (
            "lightgbm_txt",
            lgb.LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=5,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_STATE,
                verbose=-1,
                n_jobs=-1,
            ),
            False,
        ),
    }


def _load_dataset(spec: DiseaseSpec) -> tuple[pd.DataFrame, pd.Series, int]:
    df = pd.read_csv(DATA_DIR / spec.csv_file)
    X = df[spec.feature_columns].copy()
    y_raw = df[spec.target_column].copy()

    for col, mapping in spec.categorical_maps.items():
        if X[col].dtype == "object":
            X[col] = X[col].map(mapping)
    X = X.apply(pd.to_numeric, errors="coerce")

    sentinels_replaced = 0
    for col in spec.zero_as_missing_cols:
        mask = X[col] <= 0
        sentinels_replaced += int(mask.sum())
        X.loc[mask, col] = np.nan

    if spec.target_map is not None:
        y = y_raw.map(spec.target_map).astype(int)
    else:
        y = y_raw.astype(int)

    valid_mask = y.notna()
    return X.loc[valid_mask].reset_index(drop=True), y.loc[valid_mask].reset_index(drop=True), sentinels_replaced


def _make_cv_pipeline(estimator: Any, needs_scaling: bool) -> Pipeline:
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if needs_scaling:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    # Downsample ROC curve cleanly to <= 25 points for compact API responses
    idx = np.linspace(0, len(fpr) - 1, min(25, len(fpr)), dtype=int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr[idx]],
            "tpr": [round(float(x), 4) for x in tpr[idx]],
        },
    }


def _select_best_model(cv_results: dict[str, dict[str, float]]) -> str:
    """Select best model by CV ROC-AUC; prefer native-SHAP/JSON models on near-ties (<= 0.002)."""
    preference_rank = {
        "xgboost": 0,
        "lightgbm": 1,
        "logistic_regression": 2,
        "random_forest": 3,
    }
    best_auc = max(stats["roc_auc_mean"] for stats in cv_results.values())
    contenders = [
        name for name, stats in cv_results.items() if best_auc - stats["roc_auc_mean"] <= 0.002
    ]
    contenders.sort(key=lambda name: (preference_rank.get(name, 99), -cv_results[name]["roc_auc_mean"]))
    return contenders[0]


def _extract_feature_importances(model_name: str, estimator: Any, feature_columns: list[str]) -> list[dict[str, Any]]:
    if model_name == "logistic_regression":
        raw = np.abs(estimator.coef_[0])
    elif model_name == "xgboost":
        raw = np.asarray(estimator.feature_importances_, dtype=float)
    elif model_name == "lightgbm":
        raw = np.asarray(estimator.feature_importances_, dtype=float)
    elif model_name == "random_forest":
        raw = np.asarray(estimator.feature_importances_, dtype=float)
    else:
        raw = np.zeros(len(feature_columns), dtype=float)

    total = float(raw.sum()) or 1.0
    items = [
        {"feature": col, "importance": round(float(val / total), 4)}
        for col, val in zip(feature_columns, raw)
    ]
    items.sort(key=lambda item: item["importance"], reverse=True)
    return items


def _export_artifact(
    spec: DiseaseSpec,
    model_name: str,
    artifact_format: str,
    fitted_pipeline: Pipeline,
) -> tuple[str, dict[str, Any]]:
    MODELS_DIR.mkdir(exist_ok=True)
    estimator = fitted_pipeline.named_steps["model"]
    extra_params: dict[str, Any] = {}

    if artifact_format == "xgboost_json":
        filename = f"{spec.key}_model.json"
        estimator.get_booster().save_model(str(MODELS_DIR / filename))
    elif artifact_format == "lightgbm_txt":
        filename = f"{spec.key}_model.txt"
        estimator.booster_.save_model(str(MODELS_DIR / filename))
    elif artifact_format == "linear_json":
        filename = f"{spec.key}_linear.json"
        linear_payload = {
            "coef": [float(v) for v in estimator.coef_[0]],
            "intercept": float(estimator.intercept_[0]),
        }
        (MODELS_DIR / filename).write_text(json.dumps(linear_payload, indent=2), encoding="utf-8")
        extra_params = linear_payload
    else:
        filename = f"{spec.key}_model.joblib"
        joblib.dump(estimator, MODELS_DIR / filename)

    return filename, extra_params


def train_disease(key: str) -> dict[str, Any]:
    spec = SPECS[key]
    X, y, sentinels_replaced = _load_dataset(spec)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "roc_auc": "roc_auc",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
        "accuracy": "accuracy",
        "pr_auc": "average_precision",
        "brier": "neg_brier_score",
    }

    candidates = build_candidates()
    cv_summary: dict[str, dict[str, float]] = {}
    for name, (_, estimator, needs_scaling) in candidates.items():
        pipe = _make_cv_pipeline(estimator, needs_scaling)
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        cv_summary[name] = {
            "roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
            "roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
            "pr_auc_mean": round(float(scores["test_pr_auc"].mean()), 4),
            "f1_mean": round(float(scores["test_f1"].mean()), 4),
            "precision_mean": round(float(scores["test_precision"].mean()), 4),
            "recall_mean": round(float(scores["test_recall"].mean()), 4),
            "accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            "brier_mean": round(float(-scores["test_brier"].mean()), 4),
        }

    best_name = _select_best_model(cv_summary)
    artifact_format, best_estimator, needs_scaling = candidates[best_name]
    best_pipeline = _make_cv_pipeline(best_estimator, needs_scaling)
    best_pipeline.fit(X_train, y_train)

    y_prob = best_pipeline.predict_proba(X_test)[:, 1]
    test_metrics = _compute_metrics(y_test.to_numpy(), y_prob)

    imputer: SimpleImputer = best_pipeline.named_steps["imputer"]
    imputer_medians = {
        col: round(float(val), 6) for col, val in zip(spec.feature_columns, imputer.statistics_)
    }
    scaler_params: dict[str, dict[str, float]] | None = None
    if needs_scaling:
        scaler: StandardScaler = best_pipeline.named_steps["scaler"]
        scaler_params = {
            col: {"mean": round(float(m), 6), "scale": round(float(s), 6)}
            for col, m, s in zip(spec.feature_columns, scaler.mean_, scaler.scale_)
        }

    artifact_file, _ = _export_artifact(spec, best_name, artifact_format, best_pipeline)
    feature_importances = _extract_feature_importances(
        best_name, best_pipeline.named_steps["model"], spec.feature_columns
    )

    explainability_method = {
        "xgboost_json": "Exact TreeSHAP (XGBoost native pred_contribs)",
        "lightgbm_txt": "Exact TreeSHAP (LightGBM native pred_contrib)",
        "linear_json": "Exact standardized log-odds contributions",
        "joblib": "Median-baseline feature ablation",
    }[artifact_format]

    metadata: dict[str, Any] = {
        "disease_key": spec.key,
        "disease_name": spec.display_name,
        "dataset_file": spec.csv_file,
        "dataset_note": spec.dataset_note,
        "dataset_rows": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate": round(float(y.mean()), 4),
        "zero_sentinels_imputed": sentinels_replaced,
        "feature_columns": spec.feature_columns,
        "feature_labels": spec.feature_labels,
        "categorical_maps": spec.categorical_maps,
        "zero_as_missing_cols": spec.zero_as_missing_cols,
        "positive_label": spec.positive_label,
        "negative_label": spec.negative_label,
        "imputer_medians": imputer_medians,
        "scaler_params": scaler_params,
        "threshold": 0.5,
        "selected_model": best_name,
        "artifact_file": artifact_file,
        "artifact_format": artifact_format,
        "explainability_method": explainability_method,
        "cv_comparison": cv_summary,
        "test_metrics": test_metrics,
        "feature_importances": feature_importances,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "xgboost": xgb.__version__,
            "lightgbm": lgb.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }

    meta_path = MODELS_DIR / f"{spec.key}_meta.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(
        f"[{spec.display_name}] best={best_name} ({artifact_file}) | "
        f"CV ROC-AUC={cv_summary[best_name]['roc_auc_mean']:.4f} | "
        f"Test ROC-AUC={test_metrics['roc_auc']:.4f} | "
        f"F1={test_metrics['f1']:.4f} | Recall={test_metrics['recall']:.4f} | "
        f"Precision={test_metrics['precision']:.4f} | Brier={test_metrics['brier_score']:.4f}"
    )
    return metadata


def write_metrics_and_model_card(all_meta: dict[str, dict[str, Any]]) -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    summary_path = MODELS_DIR / "metrics.json"
    summary_path.write_text(json.dumps(all_meta, indent=2), encoding="utf-8")

    lines = [
        "# LifeLine AI — Model Card & Evaluation Report",
        "",
        "> **Medical Disclaimer:** All models below are trained on public/synthetic tabular datasets "
        "for educational screening demonstrations only. They are **not** certified medical devices and "
        "must not be used to diagnose or treat any condition.",
        "",
        f"Generated: `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}`  ",
        f"Environment: Python `{platform.python_version()}`, scikit-learn `{sklearn.__version__}`, "
        f"XGBoost `{xgb.__version__}`, LightGBM `{lgb.__version__}`",
        "",
        "## Summary of Selected Models (Held-Out 20% Stratified Test Set)",
        "",
        "| Disease | Selected Model | Artifact Format | Explainability | ROC-AUC | PR-AUC | F1 | Recall | Precision | Accuracy | Brier |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for meta in all_meta.values():
        m = meta["test_metrics"]
        lines.append(
            f"| {meta['disease_name']} | `{meta['selected_model']}` | `{meta['artifact_format']}` | "
            f"{meta['explainability_method']} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['f1']:.4f} | "
            f"{m['recall']:.4f} | {m['precision']:.4f} | {m['accuracy']:.4f} | {m['brier_score']:.4f} |"
        )

    for meta in all_meta.values():
        cm = meta["test_metrics"]["confusion_matrix"]
        lines.extend(
            [
                "",
                f"## {meta['disease_name']}",
                "",
                f"- **Dataset:** `{meta['dataset_file']}` ({meta['dataset_rows']:,} rows; positive rate `{meta['positive_rate']*100:.1f}%`; zero-sentinels imputed: `{meta['zero_sentinels_imputed']}`)",
                f"- **Note:** {meta['dataset_note']}",
                f"- **Confusion Matrix (test set, threshold=0.5):** TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}",
                "",
                "### 5-Fold Stratified CV Comparison (Training Set Only)",
                "",
                "| Candidate | ROC-AUC (mean ± std) | PR-AUC | F1 | Recall | Precision | Accuracy | Brier |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for cand, stats in meta["cv_comparison"].items():
            marker = " **(selected)**" if cand == meta["selected_model"] else ""
            lines.append(
                f"| `{cand}`{marker} | {stats['roc_auc_mean']:.4f} ± {stats['roc_auc_std']:.4f} | "
                f"{stats['pr_auc_mean']:.4f} | {stats['f1_mean']:.4f} | {stats['recall_mean']:.4f} | "
                f"{stats['precision_mean']:.4f} | {stats['accuracy_mean']:.4f} | {stats['brier_mean']:.4f} |"
            )

        lines.extend(["", "### Normalized Feature Importance", ""])
        for item in meta["feature_importances"]:
            label = meta["feature_labels"].get(item["feature"], item["feature"])
            lines.append(f"- **{label}:** `{item['importance']*100:.1f}%`")

    MODEL_CARD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate LifeLine AI risk models.")
    parser.add_argument("--disease", choices=list(SPECS.keys()), help="Train only one disease model.")
    args = parser.parse_args()

    keys = [args.disease] if args.disease else list(SPECS.keys())
    all_meta: dict[str, dict[str, Any]] = {}
    if args.disease and (MODELS_DIR / "metrics.json").exists():
        all_meta = json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))

    for key in keys:
        all_meta[key] = train_disease(key)

    write_metrics_and_model_card(all_meta)
    print(f"Saved metrics to {MODELS_DIR / 'metrics.json'} and model card to {MODEL_CARD_PATH}")


if __name__ == "__main__":
    main()
