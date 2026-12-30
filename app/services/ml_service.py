import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from app.config import Settings
from app.schemas import AlzheimersRequest, CancerRequest, DiabetesRequest

logger = logging.getLogger(__name__)

ALZ_FAMILY_COL = "Family History of Alzheimer\u2019s"
ALZ_GENETIC_COL = "Genetic Risk Factor (APOE-\u03b54 allele)"


def compute_bmi(bmi: float | None, height_cm: float | None, weight_kg: float | None) -> float:
    if bmi is not None and bmi > 0:
        return round(float(bmi), 2)
    if height_cm is not None and weight_kg is not None and height_cm > 0 and weight_kg > 0:
        height_m = height_cm / 100.0
        return round(float(weight_kg / (height_m ** 2)), 2)
    raise ValueError("BMI not provided and valid height/weight values are missing.")


def _format_display_value(val: Any) -> str:
    if isinstance(val, float):
        return f"{val:.2f}".rstrip("0").rstrip(".")
    return str(val)


@dataclass
class ContributionItem:
    feature: str
    label: str
    value: str
    contribution: float
    direction: str
    bar_pct: int


@dataclass
class PredictionResult:
    disease: str
    result: str
    is_positive: bool
    probability: float
    probability_display: str
    profile_summary: str
    model_name: str = ""
    explainability_method: str = ""
    feature_contributions: list[ContributionItem] = field(default_factory=list)


@dataclass
class LoadedModel:
    meta: dict[str, Any]
    artifact: Any


class MLService:
    """Loads portable Phase 2 models and metadata JSON, running inference + explainability."""

    def __init__(self, settings: Settings) -> None:
        self._models_dir: Path = settings.models_dir
        self._models: dict[str, LoadedModel] = {}
        self.load_errors: dict[str, str] = {}
        self._metrics_cache: dict[str, Any] | None = None
        self._load_all()

    def _load_one(self, key: str) -> LoadedModel:
        meta_path = self._models_dir / f"{key}_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        artifact_path = self._models_dir / meta["artifact_file"]
        fmt = meta["artifact_format"]

        if fmt == "xgboost_json":
            booster = xgb.Booster()
            booster.load_model(str(artifact_path))
            artifact: Any = booster
        elif fmt == "lightgbm_txt":
            artifact = lgb.Booster(model_file=str(artifact_path))
        elif fmt == "linear_json":
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        elif fmt == "joblib":
            artifact = joblib.load(artifact_path)
        else:
            raise ValueError(f"Unsupported artifact format: {fmt}")

        return LoadedModel(meta=meta, artifact=artifact)

    def _load_all(self) -> None:
        for key in ("alzheimers", "diabetes", "cancer"):
            try:
                self._models[key] = self._load_one(key)
            except Exception as exc:
                logger.exception("Failed to load %s model", key)
                self.load_errors[key] = str(exc)

        metrics_path = self._models_dir / "metrics.json"
        if metrics_path.exists():
            try:
                self._metrics_cache = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to load metrics.json: %s", exc)

    def model_status(self) -> dict[str, bool]:
        return {key: key in self._models for key in ("alzheimers", "diabetes", "cancer")}

    def get_metrics(self) -> dict[str, Any]:
        if self._metrics_cache is not None:
            return self._metrics_cache
        metrics_path = self._models_dir / "metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError("Model metrics report not found. Run `python -m ml.train_all`.")
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    def _prepare_vector(
        self,
        bundle: LoadedModel,
        raw_values: dict[str, Any],
    ) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
        meta = bundle.meta
        cols: list[str] = meta["feature_columns"]
        cat_maps: dict[str, dict[str, int]] = meta.get("categorical_maps", {})
        zero_missing = set(meta.get("zero_as_missing_cols", []))
        medians: dict[str, float] = meta.get("imputer_medians", {})

        encoded_row: dict[str, float] = {}
        display_values: list[str] = []

        for col in cols:
            raw_val = raw_values[col]
            display_values.append(_format_display_value(raw_val))

            if col in cat_maps:
                if raw_val not in cat_maps[col]:
                    raise ValueError(f"Invalid value '{raw_val}' for {col}.")
                val = float(cat_maps[col][raw_val])
            else:
                val = float(raw_val)
                if col in zero_missing and val <= 0:
                    val = float(medians[col])

            if math.isnan(val):
                val = float(medians[col])
            encoded_row[col] = val

        df = pd.DataFrame([encoded_row], columns=cols)
        arr = df.to_numpy(dtype=np.float64)
        return arr, df, display_values

    def _build_contributions(
        self,
        bundle: LoadedModel,
        raw_contribs: np.ndarray,
        display_values: list[str],
    ) -> list[ContributionItem]:
        meta = bundle.meta
        cols: list[str] = meta["feature_columns"]
        labels: dict[str, str] = meta.get("feature_labels", {})

        max_abs = float(np.max(np.abs(raw_contribs))) if len(raw_contribs) else 0.0
        items: list[ContributionItem] = []
        for col, disp, contrib in zip(cols, display_values, raw_contribs):
            c = float(contrib)
            if abs(c) < 1e-4:
                direction = "neutral"
            elif c > 0:
                direction = "increases_risk"
            else:
                direction = "decreases_risk"
            bar_pct = int(round((abs(c) / max_abs) * 100)) if max_abs > 1e-9 else 0
            items.append(
                ContributionItem(
                    feature=col,
                    label=labels.get(col, col),
                    value=disp,
                    contribution=round(c, 4),
                    direction=direction,
                    bar_pct=max(0, min(100, bar_pct)),
                )
            )
        items.sort(key=lambda item: abs(item.contribution), reverse=True)
        return items

    def _predict_bundle(
        self,
        key: str,
        raw_values: dict[str, Any],
        profile_summary: str,
    ) -> PredictionResult:
        bundle = self._models.get(key)
        if bundle is None:
            raise RuntimeError(f"{key} model is unavailable.")

        meta = bundle.meta
        fmt = meta["artifact_format"]
        arr, df, display_values = self._prepare_vector(bundle, raw_values)

        if fmt == "xgboost_json":
            dmatrix = xgb.DMatrix(df)
            prob = float(bundle.artifact.predict(dmatrix)[0])
            contribs_all = bundle.artifact.predict(dmatrix, pred_contribs=True)[0]
            raw_contribs = contribs_all[:-1]
        elif fmt == "lightgbm_txt":
            prob = float(bundle.artifact.predict(arr)[0])
            contribs_all = bundle.artifact.predict(arr, pred_contrib=True)[0]
            raw_contribs = contribs_all[:-1]
        elif fmt == "linear_json":
            scaler = meta["scaler_params"]
            cols = meta["feature_columns"]
            z = np.array(
                [(arr[0, i] - scaler[col]["mean"]) / (scaler[col]["scale"] or 1.0) for i, col in enumerate(cols)],
                dtype=np.float64,
            )
            coef = np.array(bundle.artifact["coef"], dtype=np.float64)
            intercept = float(bundle.artifact["intercept"])
            logit = float(intercept + np.dot(coef, z))
            prob = float(1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, logit)))))
            raw_contribs = coef * z
        else:
            prob = float(bundle.artifact.predict_proba(arr)[0][1])
            medians = np.array(
                [meta["imputer_medians"][col] for col in meta["feature_columns"]],
                dtype=np.float64,
            )
            contribs = []
            for i in range(arr.shape[1]):
                baseline = arr.copy()
                baseline[0, i] = medians[i]
                base_prob = float(bundle.artifact.predict_proba(baseline)[0][1])
                contribs.append(prob - base_prob)
            raw_contribs = np.array(contribs, dtype=np.float64)

        threshold = float(meta.get("threshold", 0.5))
        is_positive = prob >= threshold
        pct = prob * 100.0
        return PredictionResult(
            disease=meta["disease_name"],
            result=meta["positive_label"] if is_positive else meta["negative_label"],
            is_positive=is_positive,
            probability=round(pct, 2),
            probability_display=f"{pct:.2f}%",
            profile_summary=profile_summary,
            model_name=meta["selected_model"],
            explainability_method=meta["explainability_method"],
            feature_contributions=self._build_contributions(bundle, raw_contribs, display_values),
        )

    def predict_alzheimers(self, payload: AlzheimersRequest) -> PredictionResult:
        raw_values = {
            "Age": payload.age,
            "Cognitive Test Score": payload.cognitive_test_score,
            ALZ_FAMILY_COL: payload.family_history,
            ALZ_GENETIC_COL: payload.genetic_risk_apoe4,
        }
        summary = (
            f"- Age: {payload.age}\n"
            f"- Cognitive Test Score: {payload.cognitive_test_score}\n"
            f"- Family History of Alzheimer's: {payload.family_history}\n"
            f"- Genetic Risk Factor (APOE-e4 allele): {payload.genetic_risk_apoe4}"
        )
        return self._predict_bundle("alzheimers", raw_values, summary)

    def predict_diabetes(self, payload: DiabetesRequest) -> PredictionResult:
        bmi = compute_bmi(payload.bmi, payload.height, payload.weight)
        raw_values = {
            "Glucose": payload.glucose,
            "BMI": round(bmi, 1),
            "Age": payload.age,
            "DiabetesPedigreeFunction": payload.diabetes_pedigree_function,
        }
        summary = (
            f"- Age: {payload.age}\n"
            f"- Fasting Glucose: {payload.glucose} mg/dL\n"
            f"- BMI: {bmi:.1f}\n"
            f"- Diabetes Pedigree Function: {payload.diabetes_pedigree_function}"
        )
        return self._predict_bundle("diabetes", raw_values, summary)

    def predict_cancer(self, payload: CancerRequest) -> PredictionResult:
        bmi = compute_bmi(payload.bmi, payload.height, payload.weight)
        raw_values = {
            "Age": float(payload.age),
            "Gender": payload.gender,
            "BMI": float(bmi),
            "Smoking": payload.smoking,
            "GeneticRisk": payload.genetic_risk,
            "PhysicalActivity": float(payload.physical_activity),
            "AlcoholIntake": float(payload.alcohol_intake),
            "CancerHistory": payload.cancer_history,
        }
        summary = (
            f"- Age: {payload.age}\n"
            f"- Gender: {payload.gender}\n"
            f"- BMI: {bmi:.2f}\n"
            f"- Smoking: {payload.smoking}\n"
            f"- Genetic Risk: {payload.genetic_risk}\n"
            f"- Physical Activity: {payload.physical_activity} hours/week\n"
            f"- Alcohol Intake: {payload.alcohol_intake} units/week\n"
            f"- Cancer History: {payload.cancer_history}"
        )
        return self._predict_bundle("cancer", raw_values, summary)
