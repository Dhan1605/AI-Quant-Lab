"""Leakage-aware machine-learning engine for five-session return direction."""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml_features import (
    FEATURE_COLUMNS, FeatureConfig, FeatureEngineeringError,
    latest_feature_row, training_frame,
)


RANDOM_SEED = 42
LOGISTIC_REGRESSION = "Logistic Regression"
RANDOM_FOREST = "Random Forest"
XGBOOST = "XGBoost"
BASELINE_MAJORITY = "Majority baseline"
BASELINE_MOMENTUM = "20-day momentum baseline"

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:  # pragma: no cover
    XGBClassifier = None
    XGBOOST_AVAILABLE = False


@dataclass
class ModelRun:
    name: str
    evaluation: Dict
    training_metrics: Dict
    estimator: object
    production_estimator: object
    feature_importance: pd.DataFrame
    trained_at_utc: str
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    training_rows: int
    test_rows: int


@dataclass
class TrainingResult:
    runs: Dict[str, ModelRun]
    comparison: pd.DataFrame
    feature_frame: pd.DataFrame
    feature_names: List[str]
    horizon: int
    target_definition: str
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    training_rows: int
    test_rows: int
    target_distribution: Dict[str, float]
    trained_at_utc: str
    evaluation_predictions: Dict[str, Dict]


def available_models() -> List[str]:
    models = [LOGISTIC_REGRESSION, RANDOM_FOREST]
    if XGBOOST_AVAILABLE:
        models.append(XGBOOST)
    return models


def model_availability_note() -> str:
    return "XGBoost available" if XGBOOST_AVAILABLE else "XGBoost unavailable; using Logistic Regression and Random Forest"


def _make_estimator(name: str):
    if name == LOGISTIC_REGRESSION:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED)),
        ])
    if name == RANDOM_FOREST:
        return RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=4,
            class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1,
        )
    if name == XGBOOST and XGBOOST_AVAILABLE:
        return XGBClassifier(
            n_estimators=250, max_depth=3, learning_rate=0.05,
            min_child_weight=3, subsample=0.8, colsample_bytree=0.8,
            objective="binary:logistic", eval_metric="logloss",
            random_state=RANDOM_SEED, n_jobs=1, verbosity=0,
        )
    raise ValueError(f"Model {name!r} is not available in this environment.")


def _safe_probability(estimator, features: pd.DataFrame) -> np.ndarray:
    return np.clip(np.asarray(estimator.predict_proba(features)[:, 1], dtype=float), 1e-6, 1 - 1e-6)


def _metrics(y_true: pd.Series, y_probability: np.ndarray) -> Dict:
    probability = np.clip(y_probability, 1e-6, 1 - 1e-6)
    prediction = (probability >= 0.5).astype(int)
    actual = np.asarray(y_true, dtype=int)
    roc_auc = np.nan if len(np.unique(actual)) < 2 else float(roc_auc_score(actual, probability))
    return {
        "accuracy": float(accuracy_score(actual, prediction)),
        "precision": float(precision_score(actual, prediction, zero_division=0)),
        "recall": float(recall_score(actual, prediction, zero_division=0)),
        "f1": float(f1_score(actual, prediction, zero_division=0)),
        "roc_auc": roc_auc,
        "brier_score": float(brier_score_loss(actual, probability)),
        "log_loss": float(log_loss(actual, probability, labels=[0, 1])),
        "confusion_matrix": confusion_matrix(actual, prediction, labels=[0, 1]).tolist(),
        "positive_rate": float(actual.mean()),
        "observations": int(len(actual)),
    }


def _walk_forward_metrics(name: str, train_features: pd.DataFrame, train_target: pd.Series, horizon: int) -> List[Dict]:
    n_splits = min(4, max(2, len(train_features) // 60))
    if len(train_features) <= n_splits + horizon + 10:
        return []
    splitter = TimeSeriesSplit(n_splits=n_splits, gap=horizon)
    results = []
    for fold, (fold_train, fold_validation) in enumerate(splitter.split(train_features), start=1):
        estimator = _make_estimator(name)
        estimator.fit(train_features.iloc[fold_train], train_target.iloc[fold_train])
        probability = _safe_probability(estimator, train_features.iloc[fold_validation])
        fold_metrics = _metrics(train_target.iloc[fold_validation], probability)
        fold_metrics["fold"] = fold
        fold_metrics["fit_start"] = pd.Timestamp(train_features.index[fold_train[0]]).isoformat()
        fold_metrics["fit_end"] = pd.Timestamp(train_features.index[fold_train[-1]]).isoformat()
        fold_metrics["validation_start"] = pd.Timestamp(train_features.index[fold_validation[0]]).isoformat()
        fold_metrics["validation_end"] = pd.Timestamp(train_features.index[fold_validation[-1]]).isoformat()
        fold_metrics["validation_rows"] = int(len(fold_validation))
        results.append(fold_metrics)
    return results


def _importance(estimator, x_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """Return separate, explicitly scaled native and permutation diagnostics.

    Logistic Regression coefficients are signed, while native magnitude is
    their absolute value. Permutation importance is kept in its original
    signed metric scale; a negative value means that shuffling the feature
    improved the evaluation metric for this sample and model.
    """

    feature_names = list(x_test.columns)
    native = np.zeros(len(feature_names), dtype=float)
    signed_coefficient = np.full(len(feature_names), np.nan, dtype=float)
    underlying = estimator.named_steps["model"] if isinstance(estimator, Pipeline) else estimator
    if hasattr(underlying, "feature_importances_"):
        native = np.asarray(underlying.feature_importances_, dtype=float)
    elif hasattr(underlying, "coef_"):
        signed_coefficient = np.asarray(underlying.coef_[0], dtype=float)
        native = np.abs(signed_coefficient)
    scoring = "roc_auc" if len(np.unique(y_test)) == 2 else "accuracy"
    try:
        permutation = permutation_importance(
            estimator, x_test, y_test, scoring=scoring, n_repeats=5,
            random_state=RANDOM_SEED, n_jobs=1,
        ).importances_mean
    except Exception:
        permutation = np.full(len(feature_names), np.nan)
    result = pd.DataFrame({
        "feature": feature_names,
        "signed_coefficient": signed_coefficient,
        "native_importance": native,
        "permutation_importance": permutation,
        "permutation_metric": scoring,
    })
    native_total = float(np.nansum(result["native_importance"]))
    permutation_total = float(np.nansum(np.abs(result["permutation_importance"])))
    result["native_importance_normalized"] = (
        result["native_importance"] / native_total if native_total > 0 else 0.0
    )
    # Keep the sign for interpretation while scaling magnitudes comparably.
    result["permutation_importance_normalized"] = (
        result["permutation_importance"] / permutation_total if permutation_total > 0 else 0.0
    )
    result["permutation_rank"] = (
        result["permutation_importance"].rank(ascending=False, method="min").astype(int)
    )
    # There is intentionally no combined score. Native magnitude and
    # permutation impact answer different questions and are shown separately.
    return result.sort_values(
        ["permutation_importance", "native_importance_normalized"],
        ascending=[False, False],
        kind="mergesort",
    ).reset_index(drop=True)


def _baseline_runs(train_frame: pd.DataFrame, test_frame: pd.DataFrame) -> Dict[str, Dict]:
    outputs = _baseline_outputs(train_frame, test_frame)
    return {
        name: _metrics(test_frame["target"], output["y_probability"])
        for name, output in outputs.items()
    }


def _baseline_outputs(train_frame: pd.DataFrame, test_frame: pd.DataFrame) -> Dict[str, Dict]:
    majority_rate = float(train_frame["target"].mean())
    majority_probability = np.repeat(majority_rate, len(test_frame))
    momentum_prediction = (test_frame["return_20d"] > 0).astype(int).to_numpy()
    momentum_probability = np.clip(momentum_prediction.astype(float), 1e-6, 1 - 1e-6)
    return {
        BASELINE_MAJORITY: {
            "y_true": test_frame["target"].to_numpy(dtype=int),
            "y_probability": np.clip(majority_probability, 1e-6, 1 - 1e-6),
        },
        BASELINE_MOMENTUM: {
            "y_true": test_frame["target"].to_numpy(dtype=int),
            "y_probability": momentum_probability,
        },
    }


def train_models(
    feature_frame: pd.DataFrame,
    config: FeatureConfig = FeatureConfig(),
    model_names: Optional[Iterable[str]] = None,
) -> TrainingResult:
    """Train models with a purged chronological split and walk-forward validation."""

    labeled = training_frame(feature_frame)
    if len(labeled) < 120:
        raise FeatureEngineeringError(
            f"At least 120 complete labeled observations are required; only {len(labeled)} are available."
        )
    split_index = int(len(labeled) * 0.7)
    train_end_index = split_index - config.horizon
    if train_end_index < 60 or split_index >= len(labeled):
        raise FeatureEngineeringError("Insufficient history for a purged chronological train/test split.")
    train_frame = labeled.iloc[:train_end_index]
    test_frame = labeled.iloc[split_index:]
    x_train, y_train = train_frame[FEATURE_COLUMNS], train_frame["target"]
    x_test, y_test = test_frame[FEATURE_COLUMNS], test_frame["target"]
    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise FeatureEngineeringError("Both chronological train and test windows need positive and non-positive examples.")

    selected = list(model_names or available_models())
    unknown = [name for name in selected if name not in available_models()]
    if unknown:
        raise ValueError(f"Unavailable model(s): {', '.join(unknown)}")

    runs: Dict[str, ModelRun] = {}
    evaluation_predictions: Dict[str, Dict] = {}
    for name in selected:
        estimator = _make_estimator(name)
        estimator.fit(x_train, y_train)
        training_probability = _safe_probability(estimator, x_train)
        training_metrics = _metrics(y_train, training_probability)
        test_probability = _safe_probability(estimator, x_test)
        evaluation = _metrics(y_test, test_probability)
        evaluation["fit_rows"] = int(len(train_frame))
        evaluation["test_rows"] = int(len(test_frame))
        validation_windows = _walk_forward_metrics(name, x_train, y_train, config.horizon)
        evaluation["validation_windows"] = validation_windows
        if validation_windows:
            evaluation["validation_accuracy_mean"] = float(np.mean([item["accuracy"] for item in validation_windows]))
            evaluation["validation_accuracy_std"] = float(np.std([item["accuracy"] for item in validation_windows]))
            evaluation["validation_brier_mean"] = float(np.mean([item["brier_score"] for item in validation_windows]))
        else:
            evaluation["validation_accuracy_mean"] = np.nan
            evaluation["validation_accuracy_std"] = np.nan
            evaluation["validation_brier_mean"] = np.nan
        production_estimator = _make_estimator(name)
        production_estimator.fit(labeled[FEATURE_COLUMNS], labeled["target"])
        evaluation_predictions[name] = {
            "y_true": y_test.to_numpy(dtype=int),
            "y_probability": test_probability,
            "y_prediction": (test_probability >= 0.5).astype(int),
        }
        runs[name] = ModelRun(
            name=name, evaluation=evaluation, training_metrics=training_metrics, estimator=estimator,
            production_estimator=production_estimator,
            feature_importance=_importance(estimator, x_test, y_test),
            trained_at_utc=datetime.now(timezone.utc).isoformat(),
            train_start=pd.Timestamp(train_frame.index[0]).isoformat(),
            train_end=pd.Timestamp(train_frame.index[-1]).isoformat(),
            test_start=pd.Timestamp(test_frame.index[0]).isoformat(),
            test_end=pd.Timestamp(test_frame.index[-1]).isoformat(),
            training_rows=len(labeled), test_rows=len(test_frame),
        )

    comparison_rows = []
    for name, run in runs.items():
        comparison_rows.append({"model": name, **{
            key: value for key, value in run.evaluation.items() if key != "validation_windows"
        }})
    for name, metrics in _baseline_runs(train_frame, test_frame).items():
        comparison_rows.append({
            "model": name, **metrics,
            "validation_accuracy_mean": np.nan,
            "validation_accuracy_std": np.nan,
            "validation_brier_mean": np.nan,
        })
    for name, output in _baseline_outputs(train_frame, test_frame).items():
        evaluation_predictions[name] = {
            **output,
            "y_prediction": (output["y_probability"] >= 0.5).astype(int),
        }
    comparison = pd.DataFrame(comparison_rows)
    distribution = labeled["target"].value_counts(normalize=True).sort_index().to_dict()
    return TrainingResult(
        runs=runs, comparison=comparison, feature_frame=feature_frame,
        feature_names=FEATURE_COLUMNS, horizon=config.horizon,
        target_definition=config.target_definition,
        train_start=pd.Timestamp(train_frame.index[0]).isoformat(),
        train_end=pd.Timestamp(train_frame.index[-1]).isoformat(),
        test_start=pd.Timestamp(test_frame.index[0]).isoformat(),
        test_end=pd.Timestamp(test_frame.index[-1]).isoformat(),
        training_rows=len(labeled), test_rows=len(test_frame),
        target_distribution={str(key): float(value) for key, value in distribution.items()},
        trained_at_utc=datetime.now(timezone.utc).isoformat(),
        evaluation_predictions=evaluation_predictions,
    )


def generate_prediction(result: TrainingResult, model_name: str) -> Dict:
    """Generate one forward prediction from the latest eligible feature row."""

    if model_name not in result.runs:
        raise ValueError("Train the selected model before generating a prediction.")
    data_date, latest = latest_feature_row(result.feature_frame)
    run = result.runs[model_name]
    probability = float(_safe_probability(run.production_estimator, latest[FEATURE_COLUMNS])[0])
    return {
        "model": model_name,
        "probability_positive": probability,
        "probability_non_positive": 1 - probability,
        "prediction": int(probability >= 0.5),
        "prediction_date": data_date.isoformat(),
        "latest_market_data_date": pd.Timestamp(result.feature_frame.index[-1]).isoformat(),
        "training_sample_size": run.training_rows,
        "last_model_training_date": run.trained_at_utc,
        "horizon": result.horizon,
        "feature_version": "phase3-v1",
    }


def comparison_table(result: TrainingResult) -> pd.DataFrame:
    columns = [
        "model", "accuracy", "precision", "recall", "f1", "roc_auc",
        "brier_score", "log_loss", "validation_accuracy_mean",
        "validation_accuracy_std",
    ]
    return result.comparison[[column for column in columns if column in result.comparison.columns]].copy()
