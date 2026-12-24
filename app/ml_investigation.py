"""Statistical integrity diagnostics for the Phase 3 ML engine."""

from typing import Dict, Iterable

import numpy as np
import pandas as pd

from app.ml_engine import (
    BASELINE_MAJORITY,
    BASELINE_MOMENTUM,
    LOGISTIC_REGRESSION,
    RANDOM_FOREST,
    TrainingResult,
    train_models,
)
from app.ml_evaluation import calibration_points
from app.ml_features import FEATURE_COLUMNS, FeatureConfig, build_feature_frame, training_frame


def _distribution(frame: pd.DataFrame) -> Dict:
    counts = frame["target"].value_counts().reindex([0, 1], fill_value=0)
    total = int(len(frame))
    return {
        "rows": total,
        "negative_count": int(counts.loc[0]),
        "positive_count": int(counts.loc[1]),
        "negative_rate": float(counts.loc[0] / total) if total else np.nan,
        "positive_rate": float(counts.loc[1] / total) if total else np.nan,
    }


def _correlation_pairs(frame: pd.DataFrame, threshold: float = 0.90) -> pd.DataFrame:
    correlation = frame[FEATURE_COLUMNS].corr().abs()
    upper = correlation.where(np.triu(np.ones(correlation.shape), k=1).astype(bool))
    pairs = upper.stack().reset_index()
    pairs.columns = ["feature_a", "feature_b", "absolute_correlation"]
    return pairs[pairs["absolute_correlation"] >= threshold].sort_values(
        "absolute_correlation", ascending=False
    ).reset_index(drop=True)


def _probability_diagnostics(result: TrainingResult) -> pd.DataFrame:
    rows = []
    for name, output in result.evaluation_predictions.items():
        probability = np.asarray(output["y_probability"], dtype=float)
        rows.append({
            "model": name,
            "observations": len(probability),
            "mean_probability": float(probability.mean()),
            "std_probability": float(probability.std(ddof=0)),
            "min_probability": float(probability.min()),
            "p25_probability": float(np.quantile(probability, 0.25)),
            "median_probability": float(np.median(probability)),
            "p75_probability": float(np.quantile(probability, 0.75)),
            "max_probability": float(probability.max()),
            "near_threshold_rate": float(((probability >= 0.45) & (probability <= 0.55)).mean()),
        })
    return pd.DataFrame(rows)


def _confusion_diagnostics(result: TrainingResult) -> pd.DataFrame:
    rows = []
    for name, output in result.evaluation_predictions.items():
        actual = np.asarray(output["y_true"], dtype=int)
        predicted = np.asarray(output["y_prediction"], dtype=int)
        rows.append({
            "model": name,
            "actual_positive_rate": float(actual.mean()),
            "predicted_positive_rate": float(predicted.mean()),
            "true_negative": int(((actual == 0) & (predicted == 0)).sum()),
            "false_positive": int(((actual == 0) & (predicted == 1)).sum()),
            "false_negative": int(((actual == 1) & (predicted == 0)).sum()),
            "true_positive": int(((actual == 1) & (predicted == 1)).sum()),
        })
    return pd.DataFrame(rows)


def investigate_model_performance(result: TrainingResult) -> Dict:
    """Return diagnostics without fitting any new model."""

    labeled = training_frame(result.feature_frame)
    test_start = pd.Timestamp(result.test_start)
    development = labeled[labeled.index < test_start]
    test = labeled[labeled.index >= test_start]
    train_end = pd.Timestamp(result.train_end)
    train = development[development.index <= train_end]

    validation_windows = []
    for name, run in result.runs.items():
        for window in run.evaluation.get("validation_windows", []):
            validation_start = pd.Timestamp(window["validation_start"])
            validation_end = pd.Timestamp(window["validation_end"])
            validation = development.loc[validation_start:validation_end]
            validation_windows.append({
                "model": name,
                "fold": window["fold"],
                "start": window["validation_start"],
                "end": window["validation_end"],
                **_distribution(validation),
                "accuracy": window["accuracy"],
                "roc_auc": window["roc_auc"],
                "brier_score": window["brier_score"],
            })

    train_positive_rate = float(train["target"].mean())
    majority_class = int(train_positive_rate >= 0.5)
    majority_output = result.evaluation_predictions[BASELINE_MAJORITY]
    momentum_output = result.evaluation_predictions[BASELINE_MOMENTUM]
    expected_majority_prediction = np.full(len(test), majority_class, dtype=int)
    expected_momentum_prediction = (test["return_20d"] > 0).astype(int).to_numpy()

    model_gaps = []
    for name, run in result.runs.items():
        train_roc_auc = run.training_metrics["roc_auc"]
        test_roc_auc = run.evaluation["roc_auc"]
        model_gaps.append({
            "model": name,
            "training_accuracy": run.training_metrics["accuracy"],
            "held_out_accuracy": run.evaluation["accuracy"],
            "accuracy_gap": run.training_metrics["accuracy"] - run.evaluation["accuracy"],
            "training_roc_auc": train_roc_auc,
            "held_out_roc_auc": test_roc_auc,
            "roc_auc_gap": (
                train_roc_auc - test_roc_auc
                if not pd.isna(train_roc_auc) and not pd.isna(test_roc_auc)
                else np.nan
            ),
        })

    missing = result.feature_frame[FEATURE_COLUMNS].isna().sum().rename("missing_count").to_frame()
    missing["missing_rate"] = missing["missing_count"] / len(result.feature_frame)
    missing = missing.reset_index().rename(columns={"index": "feature"})
    zero_variance = labeled[FEATURE_COLUMNS].nunique(dropna=False).loc[lambda series: series <= 1].index.tolist()
    calibration = {}
    for name in result.evaluation_predictions:
        points, reason = calibration_points(result, name)
        calibration[name] = {"points": points, "unavailable_reason": reason}

    notes = []
    for row in model_gaps:
        if row["training_roc_auc"] >= 0.65 and not pd.isna(row["held_out_roc_auc"]) and row["held_out_roc_auc"] <= 0.55:
            notes.append(f"{row['model']} has a large train-to-test ROC-AUC gap, consistent with overfitting or unstable signal.")
        elif not pd.isna(row["held_out_roc_auc"]) and abs(row["held_out_roc_auc"] - 0.5) <= 0.05:
            notes.append(f"{row['model']} held-out ROC-AUC is close to 0.50; this run does not show useful ranking information.")
    if zero_variance:
        notes.append(f"Constant features were found: {', '.join(zero_variance)}.")
    notes.append("Class balance and baseline behavior are descriptive; they do not establish profitability.")

    return {
        "class_distribution": {
            "training": _distribution(train),
            "development_validation_windows": validation_windows,
            "test": _distribution(test),
        },
        "majority_baseline": {
            "training_positive_rate": train_positive_rate,
            "selected_class": majority_class,
            "predicts_one_class": bool(np.unique(majority_output["y_prediction"]).size == 1),
            "implementation_matches": bool(
                np.array_equal(majority_output["y_prediction"], expected_majority_prediction)
            ),
        },
        "momentum_baseline": {
            "definition": "predict 1 exactly when the 20-day return feature is positive",
            "implementation_matches": bool(
                np.array_equal(momentum_output["y_prediction"], expected_momentum_prediction)
            ),
        },
        "missing_values": missing,
        "zero_variance_features": zero_variance,
        "high_correlations": _correlation_pairs(labeled),
        "probability_diagnostics": _probability_diagnostics(result),
        "confusion_diagnostics": _confusion_diagnostics(result),
        "calibration": calibration,
        "model_gaps": pd.DataFrame(model_gaps),
        "validation_windows": pd.DataFrame(validation_windows),
        "notes": notes,
    }


def run_development_horizon_experiments(
    result: TrainingResult,
    horizons: Iterable[int] = (1, 5, 10, 20),
) -> pd.DataFrame:
    """Evaluate alternative horizons only inside the original development period."""

    ohlcv_columns = ["Open", "High", "Low", "Close", "Volume"]
    raw = result.feature_frame.loc[:, ohlcv_columns].copy()
    final_test_start = pd.Timestamp(result.test_start)
    rows = []
    for horizon in horizons:
        try:
            candidate_features = build_feature_frame(raw, FeatureConfig(horizon=int(horizon)))
            candidate_development = candidate_features[candidate_features.index < final_test_start]
            candidate_result = train_models(
                candidate_development,
                FeatureConfig(horizon=int(horizon)),
                model_names=[LOGISTIC_REGRESSION, RANDOM_FOREST],
            )
            for model_name, run in candidate_result.runs.items():
                rows.append({
                    "horizon": int(horizon),
                    "model": model_name,
                    "scope": "development-only held-out window",
                    "accuracy": run.evaluation["accuracy"],
                    "roc_auc": run.evaluation["roc_auc"],
                    "brier_score": run.evaluation["brier_score"],
                    "log_loss": run.evaluation["log_loss"],
                    "observations": run.evaluation["observations"],
                    "development_test_start": candidate_result.test_start,
                    "development_test_end": candidate_result.test_end,
                })
        except Exception as exc:
            rows.append({
                "horizon": int(horizon),
                "model": "Unavailable",
                "scope": "development-only held-out window",
                "reason": str(exc),
            })
    return pd.DataFrame(rows)
