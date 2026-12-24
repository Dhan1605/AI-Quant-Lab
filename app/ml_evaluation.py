"""Held-out evaluation helpers for the dedicated ML evaluation dashboard."""

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from app.ml_engine import TrainingResult


MIN_CALIBRATION_SAMPLES = 20


def held_out_predictions(result: TrainingResult, name: str) -> Dict:
    """Return only final-test predictions retained by the training pipeline."""

    if name not in result.evaluation_predictions:
        raise KeyError(f"No held-out predictions are available for {name}.")
    return result.evaluation_predictions[name]


def calibration_points(
    result: TrainingResult,
    name: str,
    n_bins: int = 5,
) -> Tuple[pd.DataFrame, Optional[str]]:
    """Create calibration points from held-out probabilities only."""

    output = held_out_predictions(result, name)
    y_true = np.asarray(output["y_true"], dtype=int)
    y_probability = np.asarray(output["y_probability"], dtype=float)
    if len(y_true) < MIN_CALIBRATION_SAMPLES:
        return pd.DataFrame(columns=["mean_predicted_probability", "observed_positive_rate"]), (
            f"Unavailable: only {len(y_true)} held-out observations; at least {MIN_CALIBRATION_SAMPLES} are recommended."
        )
    if len(np.unique(y_true)) < 2:
        return pd.DataFrame(columns=["mean_predicted_probability", "observed_positive_rate"]), (
            "Unavailable: the held-out window contains only one target class."
        )
    observed, predicted = calibration_curve(y_true, y_probability, n_bins=n_bins, strategy="quantile")
    return pd.DataFrame({
        "mean_predicted_probability": predicted,
        "observed_positive_rate": observed,
    }), None


def evaluation_ranges(result: TrainingResult, name: str) -> Dict[str, str]:
    """Return training, validation, and test date/sample metadata."""

    if name in result.runs:
        evaluation = result.runs[name].evaluation
        windows = evaluation.get("validation_windows", [])
        validation_start = windows[0].get("validation_start") if windows else None
        validation_end = windows[-1].get("validation_end") if windows else None
        validation_rows = int(sum(window.get("validation_rows", 0) for window in windows))
        fit_rows = int(evaluation.get("fit_rows", 0))
        test_rows = int(evaluation.get("test_rows", result.test_rows))
    else:
        validation_start = None
        validation_end = None
        validation_rows = 0
        fit_rows = result.training_rows
        test_rows = result.test_rows
    return {
        "training_start": result.train_start,
        "training_end": result.train_end,
        "training_rows": str(fit_rows),
        "validation_start": validation_start or "Unavailable for baseline",
        "validation_end": validation_end or "Unavailable for baseline",
        "validation_rows": str(validation_rows),
        "test_start": result.test_start,
        "test_end": result.test_end,
        "test_rows": str(test_rows),
    }
