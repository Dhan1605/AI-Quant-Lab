import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

import app.ml_engine as ml_engine
from app.ml_engine import (
    BASELINE_MAJORITY,
    BASELINE_MOMENTUM,
    LOGISTIC_REGRESSION,
    RANDOM_FOREST,
    generate_prediction,
    train_models,
)
from app.ml_features import FeatureConfig, build_feature_frame
from app.ml_evaluation import calibration_points, evaluation_ranges
from app.ml_investigation import investigate_model_performance, run_development_horizon_experiments
from app.ml_ui import _feature_importance_display


def make_prices(rows: int = 420) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    index = pd.date_range("2022-01-03", periods=rows, freq="B")
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.013, rows)))
    close = pd.Series(close, index=index)
    return pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(1000, 5000, rows),
        },
        index=index,
    )


def test_models_use_chronological_purged_evaluation_and_generate_probability():
    feature_frame = build_feature_frame(make_prices(), FeatureConfig(horizon=5))
    result = train_models(
        feature_frame,
        FeatureConfig(horizon=5),
        model_names=[LOGISTIC_REGRESSION, RANDOM_FOREST],
    )

    assert set(result.runs) == {LOGISTIC_REGRESSION, RANDOM_FOREST}
    assert result.train_end < result.test_start
    assert result.training_rows > result.test_rows
    assert {BASELINE_MAJORITY, BASELINE_MOMENTUM}.issubset(set(result.comparison["model"]))
    for run in result.runs.values():
        assert 0 <= run.evaluation["accuracy"] <= 1
        assert 0 <= run.evaluation["brier_score"] <= 1
        assert len(run.evaluation["confusion_matrix"]) == 2
        assert not run.feature_importance.empty
        assert {"signed_coefficient", "native_importance_normalized", "permutation_importance_normalized", "permutation_metric"}.issubset(run.feature_importance.columns)
        assert run.feature_importance["native_importance_normalized"].sum() == pytest.approx(1.0)
        assert run.feature_importance["permutation_importance"].is_monotonic_decreasing

    prediction = generate_prediction(result, RANDOM_FOREST)
    assert 0 <= prediction["probability_positive"] <= 1
    assert prediction["probability_positive"] + prediction["probability_non_positive"] == 1
    assert prediction["training_sample_size"] == result.training_rows
    assert prediction["prediction_date"] == result.feature_frame.index[-1].isoformat()
    assert set(result.evaluation_predictions) >= {LOGISTIC_REGRESSION, RANDOM_FOREST, BASELINE_MAJORITY, BASELINE_MOMENTUM}
    for output in result.evaluation_predictions.values():
        assert len(output["y_true"]) == result.test_rows
        assert len(output["y_probability"]) == result.test_rows
    points, reason = calibration_points(result, RANDOM_FOREST)
    assert reason is None
    assert not points.empty
    ranges = evaluation_ranges(result, LOGISTIC_REGRESSION)
    assert ranges["training_rows"] == str(result.runs[LOGISTIC_REGRESSION].evaluation["fit_rows"])
    assert ranges["test_rows"] == str(result.test_rows)


def test_logistic_signed_coefficients_and_negative_permutation_are_preserved(monkeypatch):
    class FakeLogistic:
        coef_ = np.array([[2.0, -1.0, 0.5]])

    estimator = FakeLogistic()
    x_test = pd.DataFrame([[1, 2, 3], [2, 1, 4]], columns=["feature_a", "feature_b", "feature_c"])
    y_test = pd.Series([0, 1])
    monkeypatch.setattr(
        ml_engine,
        "permutation_importance",
        lambda *args, **kwargs: SimpleNamespace(importances_mean=np.array([0.20, -0.10, 0.05])),
    )

    importance = ml_engine._importance(estimator, x_test, y_test)

    assert importance.iloc[0]["feature"] == "feature_a"
    assert importance.iloc[-1]["feature"] == "feature_b"
    assert importance.loc[importance["feature"] == "feature_b", "signed_coefficient"].iloc[0] == -1.0
    assert importance.loc[importance["feature"] == "feature_b", "native_importance"].iloc[0] == 1.0
    assert importance.loc[importance["feature"] == "feature_b", "permutation_importance"].iloc[0] == -0.10
    assert importance["permutation_metric"].iloc[0] == "roc_auc"
    assert "combined_rank_score" not in importance.columns


def test_chart_and_table_share_the_same_sorted_importance_rows():
    raw = pd.DataFrame(
        {
            "feature": ["low", "high", "negative"],
            "native_importance_normalized": [0.8, 0.1, 0.1],
            "permutation_importance": [-0.1, 0.4, 0.2],
        }
    )
    display = _feature_importance_display(raw, limit=3)
    chart_labels = display["feature"].tolist()
    table_labels = display["feature"].tolist()
    assert chart_labels == table_labels == ["high", "negative", "low"]


def test_performance_investigation_verifies_baselines_and_distributions():
    feature_frame = build_feature_frame(make_prices(), FeatureConfig(horizon=5))
    result = train_models(
        feature_frame,
        FeatureConfig(horizon=5),
        model_names=[LOGISTIC_REGRESSION, RANDOM_FOREST],
    )
    diagnostics = investigate_model_performance(result)

    assert diagnostics["majority_baseline"]["implementation_matches"] is True
    assert diagnostics["momentum_baseline"]["implementation_matches"] is True
    assert diagnostics["class_distribution"]["test"]["rows"] == result.test_rows
    assert not diagnostics["probability_diagnostics"].empty
    assert not diagnostics["confusion_diagnostics"].empty
    assert not diagnostics["validation_windows"].empty


def test_alternative_horizon_experiment_stays_before_final_test_start():
    feature_frame = build_feature_frame(make_prices(), FeatureConfig(horizon=5))
    result = train_models(
        feature_frame,
        FeatureConfig(horizon=5),
        model_names=[LOGISTIC_REGRESSION],
    )
    experiments = run_development_horizon_experiments(result, horizons=(1,))

    assert not experiments.empty
    available = experiments[experiments["model"] != "Unavailable"]
    assert not available.empty
    assert (pd.to_datetime(available["development_test_end"]) < pd.Timestamp(result.test_start)).all()
