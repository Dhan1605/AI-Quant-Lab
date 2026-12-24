from pathlib import Path

from app.ml_storage import list_predictions, save_model_run, save_prediction


def test_ml_model_and_prediction_persistence(tmp_path: Path):
    path = tmp_path / "ml.db"
    model_id = save_model_run(
        ticker="TEST.NS",
        model_name="Random Forest",
        model_version="phase3-test",
        horizon=5,
        feature_version="phase3-v1",
        feature_config={"features": ["RSI_14"]},
        metrics={"accuracy": 0.52, "roc_auc": None},
        train_start="2022-01-01",
        train_end="2024-01-01",
        test_start="2024-01-08",
        test_end="2024-06-01",
        training_rows=300,
        trained_at_utc="2024-06-01T00:00:00+00:00",
        path=path,
    )
    prediction_id = save_prediction(
        "TEST.NS",
        model_id,
        {
            "model": "Random Forest",
            "horizon": 5,
            "prediction_date": "2024-06-03",
            "latest_market_data_date": "2024-06-03",
            "probability_positive": 0.61,
            "probability_non_positive": 0.39,
            "prediction": 1,
        },
        path=path,
    )

    predictions = list_predictions("TEST.NS", path=path)
    assert prediction_id > 0
    assert len(predictions) == 1
    assert predictions[0]["model_name"] == "Random Forest"
    assert predictions[0]["probability_positive"] == 0.61
