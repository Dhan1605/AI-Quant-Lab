import numpy as np
import pandas as pd
import pytest

from app.backtesting import CostConfig, RiskConfig, StrategyConfig, run_backtest


def prices(rows=80):
    index = pd.date_range("2024-01-01", periods=rows, freq="B")
    close = np.linspace(100, 140, rows)
    return pd.DataFrame({"Open": close - 1, "High": close + 2, "Low": close - 2, "Close": close, "Volume": 1000}, index=index)


def test_signals_execute_at_next_session_open_not_signal_close():
    frame = prices(80)
    result = run_backtest(frame, StrategyConfig("Buy and Hold"), initial_capital=100_000, cost_config=CostConfig(slippage_bps=0))
    buys = result.trades[result.trades["side"] == "BUY"]
    assert len(buys) == 1
    assert buys.iloc[0]["date"] == frame.index[1]
    assert buys.iloc[0]["price"] == pytest.approx(frame.iloc[1]["Open"])
    assert buys.iloc[0]["price"] != frame.iloc[0]["Close"]


def test_transaction_costs_reduce_equity_and_are_logged():
    frame = prices(80)
    free = run_backtest(frame, StrategyConfig("Buy and Hold"), cost_config=CostConfig(slippage_bps=0, brokerage_bps=0, exchange_transaction_bps=0, stt_bps=0, stamp_duty_bps=0, sebi_bps=0))
    costly = run_backtest(frame, StrategyConfig("Buy and Hold"), cost_config=CostConfig())
    assert costly.metrics["total_transaction_costs"] > 0
    assert costly.metrics["total_return"] < free.metrics["total_return"]


def test_position_sizing_limits_shares():
    result = run_backtest(prices(80), StrategyConfig("Buy and Hold"), initial_capital=100_000, risk_config=RiskConfig(position_size=0.25, max_position_allocation=0.25, max_portfolio_exposure=0.25), cost_config=CostConfig(slippage_bps=0))
    buy = result.trades[result.trades["side"] == "BUY"].iloc[0]
    assert buy["gross_value"] <= 25_000


def test_stop_loss_executes_and_missing_data_is_not_invented():
    frame = prices(80)
    frame.iloc[4, frame.columns.get_loc("Low")] = frame.iloc[3]["Open"] * 0.80
    frame.iloc[4, frame.columns.get_loc("Open")] = frame.iloc[3]["Open"] * 0.80
    result = run_backtest(frame, StrategyConfig("Buy and Hold"), risk_config=RiskConfig(stop_loss=0.05), cost_config=CostConfig(slippage_bps=0))
    assert (result.trades["reason"].str.contains("stop-loss")).any()

    missing = frame.drop(frame.index[10])
    result_missing = run_backtest(missing, StrategyConfig("Buy and Hold"), cost_config=CostConfig(slippage_bps=0))
    assert frame.index[10] not in result_missing.equity_curve.index


def test_ml_strategy_does_not_trade_without_aligned_predictions():
    result = run_backtest(prices(80), StrategyConfig("ML Probability Strategy"), cost_config=CostConfig(slippage_bps=0))
    assert result.trades.empty
    assert "not supplied" in result.signal_notes


def test_ml_predictions_are_date_aligned_and_missing_dates_do_not_trade():
    frame = prices(80)
    probabilities = pd.Series(0.9, index=frame.index[[5, 6]])
    result = run_backtest(frame, StrategyConfig("ML Probability Strategy"), cost_config=CostConfig(slippage_bps=0), ml_probabilities=probabilities)
    buys = result.trades[result.trades["side"] == "BUY"]
    assert len(buys) == 1
    assert buys.iloc[0]["date"] == frame.index[6]


def test_metrics_include_drawdown_and_risk_fields():
    result = run_backtest(prices(80), StrategyConfig("Moving Average Crossover"))
    for field in ["total_return", "cagr", "maximum_drawdown", "annualized_volatility", "sharpe_ratio", "sortino_ratio", "calmar_ratio", "total_transaction_costs"]:
        assert field in result.metrics
