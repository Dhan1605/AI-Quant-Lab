"""Streamlit interface for the research-only Strategy Backtester."""

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.backtesting import (
    BacktestResult, CostConfig, RiskConfig, StrategyConfig, comparison_frame,
    run_backtest,
)
from app.config import WATCHLIST, Stock
from app.data_provider import DataProviderError, get_history
from app.indicators import add_indicators
from app.ml_engine import LOGISTIC_REGRESSION, train_models
from app.ml_features import FeatureConfig, FeatureEngineeringError, training_frame, build_feature_frame


STRATEGIES = ["Buy and Hold", "Moving Average Crossover", "RSI Strategy", "Momentum Strategy", "ML Probability Strategy"]


def _pct(value: object) -> str:
    return "—" if value is None or pd.isna(value) else f"{float(value):.2%}"


def _num(value: object) -> str:
    return "—" if value is None or pd.isna(value) else f"{float(value):,.3f}"


def _equity_chart(results: dict) -> go.Figure:
    fig = go.Figure()
    for name, result in results.items():
        fig.add_trace(go.Scatter(x=result.equity_curve.index, y=result.equity_curve["equity"], mode="lines", name=name))
    fig.update_layout(title="Portfolio equity curves", yaxis_title="Portfolio value", template="plotly_dark", height=440)
    return fig


def _drawdown_chart(result: BacktestResult) -> go.Figure:
    equity = result.equity_curve["equity"]
    drawdown = equity / equity.cummax() - 1
    fig = go.Figure(go.Scatter(x=drawdown.index, y=drawdown, fill="tozeroy", name=result.strategy, line={"color": "#f87171"}))
    fig.update_layout(title=f"Drawdown · {result.strategy}", yaxis_title="Drawdown", yaxis_tickformat=".1%", template="plotly_dark", height=300)
    return fig


def _monthly_heatmap(result: BacktestResult) -> go.Figure:
    monthly = result.equity_curve["equity"].resample("ME").last().pct_change().dropna()
    if monthly.empty:
        return go.Figure()
    matrix = pd.DataFrame({"year": monthly.index.year, "month": monthly.index.month, "return": monthly.values})
    pivot = matrix.pivot(index="year", columns="month", values="return").reindex(columns=range(1, 13))
    fig = go.Figure(go.Heatmap(z=pivot.values, x=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], y=pivot.index, colorscale="RdYlGn", zmid=0, colorbar={"tickformat": ".1%"}))
    fig.update_layout(title=f"Monthly returns · {result.strategy}", template="plotly_dark", height=320)
    return fig


def _ml_probabilities(raw: pd.DataFrame) -> Optional[pd.Series]:
    """Return only genuine final held-out probabilities from the Phase 3 engine."""
    try:
        features = build_feature_frame(raw, FeatureConfig(horizon=5))
        result = train_models(features, FeatureConfig(horizon=5), model_names=[LOGISTIC_REGRESSION])
        labeled = training_frame(features)
        test_index = labeled.index[labeled.index >= pd.Timestamp(result.test_start)]
        values = result.evaluation_predictions[LOGISTIC_REGRESSION]["y_probability"]
        return pd.Series(values, index=test_index, name="probability_positive")
    except (FeatureEngineeringError, ValueError):
        return None


def render_strategy_backtester(selected_stock: Stock, period: str = "2y") -> None:
    st.header("Strategy Backtester")
    st.warning("Research-only simulator. Historical results are not forecasts, guarantees, or evidence of profitability.")
    st.caption("Signals use the bar close and execute at the next available session open. Stop/take-profit gap-throughs execute at the open.")
    # These controls intentionally live in the page body rather than only in
    # the global dashboard sidebar, so the complete backtest configuration is
    # visible when this page is selected.
    stock_labels = [f"{stock.symbol} · {stock.sector}" for stock in WATCHLIST]
    selected_label = st.selectbox("Stock", stock_labels, index=stock_labels.index(f"{selected_stock.symbol} · {selected_stock.sector}"), key="backtest_stock")
    selected_stock = WATCHLIST[stock_labels.index(selected_label)]
    try:
        raw = get_history(selected_stock.ticker, period=period)
    except DataProviderError as exc:
        st.error(str(exc))
        return
    min_date, max_date = raw.index[0].date(), raw.index[-1].date()
    date_col, capital_col, mode_col = st.columns(3)
    with date_col:
        start, end = st.date_input("Backtest date range", value=(min_date, max_date), min_value=min_date, max_value=max_date, key="backtest_dates")
    with capital_col:
        initial_capital = st.number_input("Initial capital (INR)", min_value=1_000.0, value=100_000.0, step=10_000.0, key="backtest_capital")
    with mode_col:
        run_all = st.checkbox("Run all five strategies", value=False, key="backtest_run_all")
        strategy_name = st.selectbox("Strategy", STRATEGIES, key="backtest_strategy", disabled=run_all)
    st.subheader("Portfolio and risk controls")
    sizing_col, allocation_col, exposure_col, stop_col, take_col, trail_col = st.columns(6)
    with sizing_col:
        position_size = st.slider("Position sizing", 0.05, 1.0, 1.0, 0.05, key="backtest_position")
    with allocation_col:
        max_allocation = st.slider("Max allocation", 0.05, 1.0, 1.0, 0.05, key="backtest_max_position")
    with exposure_col:
        exposure = st.slider("Max exposure", 0.05, 1.0, 1.0, 0.05, key="backtest_exposure")
    with stop_col:
        stop_loss = st.number_input("Stop-loss %", min_value=0.0, value=0.0, step=0.5, key="backtest_stop", help="Zero disables stop-loss.")
    with take_col:
        take_profit = st.number_input("Take-profit %", min_value=0.0, value=0.0, step=0.5, key="backtest_take", help="Zero disables take-profit.")
    with trail_col:
        trailing = st.number_input("Trailing stop %", min_value=0.0, value=0.0, step=0.5, key="backtest_trailing", help="Zero disables trailing stop.")
    st.subheader("Transaction costs and slippage · basis points")
    brokerage_col, exchange_col, stt_col, stamp_col, sebi_col, slippage_col = st.columns(6)
    with brokerage_col:
        brokerage = st.number_input("Brokerage", min_value=0.0, value=3.0, step=0.5, key="cost_brokerage")
    with exchange_col:
        exchange = st.number_input("Exchange charges", min_value=0.0, value=3.25, step=0.25, key="cost_exchange")
    with stt_col:
        stt = st.number_input("STT · sell", min_value=0.0, value=10.0, step=1.0, key="cost_stt")
    with stamp_col:
        stamp = st.number_input("Stamp duty · buy", min_value=0.0, value=15.0, step=1.0, key="cost_stamp")
    with sebi_col:
        sebi = st.number_input("SEBI charges", min_value=0.0, value=0.01, step=0.01, key="cost_sebi")
    with slippage_col:
        slippage = st.number_input("Slippage", min_value=0.0, value=5.0, step=1.0, key="cost_slippage")
    st.subheader("Strategy-specific parameters")
    parameter_col1, parameter_col2 = st.columns(2)
    with parameter_col1:
        rsi_entry = st.number_input("RSI entry threshold", 1.0, 99.0, 30.0, key="rsi_entry")
        momentum_entry = st.number_input("Momentum entry (%)", -100.0, 100.0, 0.0, key="mom_entry")
        ml_entry = st.number_input("ML entry probability", 0.50, 0.99, 0.60, 0.01, key="ml_entry")
    with parameter_col2:
        rsi_exit = st.number_input("RSI exit threshold", 1.0, 99.0, 50.0, key="rsi_exit")
        momentum_exit = st.number_input("Momentum exit (%)", -100.0, 100.0, 0.0, key="mom_exit")
        ml_exit = st.number_input("ML exit probability", 0.01, 0.99, 0.50, 0.01, key="ml_exit")
    try:
        if start >= end:
            st.error("The backtest start date must precede the end date.")
            return
    except (TypeError, ValueError):
        st.error("Select both a valid start and end date.")
        return
    p = lambda value: value / 100 if value > 0 else None
    strategy = StrategyConfig(strategy_name, rsi_entry=rsi_entry, rsi_exit=rsi_exit, momentum_entry=momentum_entry / 100, momentum_exit=momentum_exit / 100, ml_entry_probability=ml_entry, ml_exit_probability=ml_exit)
    costs = CostConfig(brokerage, exchange, stt, 0.18, stamp, sebi, slippage)
    risk = RiskConfig(position_size, max_allocation, exposure, p(stop_loss), p(take_profit), p(trailing))
    if not st.button("Run Backtest", type="primary", key="run_backtest", use_container_width=True):
        st.info("Configure assumptions and click Run Backtest.")
        return
    ml_probabilities = None
    selected_names = STRATEGIES if run_all else [strategy_name]
    if "ML Probability Strategy" in selected_names:
        with st.spinner("Training the existing model on historical development data and loading held-out predictions…"):
            ml_probabilities = _ml_probabilities(raw)
        if ml_probabilities is None:
            st.error("No genuine held-out ML predictions are available for this history. No ML trades were generated.")
    try:
        test_frame = raw.loc[pd.Timestamp(start):pd.Timestamp(end)]
        results = {}
        for name in selected_names:
            results[name] = run_backtest(test_frame, StrategyConfig(name, rsi_entry=rsi_entry, rsi_exit=rsi_exit, momentum_entry=momentum_entry / 100, momentum_exit=momentum_exit / 100, ml_entry_probability=ml_entry, ml_exit_probability=ml_exit), initial_capital, costs, risk, ml_probabilities=ml_probabilities)
        if "Buy and Hold" not in results:
            results["Buy and Hold"] = run_backtest(test_frame, StrategyConfig("Buy and Hold"), initial_capital, costs, risk)
    except (ValueError, DataProviderError) as exc:
        st.error(str(exc))
        return
    result = results[selected_names[0]]
    st.success(f"Completed {len(results)} strategy run(s) over {result.start_date[:10]} to {result.end_date[:10]}.")
    st.plotly_chart(_equity_chart(results), use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.plotly_chart(_drawdown_chart(result), use_container_width=True)
    with right:
        st.plotly_chart(_monthly_heatmap(result), use_container_width=True)
    table = comparison_frame(results)
    display_columns = ["strategy", "total_return", "cagr", "maximum_drawdown", "annualized_volatility", "sharpe_ratio", "sortino_ratio", "calmar_ratio", "total_trades", "win_rate", "profit_factor", "turnover", "total_transaction_costs"]
    display = table[[column for column in display_columns if column in table]].copy()
    for column in ["total_return", "cagr", "maximum_drawdown", "annualized_volatility", "win_rate"]:
        if column in display:
            display[column] = display[column].map(_pct)
    for column in ["sharpe_ratio", "sortino_ratio", "calmar_ratio", "profit_factor", "turnover", "total_transaction_costs"]:
        if column in display:
            display[column] = display[column].map(_num)
    st.subheader("Strategy comparison")
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.caption("Buy-and-hold is calculated over the identical date range and with the identical cost assumptions.")
    st.subheader("Execution assumptions")
    st.json({"costs_bps": costs.__dict__, "risk": risk.__dict__, "signal_notes": result.signal_notes})
    st.subheader("Trade history")
    if result.trades.empty:
        st.info("No trades were generated under these assumptions.")
    else:
        st.dataframe(result.trades, use_container_width=True, hide_index=True)
        st.download_button("Download trade history CSV", result.trades.to_csv(index=False), "ai_quant_lab_trades.csv", "text/csv")
    st.download_button("Download strategy metrics CSV", table.to_csv(index=False), "ai_quant_lab_backtest_metrics.csv", "text/csv")
