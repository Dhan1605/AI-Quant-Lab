"""Long-only historical strategy backtesting with explicit execution assumptions.

Signals are formed at a bar close and, by default, execute at the next bar's
open.  This module is deliberately independent from Streamlit so accounting and
look-ahead tests can exercise it with deterministic data.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd

from app.indicators import add_indicators


@dataclass(frozen=True)
class CostConfig:
    """Indian-equity cost assumptions, expressed in basis points.

    Defaults are illustrative research assumptions, not a broker tariff.  They
    are shown in every result and must be reviewed before any use beyond study.
    """

    brokerage_bps: float = 3.0
    exchange_transaction_bps: float = 3.25
    stt_bps: float = 10.0
    gst_rate: float = 0.18
    stamp_duty_bps: float = 15.0
    sebi_bps: float = 0.01
    slippage_bps: float = 5.0


@dataclass(frozen=True)
class RiskConfig:
    position_size: float = 1.0
    max_position_allocation: float = 1.0
    max_portfolio_exposure: float = 1.0
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    trailing_stop_loss: Optional[float] = None


@dataclass(frozen=True)
class StrategyConfig:
    name: str
    rsi_entry: float = 30.0
    rsi_exit: float = 50.0
    momentum_entry: float = 0.0
    momentum_exit: float = 0.0
    ml_entry_probability: float = 0.60
    ml_exit_probability: float = 0.50


@dataclass
class BacktestResult:
    strategy: str
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    metrics: Dict
    cost_config: CostConfig
    risk_config: RiskConfig
    start_date: str
    end_date: str
    initial_capital: float
    signal_notes: str = ""


TRADE_COLUMNS = [
    "date", "side", "price", "shares", "gross_value", "transaction_cost",
    "cash_after", "reason", "entry_date", "entry_price", "pnl",
]


def _validate_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    required = ["Open", "High", "Low", "Close"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Cannot backtest an empty price frame.")
    result = frame.copy()
    result.index = pd.to_datetime(result.index).tz_localize(None)
    result = result[~result.index.duplicated(keep="last")].sort_index()
    result = result.dropna(subset=required)
    if result.empty or (result[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("OHLCV data must contain positive, non-missing prices.")
    return result


def _costs(notional: float, side: str, config: CostConfig) -> float:
    """Apply configurable Indian cash-equity charges without pretending they are live rates."""
    variable_base = (config.brokerage_bps + config.exchange_transaction_bps + config.sebi_bps) / 10_000
    brokerage_and_regulatory = notional * variable_base
    gst = brokerage_and_regulatory * config.gst_rate
    stt = notional * config.stt_bps / 10_000 if side == "SELL" else 0.0
    stamp = notional * config.stamp_duty_bps / 10_000 if side == "BUY" else 0.0
    return float(brokerage_and_regulatory + gst + stt + stamp)


def _execution_price(open_price: float, side: str, config: CostConfig) -> float:
    slip = config.slippage_bps / 10_000
    return float(open_price * (1 + slip if side == "BUY" else 1 - slip))


def _signals(
    frame: pd.DataFrame,
    config: StrategyConfig,
    ml_probabilities: Optional[pd.Series] = None,
) -> tuple[pd.Series, pd.Series, str]:
    data = add_indicators(frame)
    data["return_20d"] = data["Close"].pct_change(20)
    index = data.index
    entry = pd.Series(False, index=index)
    exit_ = pd.Series(False, index=index)
    name = config.name
    if name == "Buy and Hold":
        entry.iloc[0] = True
        return entry, exit_, "First eligible signal executes at the next session open; held to the end."
    if name == "Moving Average Crossover":
        prior_below = data["SMA_20"].shift(1) <= data["SMA_50"].shift(1)
        prior_above = data["SMA_20"].shift(1) >= data["SMA_50"].shift(1)
        entry = (prior_below & (data["SMA_20"] > data["SMA_50"])).fillna(False)
        exit_ = (prior_above & (data["SMA_20"] < data["SMA_50"])).fillna(False)
        return entry, exit_, "SMA 20/50 signals are calculated at close and execute next session open."
    if name == "RSI Strategy":
        entry = (data["RSI_14"] < config.rsi_entry).fillna(False)
        exit_ = (data["RSI_14"] > config.rsi_exit).fillna(False)
        return entry, exit_, "RSI signals are calculated at close and execute next session open."
    if name == "Momentum Strategy":
        entry = (data["return_20d"] > config.momentum_entry).fillna(False)
        exit_ = (data["return_20d"] <= config.momentum_exit).fillna(False)
        return entry, exit_, "20-day close-to-close momentum signals execute next session open."
    if name == "ML Probability Strategy":
        if ml_probabilities is None or ml_probabilities.empty:
            return entry, exit_, "Unavailable: genuine held-out ML probability predictions were not supplied."
        probabilities = pd.to_numeric(ml_probabilities, errors="coerce").reindex(index)
        entry = (probabilities >= config.ml_entry_probability).fillna(False)
        exit_ = (probabilities < config.ml_exit_probability).fillna(False)
        return entry, exit_, "Only supplied, date-aligned held-out ML probabilities are used; missing dates do not trade."
    raise ValueError(f"Unknown strategy: {name}")


def _stop_price(position: dict, row: pd.Series, risk: RiskConfig) -> tuple[Optional[float], str]:
    entry_price = position["entry_price"]
    candidates = []
    if risk.stop_loss is not None:
        candidates.append((entry_price * (1 - risk.stop_loss), "stop-loss"))
    if risk.take_profit is not None:
        candidates.append((entry_price * (1 + risk.take_profit), "take-profit"))
    if risk.trailing_stop_loss is not None:
        position["high_watermark"] = max(position["high_watermark"], float(row["High"]))
        candidates.append((position["high_watermark"] * (1 - risk.trailing_stop_loss), "trailing-stop"))
    if not candidates:
        return None, ""
    # For a long position, stop-loss/trailing is the lower trigger; take-profit
    # is the upper trigger. Gap-through execution uses the day's open.
    if risk.take_profit is not None and row["High"] >= entry_price * (1 + risk.take_profit):
        take = entry_price * (1 + risk.take_profit)
        if row["Open"] >= take:
            return float(row["Open"]), "take-profit gap"
        return float(take), "take-profit"
    stop_candidates = [item for item in candidates if item[1] != "take-profit"]
    if stop_candidates and row["Low"] <= stop_candidates[0][0]:
        stop = stop_candidates[0][0]
        if row["Open"] <= stop:
            return float(row["Open"]), f"{stop_candidates[0][1]} gap"
        return float(stop), stop_candidates[0][1]
    return None, ""


def _trade_row(date, side, price, shares, gross, cost, cash, reason, position, pnl=np.nan) -> dict:
    return {
        "date": pd.Timestamp(date), "side": side, "price": price, "shares": shares,
        "gross_value": gross, "transaction_cost": cost, "cash_after": cash,
        "reason": reason, "entry_date": position.get("entry_date") if position else None,
        "entry_price": position.get("entry_price") if position else np.nan, "pnl": pnl,
    }


def _metrics(equity: pd.Series, trades: pd.DataFrame, initial_capital: float, periods_per_year: int = 252) -> Dict:
    if equity.empty:
        return {}
    returns = equity.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / periods_per_year)
    total_return = float(equity.iloc[-1] / initial_capital - 1)
    annualized = float((1 + total_return) ** (1 / years) - 1) if equity.iloc[-1] > 0 else np.nan
    drawdown = equity / equity.cummax() - 1
    max_dd = float(drawdown.min())
    volatility = float(returns.std(ddof=1) * np.sqrt(periods_per_year)) if len(returns) > 1 else np.nan
    sharpe = float(returns.mean() / returns.std(ddof=1) * np.sqrt(periods_per_year)) if len(returns) > 1 and returns.std(ddof=1) > 0 else np.nan
    downside = returns[returns < 0].std(ddof=1)
    sortino = float(returns.mean() / downside * np.sqrt(periods_per_year)) if pd.notna(downside) and downside > 0 else np.nan
    calmar = float(annualized / abs(max_dd)) if pd.notna(annualized) and max_dd < 0 else np.nan
    sells = trades[trades["side"] == "SELL"] if not trades.empty else pd.DataFrame()
    wins = sells[sells["pnl"] > 0] if not sells.empty else sells
    losses = sells[sells["pnl"] < 0] if not sells.empty else sells
    gross_profit = float(wins["pnl"].sum()) if not wins.empty else 0.0
    gross_loss = float(-losses["pnl"].sum()) if not losses.empty else 0.0
    monthly = equity.resample("ME").last().pct_change().dropna()
    return {
        "total_return": total_return, "annualized_return": annualized, "cagr": annualized,
        "maximum_drawdown": max_dd, "annualized_volatility": volatility, "sharpe_ratio": sharpe,
        "sortino_ratio": sortino, "calmar_ratio": calmar, "total_trades": int(len(sells)),
        "win_rate": float((sells["pnl"] > 0).mean()) if not sells.empty else np.nan,
        "average_winning_trade": float(wins["pnl"].mean()) if not wins.empty else np.nan,
        "average_losing_trade": float(losses["pnl"].mean()) if not losses.empty else np.nan,
        "profit_factor": float(gross_profit / gross_loss) if gross_loss > 0 else np.nan,
        "average_holding_days": float(sells["holding_days"].mean()) if "holding_days" in sells and not sells.empty else np.nan,
        "turnover": float(trades["gross_value"].sum() / initial_capital) if not trades.empty else 0.0,
        "total_transaction_costs": float(trades["transaction_cost"].sum()) if not trades.empty else 0.0,
        "monthly_returns": monthly,
    }


def run_backtest(
    frame: pd.DataFrame,
    strategy: StrategyConfig,
    initial_capital: float = 100_000.0,
    cost_config: CostConfig = CostConfig(),
    risk_config: RiskConfig = RiskConfig(),
    start_date: Optional[object] = None,
    end_date: Optional[object] = None,
    ml_probabilities: Optional[pd.Series] = None,
) -> BacktestResult:
    """Run one long-only strategy with next-open execution and daily marking."""
    if initial_capital <= 0:
        raise ValueError("Initial capital must be positive.")
    if not 0 < risk_config.position_size <= 1 or not 0 < risk_config.max_position_allocation <= 1 or not 0 < risk_config.max_portfolio_exposure <= 1:
        raise ValueError("Position and exposure allocations must be between 0 and 1.")
    data = _validate_ohlcv(frame)
    if start_date is not None:
        data = data.loc[data.index >= pd.Timestamp(start_date)]
    if end_date is not None:
        data = data.loc[data.index <= pd.Timestamp(end_date)]
    if len(data) < 2:
        raise ValueError("At least two valid sessions are required for next-session execution.")
    entry, exit_, notes = _signals(data, strategy, ml_probabilities)
    cash = float(initial_capital)
    position = None
    pending_entry = False
    pending_exit = False
    trades = []
    equity_rows = []
    for i, (date, row) in enumerate(data.iterrows()):
        # Signals from the prior close become executable at this open.
        if position is not None:
            stop_price, stop_reason = _stop_price(position, row, risk_config)
            if stop_price is not None:
                proceeds = position["shares"] * stop_price
                cost = _costs(proceeds, "SELL", cost_config)
                cash += proceeds - cost
                pnl = proceeds - cost - position["entry_total_cost"]
                record = _trade_row(date, "SELL", stop_price, position["shares"], proceeds, cost, cash, stop_reason, position, pnl)
                record["holding_days"] = (pd.Timestamp(date) - position["entry_date"]).days
                trades.append(record)
                position = None
            elif pending_exit:
                price = _execution_price(float(row["Open"]), "SELL", cost_config)
                proceeds = position["shares"] * price
                cost = _costs(proceeds, "SELL", cost_config)
                cash += proceeds - cost
                pnl = proceeds - cost - position["entry_total_cost"]
                record = _trade_row(date, "SELL", price, position["shares"], proceeds, cost, cash, "signal exit", position, pnl)
                record["holding_days"] = (pd.Timestamp(date) - position["entry_date"]).days
                trades.append(record)
                position = None
        if position is None and pending_entry and i > 0:
            price = _execution_price(float(row["Open"]), "BUY", cost_config)
            equity_at_open = cash
            allocation = min(risk_config.position_size, risk_config.max_position_allocation, risk_config.max_portfolio_exposure)
            shares = int((equity_at_open * allocation) // price)
            while shares > 0:
                gross = shares * price
                cost = _costs(gross, "BUY", cost_config)
                if gross + cost <= cash:
                    break
                shares -= 1
            if shares > 0:
                gross = shares * price
                cost = _costs(gross, "BUY", cost_config)
                cash -= gross + cost
                position = {"shares": shares, "entry_price": price, "entry_date": pd.Timestamp(date), "entry_total_cost": gross + cost, "high_watermark": float(row["High"])}
                trades.append(_trade_row(date, "BUY", price, shares, gross, cost, cash, "signal entry", position))
        pending_entry = bool(entry.iloc[i])
        pending_exit = bool(exit_.iloc[i])
        market_value = position["shares"] * float(row["Close"]) if position else 0.0
        equity_rows.append({"date": date, "cash": cash, "position_value": market_value, "equity": cash + market_value, "position": int(position is not None)})
    # Liquidate at the final close, explicitly marked as end-of-test valuation.
    if position is not None:
        date = data.index[-1]
        price = _execution_price(float(data.iloc[-1]["Close"]), "SELL", cost_config)
        proceeds = position["shares"] * price
        cost = _costs(proceeds, "SELL", cost_config)
        cash += proceeds - cost
        pnl = proceeds - cost - position["entry_total_cost"]
        record = _trade_row(date, "SELL", price, position["shares"], proceeds, cost, cash, "end of test", position, pnl)
        record["holding_days"] = (pd.Timestamp(date) - position["entry_date"]).days
        trades.append(record)
        equity_rows[-1]["cash"] = cash
        equity_rows[-1]["position_value"] = 0.0
        equity_rows[-1]["equity"] = cash
        equity_rows[-1]["position"] = 0
    equity = pd.DataFrame(equity_rows).set_index("date")
    trades_frame = pd.DataFrame(trades)
    if trades_frame.empty:
        trades_frame = pd.DataFrame(columns=TRADE_COLUMNS + ["holding_days"])
    else:
        trades_frame = trades_frame.reindex(columns=TRADE_COLUMNS + ["holding_days"])
    metrics = _metrics(equity["equity"], trades_frame, initial_capital)
    metrics["start_date"] = equity.index[0].isoformat()
    metrics["end_date"] = equity.index[-1].isoformat()
    return BacktestResult(strategy=strategy.name, equity_curve=equity, trades=trades_frame, metrics=metrics, cost_config=cost_config, risk_config=risk_config, start_date=equity.index[0].isoformat(), end_date=equity.index[-1].isoformat(), initial_capital=initial_capital, signal_notes=notes)


def comparison_frame(results: Dict[str, BacktestResult]) -> pd.DataFrame:
    rows = []
    for name, result in results.items():
        rows.append({"strategy": name, **{key: value for key, value in result.metrics.items() if not isinstance(value, pd.Series)}})
    return pd.DataFrame(rows)
