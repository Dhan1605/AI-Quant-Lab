# AI Quant Lab

### An AI-powered quantitative research and algorithmic strategy backtesting platform for Indian equities.

AI Quant Lab is a research-only Python and Streamlit application for exploring historical NSE stock data, technical indicators, machine-learning diagnostics, local AI-assisted research, and realistic long-only strategy simulations.

It is designed as an educational and portfolio project: the platform does not place orders, connect to brokers, or claim that any model or strategy is profitable.

## Project overview

The application brings several research workflows into one dashboard:

- NSE market intelligence for a 20-stock watchlist.
- Cached historical OHLCV retrieval through Yahoo Finance via `yfinance`.
- An Ollama-powered AI Research Assistant with optional Gemini support.
- A leakage-aware ML Prediction Engine.
- Held-out model evaluation and statistical performance investigation.
- Native and permutation feature-importance diagnostics.
- A long-only Strategy Backtester with configurable execution costs and risk controls.

## Problem statement and objectives

Quantitative research often fails when data provenance, chronological splitting, transaction costs, execution timing, and uncertainty are hidden. AI Quant Lab makes those assumptions visible and testable for Indian-equity research while keeping the scope safely separate from live trading.

The objectives are to make historical research reproducible, separate data retrieval from modeling and simulation, detect look-ahead bias, expose risk and cost assumptions, and provide a clean foundation for future research without adding automated trading.

## Core features

### NSE Market Intelligence

- Dark dashboard with 20 major NSE symbols.
- Historical candlesticks, SMA 20/50/200, RSI, and MACD.
- Stock comparison, calculated research summaries, caching, timestamps, and error handling.

### AI Research Assistant

- Ollama is the default local provider; no cloud API key is required.
- Stock-aware conversational interface and structured research reports.
- Optional Gemini REST provider through an environment variable.
- Clear separation between retrieved data, calculated indicators, AI interpretation, and unavailable information.

### Machine Learning

- Logistic Regression and Random Forest, with optional XGBoost when installed.
- Features built only from current and historical observations.
- Chronological split with a purging gap equal to the forward-return horizon.
- Held-out accuracy, precision, recall, F1, ROC-AUC, Brier score, log loss, confusion matrices, and calibration curves.
- Majority-class and 20-day momentum baselines.
- Native coefficient magnitude and signed coefficients kept separate from permutation importance.
- ML Performance Investigation page for class balance, probabilities, correlations, missingness, train/test gaps, and development-only horizon experiments.

### Strategy Backtesting

The simulator is long-only and executes close-based signals at the next available session open by default. It supports:

1. Buy and Hold.
2. Moving Average Crossover using SMA 20 and SMA 50.
3. RSI Strategy with configurable entry and exit thresholds.
4. Momentum Strategy using configurable 20-day momentum conditions.
5. ML Probability Strategy using only supplied, date-aligned held-out ML probabilities. Missing predictions do not create trades.

The Strategy Backtester exposes position sizing, allocation and exposure limits, stop-loss, take-profit, trailing stop, brokerage, exchange charges, STT, GST, stamp duty, SEBI charges, and slippage. It produces equity curves, drawdowns, monthly returns, trade logs, comparison tables, and CSV downloads.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit dashboard] --> DATA[Data provider boundary]
    DATA --> YF[Yahoo Finance / yfinance]
    DATA --> IND[Indicators and research analysis]
    IND --> RESEARCH[AI Research Assistant]
    RESEARCH --> OLLAMA[Ollama local HTTP API]
    RESEARCH --> GEMINI[Optional Gemini REST API]
    IND --> FEATURES[Leakage-aware feature engineering]
    FEATURES --> ML[ML Prediction Engine]
    ML --> EVAL[Held-out evaluation and investigation]
    DATA --> BT[Strategy Backtesting Engine]
    FEATURES --> BT
    ML --> BT
    BT --> REPORT[Equity, risk, trades, CSV exports]
    ML --> DB[(Local SQLite research history)]
    RESEARCH --> DB
```

## Technology stack

Python 3.9+, Streamlit, Pandas, NumPy, Plotly, scikit-learn, optional XGBoost, yfinance, Requests, SQLite, Pytest, and Ollama.

## Market-data pipeline

`app/data_provider.py` is the provider boundary. It retrieves daily OHLCV history, normalizes Yahoo Finance schemas, removes unusable rows, attaches provenance timestamps, and caches responses for 15 minutes in Streamlit.

Yahoo Finance is convenient for research and prototyping, but it is not an institutional-grade feed. Data may be delayed, incomplete, revised, rate-limited, or unavailable. It must not be treated as an execution, compliance, or valuation source of truth.

## Machine-learning methodology

The ML target is whether the close-to-close return over the selected forward horizon is positive. Features include returns, momentum, RSI, MACD, moving-average distances, volatility, Bollinger width, and volume measures.

The pipeline uses chronological train/test separation, a purging gap for overlapping forward-return labels, walk-forward validation inside the development period, and a final held-out evaluation window. The final test period is not used for alternative-horizon selection. Classification metrics are descriptive diagnostics and do not establish trading profitability.

## Backtesting methodology

- Signals use information available at the bar close.
- Default execution is at the next trading session's open.
- Gap-through stop and take-profit events execute at the open under an explicit assumption.
- Position sizing is limited by configured allocation and exposure caps.
- Every entry and exit includes configured transaction costs and slippage.
- Open positions are liquidated at the end of the test period for reporting.
- Buy-and-hold is evaluated over the same date range and with the same cost assumptions.

The simulator reports total return, annualized return/CAGR, maximum drawdown, annualized volatility, Sharpe ratio, Sortino ratio, Calmar ratio, total trades, win rate, average winning and losing trades, profit factor, average holding period, turnover, and total transaction costs. Default Indian cost values are illustrative research assumptions, not current broker tariffs.

## Installation

```bash
git clone <repository-url>
cd AI-Quant-Lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Environment configuration

```bash
cp .env.example .env
```

The application reads environment variables directly; it does not automatically load `.env`. Export values in your shell or use a process manager that loads the file.

### Ollama

```bash
ollama serve
ollama pull qwen3.5:4b
export AI_PROVIDER=ollama
export OLLAMA_MODEL=qwen3.5:4b
```

### Optional Gemini

```bash
export AI_PROVIDER=gemini
export GEMINI_API_KEY="your-key-here"
export GEMINI_MODEL=gemini-3.5-flash-lite
```

Never commit a real API key. `.env`, Streamlit secrets, local databases, virtual environments, and generated model artifacts are ignored by Git.

## Run the application

```bash
source .venv/bin/activate
streamlit run app.py
```

Open `http://localhost:8501` and choose a workflow from the sidebar. The dashboard is research-only: it has no broker integration and cannot place real-money trades.

## Run tests

```bash
source .venv/bin/activate
python -m pytest -q
```

Tests use deterministic synthetic OHLCV fixtures for calculations and accounting. The application retrieves real historical data only when the running dashboard requests it.

## Repository structure

```text
app.py                  Streamlit entry point
app/                    Application modules and UI
tests/                  Unit and Streamlit UI tests
docs/                   Security and maintenance notes
assets/                 Real repository screenshots, when added
.env.example            Safe configuration template
requirements.txt        Runtime and test dependencies
```

## Known limitations

- Yahoo Finance data is not guaranteed complete or institutional grade.
- Corporate actions, dividends, taxes, borrow costs, market impact, and exchange-specific nuances may require deeper modeling.
- The backtester is single-stock and long-only; it does not optimize portfolios.
- ML predictions are research diagnostics and may be unavailable for dates without genuine held-out predictions.
- Backtests are sensitive to data revisions, parameter choices, costs, and execution assumptions.
- No result should be interpreted as a forecast, recommendation, or guarantee of future performance.

## Future development roadmap

- Add validated institutional or exchange data adapters.
- Expand corporate-action and dividend treatment.
- Add walk-forward strategy reports with frozen parameter manifests.
- Add basket-level research without portfolio optimization claims.
- Improve experiment tracking, reproducibility metadata, and report export.
- Add more robust market-impact and liquidity assumptions.

## Screenshots

No screenshots are included until they can be captured from a genuine running application without exposing secrets or fabricated metrics. See [assets/README.md](assets/README.md) for exact filenames to add.

## License

No license has been selected yet. Add a license file before accepting external contributions or presenting the project as reusable open-source software.
