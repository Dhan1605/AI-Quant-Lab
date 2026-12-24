"""Streamlit dashboard for AI Quant Lab Phase 1."""

from typing import List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from app.ai_provider import AIProviderError
from app.analysis import compute_stock_summary, normalize_for_comparison, research_notes
from app.config import WATCHLIST, WATCHLIST_BY_TICKER, Stock
from app.data_provider import DataProviderError, clear_history_cache, format_timestamp, get_history
from app.database import delete_report, get_report, list_reports, save_report
from app.indicators import add_indicators
from app.ml_ui import render_ml_prediction_engine
from app.ml_evaluation_ui import render_ml_model_evaluation
from app.ml_investigation_ui import render_ml_performance_investigation
from app.backtesting_ui import render_strategy_backtester
from app.research_engine import ResearchEngine


COLORS = {
    "background": "#0b1220",
    "panel": "#111827",
    "grid": "#243244",
    "text": "#e5e7eb",
    "muted": "#94a3b8",
    "accent": "#38bdf8",
    "positive": "#22c55e",
    "negative": "#f87171",
    "amber": "#f59e0b",
}


def _apply_theme() -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{ background: {COLORS['background']}; color: {COLORS['text']}; }}
        [data-testid="stSidebar"] {{ background: #0f172a; border-right: 1px solid {COLORS['grid']}; }}
        [data-testid="stMetric"] {{ background: {COLORS['panel']}; border: 1px solid {COLORS['grid']}; padding: 14px 12px; border-radius: 8px; min-height: 92px; overflow: visible; }}
        [data-testid="stMetricLabel"] {{ color: {COLORS['muted']}; }}
        [data-testid="stMetricValue"] {{ font-size: clamp(1rem, 2.2vw, 1.55rem); white-space: nowrap; overflow: visible; }}
        [data-testid="stMetricDelta"] {{ white-space: nowrap; }}
        [data-testid="stHorizontalBlock"] {{ gap: 0.75rem; }}
        h1, h2, h3 {{ letter-spacing: -0.02em; }}
        .quant-caption {{ color: {COLORS['muted']}; font-size: 0.86rem; }}
        .provider-warning {{ background: #33220a; border-left: 4px solid {COLORS['amber']}; padding: 0.75rem 1rem; border-radius: 4px; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _format_number(value: object, decimals: int = 2, suffix: str = "") -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{float(value):,.{decimals}f}{suffix}"


def _stock_label(stock: Stock) -> str:
    return f"{stock.symbol} · {stock.sector}"


def _plot_layout(fig: go.Figure, height: int = 500) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor=COLORS["panel"],
        plot_bgcolor=COLORS["panel"],
        font={"color": COLORS["text"]},
        margin={"l": 10, "r": 10, "t": 92, "b": 28},
        legend={"orientation": "h", "y": 1.12, "x": 0, "yanchor": "bottom"},
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, rangeslider_visible=False)
    fig.update_yaxes(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"])
    return fig


def _price_chart(frame: pd.DataFrame, stock: Stock) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=frame.index,
            open=frame["Open"],
            high=frame["High"],
            low=frame["Low"],
            close=frame["Close"],
            name=stock.symbol,
            increasing_line_color=COLORS["positive"],
            decreasing_line_color=COLORS["negative"],
        )
    )
    moving_average_colors = {"SMA_20": COLORS["accent"], "SMA_50": "#a78bfa", "SMA_200": COLORS["amber"]}
    for column, color in moving_average_colors.items():
        if column in frame:
            fig.add_trace(
                go.Scatter(
                    x=frame.index,
                    y=frame[column],
                    mode="lines",
                    name=column.replace("_", " "),
                    line={"color": color, "width": 1.5},
                )
            )
    fig.update_layout(
        title={"text": f"{stock.symbol} · NSE historical closing price (not live)", "y": 0.99, "yanchor": "top"},
        yaxis_title="Historical close (INR)",
    )
    return _plot_layout(fig, height=550)


def _indicator_chart(frame: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("RSI (14)", "MACD"),
    )
    fig.add_trace(
        go.Scatter(x=frame.index, y=frame["RSI_14"], name="RSI 14", line={"color": COLORS["accent"]}),
        row=1,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dot", line_color=COLORS["negative"], row=1, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color=COLORS["positive"], row=1, col=1)
    histogram_colors = [COLORS["positive"] if value >= 0 else COLORS["negative"] for value in frame["MACD_hist"].fillna(0)]
    fig.add_trace(
        go.Bar(x=frame.index, y=frame["MACD_hist"], name="MACD histogram", marker_color=histogram_colors),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=frame.index, y=frame["MACD"], name="MACD", line={"color": COLORS["accent"]}),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=frame.index, y=frame["MACD_signal"], name="Signal", line={"color": COLORS["amber"]}),
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=1, col=1)
    fig.update_yaxes(title_text="Value", row=2, col=1)
    fig.update_layout(title={"text": "Technical indicators", "y": 0.99, "yanchor": "top"})
    return _plot_layout(fig, height=560)


def _comparison_chart(normalized: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    palette = [COLORS["accent"], "#a78bfa", COLORS["amber"], "#fb7185", "#2dd4bf"]
    for index, column in enumerate(normalized.columns):
        fig.add_trace(
            go.Scatter(
                x=normalized.index,
                y=normalized[column],
                mode="lines",
                name=column,
                line={"color": palette[index % len(palette)], "width": 2},
            )
        )
    fig.add_hline(y=100, line_dash="dot", line_color=COLORS["muted"])
    fig.update_layout(
        title={"text": "Relative historical performance · first observation = 100", "y": 0.99, "yanchor": "top"},
        yaxis_title="Indexed historical close",
    )
    return _plot_layout(fig, height=480)


def _render_metrics(summary: dict) -> None:
    metrics = [
        ("Historical close · not live", _format_number(summary["Last close"], 2, " INR")),
        ("Daily return", _format_number(summary["Daily return %"], 2, "%")),
        ("Period return", _format_number(summary["Period return %"], 2, "%")),
        ("RSI (14)", _format_number(summary["RSI 14"], 2)),
        ("Volatility", _format_number(summary["Annualized volatility %"], 2, "%")),
    ]
    columns = st.columns(len(metrics))
    for column, (label, value) in zip(columns, metrics):
        column.metric(label, value)


def _render_watchlist() -> None:
    st.subheader("NSE watchlist")
    watchlist_frame = pd.DataFrame(
        [{"Symbol": stock.symbol, "Yahoo ticker": stock.ticker, "Sector": stock.sector} for stock in WATCHLIST]
    )
    st.dataframe(watchlist_frame, use_container_width=True, hide_index=True)
    st.caption("The watchlist is a research universe only. It does not rank or recommend securities.")


def _research_tickers(selected_stock: Stock, comparison_stocks: List[str]) -> List[str]:
    return [selected_stock.ticker] + [ticker for ticker in comparison_stocks[:4] if ticker != selected_stock.ticker]


def _render_ai_assistant(selected_stock: Stock, comparison_stocks: List[str], period: str) -> None:
    """Render the stock-aware chat and structured report workflow."""

    st.subheader("AI Research Assistant")
    engine = ResearchEngine()
    tickers = _research_tickers(selected_stock, comparison_stocks)
    st.caption(
        f"Context: {', '.join(WATCHLIST_BY_TICKER[ticker].symbol for ticker in tickers)} · "
        f"AI provider status: {engine.ai_client.status}"
    )
    if not engine.ai_client.available:
        st.warning(
            "AI Research Assistant is not configured. Set GEMINI_API_KEY in the terminal and restart Streamlit to enable chat and report generation."
        )
    st.info(
        "The assistant receives compact, retrieved facts and Python-calculated indicators. "
        "It does not receive the full historical dataset, and it cannot place trades."
    )

    if "research_chat" not in st.session_state:
        st.session_state["research_chat"] = []
    for message in st.session_state["research_chat"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a research question about the selected stock or comparison set")
    if question:
        st.session_state["research_chat"].append({"role": "user", "content": question})
        try:
            with st.spinner("Retrieving current context and generating research answer…"):
                response, bundle = engine.ask(question, tickers, period=period)
            answer = (
                f"{response.text}\n\n---\n"
                f"Source: {', '.join(bundle.sources)} · Last data timestamp(s): {bundle.latest_data_timestamp}"
            )
        except (AIProviderError, DataProviderError, ValueError) as exc:
            answer = f"Research assistant unavailable: {exc}"
        st.session_state["research_chat"].append({"role": "assistant", "content": answer})
        st.rerun()

    report_col, clear_col = st.columns([2, 1])
    with report_col:
        if st.button("Generate Research Report", type="primary", use_container_width=True):
            try:
                with st.spinner("Building verified context and generating report…"):
                    response, bundle = engine.generate_report(tickers, period=period)
                report_type = "comparison" if len(bundle.contexts) > 1 else "stock"
                title = " / ".join(context["symbol"] for context in bundle.contexts) + f" · {report_type.title()} report"
                report_id = save_report(
                    title=title,
                    report_type=report_type,
                    tickers=bundle.tickers,
                    content=response.text,
                    data_timestamp=bundle.latest_data_timestamp,
                    sources=bundle.sources,
                )
                st.session_state["latest_report"] = {
                    "id": report_id,
                    "title": title,
                    "content": response.text,
                    "data_timestamp": bundle.latest_data_timestamp,
                    "sources": bundle.sources,
                }
                st.success(f"Report generated and saved locally (report #{report_id}).")
            except (AIProviderError, DataProviderError, ValueError) as exc:
                st.error(f"Could not generate the report: {exc}")
    with clear_col:
        if st.button("Clear chat", use_container_width=True):
            st.session_state["research_chat"] = []
            st.rerun()

    latest_report = st.session_state.get("latest_report")
    if latest_report:
        st.divider()
        st.subheader(latest_report["title"])
        st.caption(
            f"Sources: {', '.join(latest_report['sources'])} · "
            f"Last data timestamp(s): {latest_report['data_timestamp']}"
        )
        st.markdown(latest_report["content"])


def _render_research_history(selected_stock: Stock, comparison_stocks: List[str], period: str) -> None:
    """Render SQLite-backed report history and previous/current comparison."""

    st.subheader("Research History")
    records = list_reports()
    if not records:
        st.info("No saved reports yet. Generate a report from the AI Research Assistant tab.")
        return

    labels = {
        record["id"]: f"#{record['id']} · {record['title']} · {format_timestamp(record['created_at_utc'])}"
        for record in records
    }
    selected_id = st.selectbox("Saved report", options=list(labels), format_func=lambda report_id: labels[report_id])
    record = get_report(int(selected_id))
    if record is None:
        st.warning("The selected report is no longer available.")
        return

    st.caption(
        f"Type: {record['report_type']} · Sources: {', '.join(record['sources']) or 'Unavailable'} · "
        f"Data timestamp(s): {record['data_timestamp'] or 'Unavailable'}"
    )
    st.markdown(record["content"])
    action_col, delete_col = st.columns([3, 1])
    with action_col:
        if st.button("Compare this report with current data", use_container_width=True):
            try:
                engine = ResearchEngine()
                with st.spinner("Comparing previous research with current retrieved data…"):
                    response, bundle = engine.compare_previous_report(
                        record["content"], _research_tickers(selected_stock, comparison_stocks), period=period
                    )
                st.session_state["history_comparison"] = {
                    "content": response.text,
                    "sources": bundle.sources,
                    "data_timestamp": bundle.latest_data_timestamp,
                }
            except (AIProviderError, DataProviderError, ValueError) as exc:
                st.error(f"Could not compare reports: {exc}")
    with delete_col:
        if st.button("Delete report", use_container_width=True):
            delete_report(int(selected_id))
            st.success("Report deleted.")
            st.rerun()

    comparison = st.session_state.get("history_comparison")
    if comparison:
        st.divider()
        st.subheader("Previous vs current analysis")
        st.caption(
            f"Sources: {', '.join(comparison['sources'])} · "
            f"Current data timestamp(s): {comparison['data_timestamp']}"
        )
        st.markdown(comparison["content"])


def run_dashboard() -> None:
    st.set_page_config(page_title="AI Quant Lab", page_icon="📈", layout="wide", initial_sidebar_state="expanded")
    _apply_theme()

    with st.sidebar:
        st.title("AI Quant Lab")
        st.caption("Phase 1 · NSE quantitative research")
        st.markdown(
            '<div class="provider-warning"><b>Research-only data</b><br>Yahoo Finance via yfinance can be delayed, incomplete, rate-limited, or revised. No trading is enabled.</div>',
            unsafe_allow_html=True,
        )
        st.divider()
        navigation = st.radio(
            "Navigate",
            options=[
                "Research dashboard",
                "Comparison",
                "AI Research Assistant",
                "Research History",
                "ML Prediction Engine",
                "ML Model Evaluation",
                "ML Performance Investigation",
                "Strategy Backtester",
                "Watchlist",
            ],
            index=0,
            key="main_navigation",
        )
        st.divider()
        stock_labels = [_stock_label(stock) for stock in WATCHLIST]
        selected_label = st.selectbox("Stock", options=stock_labels, index=0)
        selected_stock = WATCHLIST[stock_labels.index(selected_label)]
        period = st.selectbox("History", options=["6mo", "1y", "2y", "5y", "max"], index=2)
        comparison_stocks = st.multiselect(
            "Compare with",
            options=[stock.ticker for stock in WATCHLIST if stock.ticker != selected_stock.ticker],
            default=[stock.ticker for stock in WATCHLIST if stock.ticker != selected_stock.ticker][:2],
            format_func=lambda ticker: WATCHLIST_BY_TICKER[ticker].symbol,
        )
        if st.button("Refresh cached data", use_container_width=True):
            clear_history_cache()
            st.rerun()
        st.caption("Cache duration: 15 minutes. Refresh requests a new provider response.")

    st.title("AI Quant Lab")
    st.markdown("Historical market research for Indian equities · NSE symbols")

    try:
        raw_frame = get_history(selected_stock.ticker, period=period)
        frame = add_indicators(raw_frame)
    except (DataProviderError, ValueError) as exc:
        st.error(str(exc))
        st.info("Check your internet connection, confirm the selected symbol, or use Refresh cached data and try again.")
        _render_watchlist()
        return

    summary = compute_stock_summary(frame, selected_stock.ticker, selected_stock.symbol)
    _render_metrics(summary)
    st.caption(
        f"Data provider: {raw_frame.attrs.get('provider', 'Unknown')} · "
        f"Last market bar: {format_timestamp(raw_frame.attrs.get('last_data_timestamp'))} · "
        f"Retrieved: {format_timestamp(raw_frame.attrs.get('retrieved_at_utc'))} · "
        f"{summary['Observations']:,} daily observations · Prices are unadjusted"
    )

    if navigation == "Research dashboard":
        st.plotly_chart(_price_chart(frame, selected_stock), use_container_width=True, config={"displaylogo": False})
        st.plotly_chart(_indicator_chart(frame), use_container_width=True, config={"displaylogo": False})
        left, right = st.columns([1, 1])
        with left:
            st.subheader("Market research summary")
            st.write(f"**{selected_stock.symbol}** · {selected_stock.sector}")
            for note in research_notes(summary):
                st.write(f"• {note}")
        with right:
            st.subheader("Computed reference levels")
            reference = pd.DataFrame(
                {
                    "Measure": ["52-week high", "52-week low", "SMA 20", "SMA 50", "SMA 200", "MACD", "MACD signal"],
                    "Value": [summary["52-week high"], summary["52-week low"], summary["SMA 20"], summary["SMA 50"], summary["SMA 200"], summary["MACD"], summary["MACD signal"]],
                }
            )
            reference["Value"] = reference["Value"].map(lambda value: _format_number(value))
            st.dataframe(reference, use_container_width=True, hide_index=True)
        st.caption("Indicators and summaries are descriptive calculations from the retrieved history; they are not investment advice.")

    elif navigation == "Comparison":
        comparison_frames = [(selected_stock.symbol, raw_frame)]
        failed_tickers: List[str] = []
        for ticker in comparison_stocks[:4]:
            try:
                comparison_frames.append((WATCHLIST_BY_TICKER[ticker].symbol, get_history(ticker, period=period)))
            except DataProviderError:
                failed_tickers.append(ticker)
        normalized = normalize_for_comparison(comparison_frames)
        if normalized.empty:
            st.warning("No comparable history was available.")
        else:
            st.plotly_chart(_comparison_chart(normalized), use_container_width=True, config={"displaylogo": False})
            latest = normalized.ffill().iloc[-1].sort_values(ascending=False).rename("Indexed close").to_frame()
            st.dataframe(latest.style.format("{:.2f}"), use_container_width=True)
        if failed_tickers:
            st.warning(f"No data was available for: {', '.join(failed_tickers)}")
        st.caption("Comparison is normalized to each series' first available close within the selected period.")

    elif navigation == "AI Research Assistant":
        _render_ai_assistant(selected_stock, comparison_stocks, period)

    elif navigation == "Research History":
        _render_research_history(selected_stock, comparison_stocks, period)

    elif navigation == "ML Prediction Engine":
        render_ml_prediction_engine(selected_stock, period=period)

    elif navigation == "ML Model Evaluation":
        render_ml_model_evaluation()

    elif navigation == "ML Performance Investigation":
        render_ml_performance_investigation()

    elif navigation == "Strategy Backtester":
        render_strategy_backtester(selected_stock, period=period)

    elif navigation == "Watchlist":
        _render_watchlist()


if __name__ == "__main__":
    run_dashboard()
