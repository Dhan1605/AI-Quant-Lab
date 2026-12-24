"""Stock-aware research orchestration, separate from the Streamlit UI."""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

from app.ai_provider import AIClient, AIProviderError, AIResponse, build_ai_client
from app.analysis import compute_stock_summary
from app.config import WATCHLIST_BY_TICKER
from app.data_provider import get_fundamentals, get_history
from app.indicators import add_indicators
from app.prompts import (
    build_chat_prompt,
    build_comparison_prompt,
    build_history_comparison_prompt,
    build_report_prompt,
)


@dataclass
class ResearchBundle:
    contexts: List[Dict]

    @property
    def tickers(self) -> List[str]:
        return [context["ticker"] for context in self.contexts]

    @property
    def latest_data_timestamp(self) -> str:
        return ", ".join(
            str(context.get("data_timestamps", {}).get("last_data_timestamp", "Unavailable"))
            for context in self.contexts
        )

    @property
    def sources(self) -> List[str]:
        return sorted({str(source) for context in self.contexts for source in context.get("sources", [])})


class ResearchEngine:
    """Build verified context first, then optionally ask an LLM to interpret it."""

    def __init__(self, ai_client: Optional[AIClient] = None) -> None:
        self.ai_client = ai_client or build_ai_client()

    def build_context(self, tickers: Iterable[str], period: str = "2y") -> ResearchBundle:
        contexts: List[Dict] = []
        seen = set()
        for ticker in tickers:
            clean_ticker = ticker.strip().upper()
            if not clean_ticker or clean_ticker in seen:
                continue
            seen.add(clean_ticker)
            stock = WATCHLIST_BY_TICKER.get(clean_ticker)
            if stock is None:
                raise ValueError(f"{clean_ticker} is not in the configured research watchlist.")
            frame = add_indicators(get_history(clean_ticker, period=period))
            fundamentals_result = get_fundamentals(clean_ticker)
            fundamentals = fundamentals_result.get("data", {})
            company_name = fundamentals.get("longName") or stock.symbol
            summary = compute_stock_summary(frame, clean_ticker, company_name)
            contexts.append(
                {
                    "ticker": clean_ticker,
                    "symbol": stock.symbol,
                    "company_name": company_name,
                    "sector": stock.sector,
                    "verified_provider_data": {
                        "latest_available_historical_close_inr": summary["Last close"],
                        "latest_volume": summary["Latest volume"],
                        "company_fundamentals": fundamentals,
                    },
                    "calculated_indicators": {
                        key: value
                        for key, value in summary.items()
                        if key
                        in {
                            "Daily return %",
                            "Period return %",
                            "5-day return %",
                            "20-day return %",
                            "Annualized volatility %",
                            "52-week high",
                            "52-week low",
                            "SMA 20",
                            "SMA 50",
                            "SMA 200",
                            "Close vs SMA 20 %",
                            "Close vs SMA 50 %",
                            "Close vs SMA 200 %",
                            "RSI 14",
                            "MACD",
                            "MACD signal",
                            "Volume ratio vs 20-day average",
                            "Trend",
                            "Momentum",
                        }
                    },
                    "data_timestamps": {
                        "last_data_timestamp": frame.attrs.get("last_data_timestamp"),
                        "retrieved_at_utc": frame.attrs.get("retrieved_at_utc"),
                        "fundamentals_retrieved_at_utc": fundamentals_result.get("retrieved_at_utc"),
                    },
                    "sources": [
                        str(frame.attrs.get("provider", "Yahoo Finance via yfinance")),
                        str(fundamentals_result.get("provider", "Yahoo Finance via yfinance")),
                    ],
                    "unavailable_information": [fundamentals_result.get("error")] if fundamentals_result.get("error") else [],
                }
            )
        if not contexts:
            raise ValueError("At least one watchlist stock is required.")
        return ResearchBundle(contexts=contexts)

    def _generate(self, prompt: str) -> AIResponse:
        try:
            return self.ai_client.generate(prompt)
        except AIProviderError:
            raise
        except Exception as exc:
            raise AIProviderError(f"The AI provider failed safely: {exc}") from exc

    def ask(self, question: str, tickers: Iterable[str], period: str = "2y") -> tuple:
        bundle = self.build_context(tickers, period=period)
        response = self._generate(build_chat_prompt(question, bundle.contexts))
        return response, bundle

    def generate_report(self, tickers: Iterable[str], period: str = "2y") -> tuple:
        bundle = self.build_context(tickers, period=period)
        prompt = build_comparison_prompt(bundle.contexts) if len(bundle.contexts) > 1 else build_report_prompt(bundle.contexts)
        response = self._generate(prompt)
        return response, bundle

    def compare_previous_report(self, previous_report: str, tickers: Iterable[str], period: str = "2y") -> tuple:
        bundle = self.build_context(tickers, period=period)
        response = self._generate(build_history_comparison_prompt(previous_report, bundle.contexts))
        return response, bundle
