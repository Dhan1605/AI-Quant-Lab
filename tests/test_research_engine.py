import numpy as np
import pandas as pd
import pytest

import app.research_engine as research_engine_module
from app.ai_provider import AIProviderError, AIResponse, GeminiClient, OllamaClient, build_ai_client
from app.research_engine import ResearchEngine


def make_prices(rows: int = 260) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=rows, freq="B")
    close = pd.Series(np.linspace(100, 180, rows) + np.sin(np.arange(rows)), index=index)
    frame = pd.DataFrame(
        {"Open": close - 1, "High": close + 2, "Low": close - 2, "Close": close, "Volume": 1000},
        index=index,
    )
    frame.attrs["provider"] = "Test market-data provider"
    frame.attrs["last_data_timestamp"] = index[-1].isoformat()
    frame.attrs["retrieved_at_utc"] = "2024-12-31T00:00:00+00:00"
    return frame


class FakeAIClient:
    status = "Fake AI"

    def __init__(self):
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return AIResponse("AI interpretation from supplied context.", "Fake AI", "test-model")


def patch_market_data(monkeypatch):
    monkeypatch.setattr(research_engine_module, "get_history", lambda ticker, period="2y": make_prices())
    monkeypatch.setattr(
        research_engine_module,
        "get_fundamentals",
        lambda ticker: {
            "available": True,
            "data": {"longName": "Test Industries", "marketCap": 1000000, "profitMargins": 0.1},
            "provider": "Test fundamentals provider",
            "retrieved_at_utc": "2024-12-31T00:00:00+00:00",
            "error": None,
        },
    )


def test_context_retrieval_is_compact_and_stock_aware(monkeypatch):
    patch_market_data(monkeypatch)
    engine = ResearchEngine(ai_client=FakeAIClient())

    bundle = engine.build_context(["RELIANCE.NS"])
    context = bundle.contexts[0]

    assert context["ticker"] == "RELIANCE.NS"
    assert context["company_name"] == "Test Industries"
    assert context["verified_provider_data"]["latest_available_historical_close_inr"] == pytest.approx(180.0 + np.sin(259))
    assert "RSI 14" in context["calculated_indicators"]
    assert "Close" not in context
    assert "sources" in context


def test_chat_and_report_use_real_context_and_fake_ai(monkeypatch):
    patch_market_data(monkeypatch)
    client = FakeAIClient()
    engine = ResearchEngine(ai_client=client)

    response, bundle = engine.ask("Explain the latest RSI reading.", ["RELIANCE.NS"])
    assert response.text.startswith("AI interpretation")
    assert bundle.tickers == ["RELIANCE.NS"]
    assert "Explain the latest RSI reading" in client.prompts[-1]
    assert "Test Industries" in client.prompts[-1]

    response, bundle = engine.generate_report(["RELIANCE.NS", "HDFCBANK.NS"])
    assert response.text.startswith("AI interpretation")
    assert len(bundle.contexts) == 2
    assert "Compare the supplied stocks" in client.prompts[-1]


def test_missing_ai_key_fails_with_actionable_message(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = GeminiClient(api_key="")
    with pytest.raises(AIProviderError, match="GEMINI_API_KEY"):
        client.generate("test")


def test_gemini_model_defaults_to_current_lite_model_and_normalizes_prefix(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert GeminiClient(api_key="test-key").model == "gemini-3.5-flash-lite"
    assert GeminiClient(api_key="test-key", model="models/gemini-3.5-flash-lite").model == "gemini-3.5-flash-lite"
    assert GeminiClient(api_key="test-key", model="gemini-2.5-flash").model == "gemini-3.5-flash-lite"


def test_ollama_client_uses_local_api(monkeypatch):
    class FakeResponse:
        status_code = 200
        text = ""

        @staticmethod
        def json():
            return {"message": {"content": "Local Ollama answer"}}

    captured = {}

    def fake_post(endpoint, **kwargs):
        captured["endpoint"] = endpoint
        captured["payload"] = kwargs["json"]
        return FakeResponse()

    monkeypatch.setattr("app.ai_provider.requests.post", fake_post)
    response = OllamaClient(model="test-model").generate("hello")
    assert response.text == "Local Ollama answer"
    assert captured["endpoint"] == "http://127.0.0.1:11434/api/chat"
    assert captured["payload"]["model"] == "test-model"
    assert captured["payload"]["think"] is False
    assert captured["payload"]["options"]["num_predict"] == 1200


def test_ollama_is_the_default_provider(monkeypatch):
    monkeypatch.delenv("AI_PROVIDER", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    client = build_ai_client()
    assert isinstance(client, OllamaClient)
    assert client.model == "qwen3.5:4b"


def test_context_rejects_stock_outside_watchlist(monkeypatch):
    patch_market_data(monkeypatch)
    with pytest.raises(ValueError, match="watchlist"):
        ResearchEngine(ai_client=FakeAIClient()).build_context(["UNKNOWN.NS"])
