"""Configurable LLM provider boundary for the research assistant."""

import os
from dataclasses import dataclass
from typing import Optional, Protocol, Union

import requests


class AIProviderError(RuntimeError):
    """A safe, user-facing error from the configured AI provider."""


@dataclass(frozen=True)
class AIResponse:
    text: str
    provider: str
    model: str


class AIClient(Protocol):
    """Common interface used by the research engine for any LLM provider."""

    available: bool
    status: str

    def generate(self, prompt: str) -> AIResponse:
        ...


class GeminiClient:
    """Minimal Gemini REST client with no API key exposed to Streamlit code."""

    provider_name = "Google Gemini"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: int = 45,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
        configured_model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        # The REST path already contains /models/; accept either a bare model
        # name or the full models/<name> form in the environment.
        self.model = configured_model.removeprefix("models/")
        # Avoid repeatedly failing when an earlier shell export still contains
        # the retired model shown by Gemini's 404 response.
        if self.model == "gemini-2.5-flash":
            self.model = "gemini-3.5-flash-lite"
        self.timeout_seconds = timeout_seconds

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    @property
    def status(self) -> str:
        if self.available:
            return f"{self.provider_name} · {self.model}"
        return "AI disabled · set GEMINI_API_KEY to enable"

    def generate(self, prompt: str) -> AIResponse:
        """Generate an answer or fail with a safe actionable error."""

        if not self.available:
            raise AIProviderError(
                "The AI Research Assistant is not configured. Set GEMINI_API_KEY in the environment and restart Streamlit."
            )
        if not prompt.strip():
            raise AIProviderError("The research prompt is empty.")

        endpoint = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 2200},
        }
        try:
            response = requests.post(
                endpoint,
                params={"key": self.api_key},
                json=payload,
                timeout=self.timeout_seconds,
            )
        except requests.RequestException as exc:
            raise AIProviderError(f"Gemini could not be reached: {exc}") from exc

        if response.status_code >= 400:
            detail = response.text[:500].replace("\n", " ")
            raise AIProviderError(f"Gemini returned HTTP {response.status_code}: {detail}")

        try:
            body = response.json()
            text = body["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise AIProviderError("Gemini returned a response without usable text.") from exc
        if not text:
            raise AIProviderError("Gemini returned an empty answer.")
        return AIResponse(text=text, provider=self.provider_name, model=self.model)


class OllamaClient:
    """Local Ollama client using Ollama's localhost HTTP API."""

    provider_name = "Ollama (local)"

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_seconds: int = 120,
    ) -> None:
        self.model = (model or os.getenv("OLLAMA_MODEL", "qwen3.5:4b")).strip()
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_tokens = int(os.getenv("OLLAMA_NUM_PREDICT", "1200"))

    @property
    def available(self) -> bool:
        # Ollama needs no API key. Connectivity is checked when a request is made.
        return True

    @property
    def status(self) -> str:
        return f"{self.provider_name} · {self.model}"

    def generate(self, prompt: str) -> AIResponse:
        if not prompt.strip():
            raise AIProviderError("The research prompt is empty.")
        endpoint = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.2, "num_predict": self.max_tokens},
        }
        try:
            response = requests.post(endpoint, json=payload, timeout=self.timeout_seconds)
        except requests.RequestException as exc:
            raise AIProviderError(
                "Ollama is not reachable. Start it with `ollama serve`, then confirm the model exists with `ollama list`."
            ) from exc

        if response.status_code >= 400:
            detail = response.text[:500].replace("\n", " ")
            raise AIProviderError(
                f"Ollama returned HTTP {response.status_code}: {detail}. "
                f"Check the model with `ollama list` or run `ollama pull {self.model}`."
            )
        try:
            body = response.json()
            text = body["message"]["content"].strip()
        except (KeyError, TypeError, ValueError) as exc:
            raise AIProviderError("Ollama returned a response without usable text.") from exc
        if not text:
            raise AIProviderError("Ollama returned an empty answer.")
        return AIResponse(text=text, provider=self.provider_name, model=self.model)


def build_ai_client() -> Union[GeminiClient, OllamaClient]:
    """Construct the configured client; Ollama is the local default."""

    provider = os.getenv("AI_PROVIDER", "ollama").strip().lower()
    if provider == "gemini":
        return GeminiClient()
    if provider == "ollama":
        return OllamaClient()
    raise AIProviderError(
        f"Unknown AI_PROVIDER={provider!r}. Use AI_PROVIDER=ollama or AI_PROVIDER=gemini."
    )
