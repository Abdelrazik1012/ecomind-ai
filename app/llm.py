"""LLM integration through an OpenAI-compatible chat-completions endpoint.

The module is deliberately independent from FastAPI, Streamlit and the agent: it
takes a question plus retrieved context, returns text. That makes it easy to
swap providers (OpenAI, Azure-style gateways, Groq, Ollama, LM Studio, ...) by
changing ``OPENAI_BASE_URL`` and ``OPENAI_MODEL`` only.

No key is ever hard-coded: it is read from the environment by ``Settings``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import httpx

from .calculator import FootprintBreakdown
from .config import Settings
from .rag import RetrievedChunk, build_context_block

#: The persona and the grounding rules given to the model on every call.
SYSTEM_PROMPT = """You are EcoMind AI, a careful sustainability assistant.

Rules you must follow:
1. Ground every factual claim in the numbered context excerpts you are given.
   Cite them inline as [1], [2] and so on. Never invent a source.
2. If the context does not cover part of the question, say so plainly and then
   answer from general knowledge, clearly labelled "General knowledge (not from
   the knowledge base)".
3. The carbon footprint figures are computed by a deterministic calculator, not
   by you. Use them exactly as given. Never recalculate or round them differently.
4. Distinguish estimates from verified facts. Emission factors in this project
   are illustrative averages, so describe footprint numbers as estimates.
5. Give practical, budget-conscious advice. Prefer free actions first, then low
   cost, then investments, and say which is which.
6. Be concise and concrete: short paragraphs or a short bulleted list, no more
   than about 200 words, and always end with the single most useful next step.
7. If the user asks something unrelated to sustainability, say briefly that it
   is outside your scope and offer what you can help with.
"""


class LLMError(RuntimeError):
    """Raised when the model cannot be reached or returns an unusable response."""


@dataclass
class LLMResponse:
    """What the model returned, plus the bookkeeping the UI likes to show."""

    text: str
    model: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLMService:
    """Minimal, explicit client for ``POST {base_url}/chat/completions``."""

    def __init__(
        self,
        settings: Settings,
        client: httpx.Client | None = None,
    ) -> None:
        self._settings = settings
        self._client = client

    # -- capability ---------------------------------------------------------
    @property
    def available(self) -> bool:
        """True only when an API key is configured."""
        return self._settings.llm_enabled

    @property
    def model_name(self) -> str:
        return self._settings.openai_model

    # -- prompt building ----------------------------------------------------
    def compose_messages(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        footprint: FootprintBreakdown | None = None,
    ) -> list[dict[str, str]]:
        """Build the chat messages sent to the model.

        Kept public and pure so tests can assert on the prompt without a network
        call, and so the retrieved context is visible in logs during a demo.
        """
        parts: list[str] = []

        if chunks:
            parts.append("Knowledge base excerpts:\n\n" + build_context_block(chunks))
        else:
            parts.append(
                "Knowledge base excerpts: none matched this question. Say that "
                "the knowledge base did not cover it, then answer from general "
                "knowledge."
            )

        if footprint is not None:
            parts.append(
                "Calculated footprint (deterministic, use these numbers as given):\n"
                f"- Electricity: {footprint.electricity_kg:.2f} kg CO2e "
                f"from {footprint.electricity_kwh:.1f} kWh\n"
                f"- Transport: {footprint.transport_kg:.2f} kg CO2e "
                f"from {footprint.car_km:.1f} km by car\n"
                f"- Waste: {footprint.waste_co2e_kg:.2f} kg CO2e "
                f"from {footprint.waste_kg:.1f} kg of waste\n"
                f"- Total: {footprint.total_kg:.2f} kg CO2e per month "
                f"(about {footprint.annual_total_kg:.0f} kg per year)\n"
                f"- Largest category: {footprint.highest_category}"
            )

        parts.append(f"User question:\n{question.strip()}")
        parts.append(
            "Write the answer for the user. Cite excerpts as [n], use the footprint "
            "numbers exactly as given, and mark anything that is an estimate."
        )

        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(parts)},
        ]

    # -- generation ---------------------------------------------------------
    def generate(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        footprint: FootprintBreakdown | None = None,
    ) -> LLMResponse:
        """Call the model and return its answer.

        Raises:
            LLMError: when credentials are missing, the request times out, the
                endpoint returns an error status or the payload is unexpected.
        """
        if not self.available:
            raise LLMError(
                "No LLM credentials configured. Set OPENAI_API_KEY to enable "
                "generation; EcoMind AI stays usable in Demo Mode without it."
            )

        messages = self.compose_messages(question, chunks, footprint)
        payload: dict[str, Any] = {
            "model": self._settings.openai_model,
            "messages": messages,
            "temperature": self._settings.llm_temperature,
            "max_tokens": self._settings.llm_max_tokens,
        }

        started = time.perf_counter()
        data = self._post(payload)
        latency_ms = (time.perf_counter() - started) * 1000

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(
                "The LLM endpoint returned a response without a message. "
                "Check OPENAI_BASE_URL and OPENAI_MODEL."
            ) from exc

        if not isinstance(content, str) or not content.strip():
            raise LLMError("The LLM returned an empty answer.")

        usage = data.get("usage") or {}
        return LLMResponse(
            text=content.strip(),
            model=str(data.get("model") or self._settings.openai_model),
            latency_ms=round(latency_ms, 1),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )

    # -- transport ----------------------------------------------------------
    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self._settings.openai_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._settings.openai_api_key}",
            "Content-Type": "application/json",
        }

        client = self._client or httpx.Client(
            timeout=self._settings.llm_timeout_seconds
        )
        owns_client = self._client is None
        try:
            response = client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise LLMError(
                f"The LLM request timed out after "
                f"{self._settings.llm_timeout_seconds:.0f}s. Try again, or raise "
                "OPENAI_TIMEOUT_SECONDS."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Could not reach the LLM endpoint at {url}: {exc}") from exc
        finally:
            if owns_client:
                client.close()

        if response.status_code >= 400:
            # Include a short reason, never the key or the whole request.
            detail = _short_error_body(response)
            raise LLMError(
                f"The LLM endpoint returned HTTP {response.status_code}: {detail}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError("The LLM endpoint returned a non-JSON response.") from exc

        if not isinstance(data, dict):
            raise LLMError("The LLM endpoint returned an unexpected payload.")
        return data


def _short_error_body(response: httpx.Response, limit: int = 300) -> str:
    """Pull a readable message out of an error response without leaking headers."""
    try:
        payload = response.json()
    except ValueError:
        text = response.text or ""
        return text.strip()[:limit] or "no details provided"
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])[:limit]
        if isinstance(error, str):
            return error[:limit]
        if payload.get("message"):
            return str(payload["message"])[:limit]
    return str(payload)[:limit]
