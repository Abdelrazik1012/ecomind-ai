"""Tests for the OpenAI-compatible LLM client.

No network access: ``httpx.MockTransport`` returns canned responses, so the tests
can assert on the outgoing payload and on every error path.
"""

from __future__ import annotations

import dataclasses
import json

import httpx
import pytest

from app.calculator import calculate_footprint
from app.config import Settings
from app.llm import LLMError, LLMService
from app.rag import RetrievedChunk, Chunk


def make_settings(**overrides) -> Settings:
    base = dataclasses.replace(
        Settings.from_env(),
        openai_api_key="test-key",
        openai_base_url="https://example.invalid/v1",
        openai_model="test-model",
        llm_timeout_seconds=5.0,
    )
    return dataclasses.replace(base, **overrides)


def make_chunk(text: str = "Set the air conditioner to 25-26 C.") -> RetrievedChunk:
    chunk = Chunk(
        chunk_id="energy.md::1::0",
        document="energy.md",
        heading="Air conditioning",
        text=text,
        word_count=len(text.split()),
    )
    return RetrievedChunk(chunk=chunk, score=0.42, cosine=0.5)


def service_with(handler, **overrides) -> LLMService:
    client = httpx.Client(transport=httpx.MockTransport(handler), timeout=5.0)
    return LLMService(make_settings(**overrides), client=client)


def ok_handler(payload=None):
    def handler(request: httpx.Request) -> httpx.Response:
        body = payload or {
            "model": "test-model",
            "choices": [{"message": {"role": "assistant", "content": "Use LEDs [1]."}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 12},
        }
        return httpx.Response(200, json=body)

    return handler


# ---------------------------------------------------------------------------
# Capability and prompt construction
# ---------------------------------------------------------------------------
def test_service_is_unavailable_without_a_key():
    settings = dataclasses.replace(Settings.from_env(), openai_api_key=None)
    service = LLMService(settings)
    assert service.available is False
    with pytest.raises(LLMError, match="No LLM credentials"):
        service.generate("hello", [])


def test_compose_messages_includes_context_and_footprint():
    service = LLMService(make_settings())
    footprint = calculate_footprint(electricity_kwh=100, car_km=10, waste_kg=5)

    messages = service.compose_messages("How can I cut energy?", [make_chunk()], footprint)

    assert messages[0]["role"] == "system"
    assert "EcoMind AI" in messages[0]["content"]
    assert "never recalculate" in messages[0]["content"].lower()

    user = messages[1]["content"]
    assert "energy.md" in user
    assert "Air conditioning" in user
    assert "45.00 kg CO2e" in user  # the calculator's number, quoted verbatim
    assert "How can I cut energy?" in user


def test_compose_messages_says_so_when_nothing_was_retrieved():
    service = LLMService(make_settings())
    messages = service.compose_messages("unrelated question", [])
    assert "none matched this question" in messages[1]["content"]


# ---------------------------------------------------------------------------
# Successful calls
# ---------------------------------------------------------------------------
def test_generate_parses_the_response():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        return ok_handler()(request)

    service = service_with(handler)
    response = service.generate("How can I cut energy?", [make_chunk()])

    assert response.text == "Use LEDs [1]."
    assert response.model == "test-model"
    assert response.prompt_tokens == 100
    assert response.completion_tokens == 12
    assert captured["url"] == "https://example.invalid/v1/chat/completions"
    assert captured["headers"]["authorization"] == "Bearer test-key"
    assert captured["body"]["model"] == "test-model"
    assert captured["body"]["messages"][0]["role"] == "system"
    assert captured["body"]["temperature"] == pytest.approx(0.2)


def test_base_url_trailing_slash_is_handled():
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://example.invalid/v1/chat/completions"
        return ok_handler()(request)

    service = service_with(handler, openai_base_url="https://example.invalid/v1/")
    assert service.generate("hi", []).text


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------
def test_http_error_is_reported_without_leaking_the_key():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401, json={"error": {"message": "Incorrect API key provided"}}
        )

    service = service_with(handler)
    with pytest.raises(LLMError) as error:
        service.generate("hi", [])

    message = str(error.value)
    assert "401" in message
    assert "Incorrect API key" in message
    assert "test-key" not in message


def test_timeout_is_reported():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    service = service_with(handler)
    with pytest.raises(LLMError, match="timed out"):
        service.generate("hi", [])


def test_connection_error_is_reported():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    service = service_with(handler)
    with pytest.raises(LLMError, match="Could not reach"):
        service.generate("hi", [])


def test_missing_message_is_reported():
    service = service_with(lambda request: httpx.Response(200, json={"choices": []}))
    with pytest.raises(LLMError, match="without a message"):
        service.generate("hi", [])


def test_empty_answer_is_reported():
    service = service_with(
        lambda request: httpx.Response(
            200, json={"choices": [{"message": {"content": "   "}}]}
        )
    )
    with pytest.raises(LLMError, match="empty answer"):
        service.generate("hi", [])


def test_non_json_response_is_reported():
    service = service_with(
        lambda request: httpx.Response(200, text="<html>gateway</html>")
    )
    with pytest.raises(LLMError, match="non-JSON"):
        service.generate("hi", [])
