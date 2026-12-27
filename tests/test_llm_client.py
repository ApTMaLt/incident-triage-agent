"""Unit tests for OpenAICompatibleLLMClient using httpx.MockTransport."""

import json

import httpx
import pytest

from src.core.config import Settings
from src.core.llm_client import OpenAICompatibleLLMClient


def test_settings_llm_defaults_fallback_to_ollama():
    """When LLM_BASE_URL and LLM_MODEL are unset, fall back to OLLAMA_HOST/v1 and OLLAMA_MODEL."""
    cfg = Settings(
        llm_base_url="",
        llm_model="",
        llm_api_key="super-secret-llm-key",
        ollama_host="http://127.0.0.1:11434",
        ollama_model="qwen2.5-coder:7b",
    )
    assert cfg.effective_llm_base_url == "http://127.0.0.1:11434/v1"
    assert cfg.effective_llm_model == "qwen2.5-coder:7b"
    assert "super-secret-llm-key" not in repr(cfg)


def test_chat_sends_openai_payload_with_tools_schema_and_auth():
    """chat() maps format -> response_format json_schema, forwards tools and Bearer header."""
    captured: dict[str, object] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"service_name": "postgresql"}',
                        }
                    }
                ]
            },
        )

    client = OpenAICompatibleLLMClient(
        base_url="http://127.0.0.1:8080/v1",
        api_key="my-llm-token",
        transport=httpx.MockTransport(_handler),
    )
    result = client.chat(
        model="qwen2.5-coder-7b",
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "search_knowledge_base"}}],
        format={"type": "object", "properties": {"service_name": {"type": "string"}}},
    )

    assert captured["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert captured["auth"] == "Bearer my-llm-token"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["model"] == "qwen2.5-coder-7b"
    assert body["response_format"]["type"] == "json_schema"
    assert body["tools"][0]["function"]["name"] == "search_knowledge_base"
    assert result["message"]["content"] == '{"service_name": "postgresql"}'


def test_check_health_models_endpoint_and_unreachable_server():
    """check_health() handles /v1/models 200 responses and connection errors cleanly."""

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://127.0.0.1:8080/v1/models"
        return httpx.Response(200, json={"data": [{"id": "qwen2.5-coder:7b"}]})

    ok_client = OpenAICompatibleLLMClient(
        base_url="http://127.0.0.1:8080/v1",
        transport=httpx.MockTransport(_ok_handler),
    )
    assert ok_client.check_health("qwen2.5-coder:7b") == (True, True, None)

    def _fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    fail_client = OpenAICompatibleLLMClient(
        base_url="http://127.0.0.1:8080/v1",
        transport=httpx.MockTransport(_fail_handler),
    )
    reachable, found, err = fail_client.check_health("qwen2.5-coder:7b")
    assert reachable is False
    assert found is False
    assert err


def test_chat_raises_timeout_error_on_httpx_timeout():
    """httpx timeout maps cleanly to TimeoutError for AgentOrchestrator handling."""

    def _timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    client = OpenAICompatibleLLMClient(
        base_url="http://127.0.0.1:8080/v1",
        transport=httpx.MockTransport(_timeout_handler),
    )
    with pytest.raises(TimeoutError):
        client.chat(model="qwen2.5-coder:7b", messages=[{"role": "user", "content": "hi"}])


def test_chat_surfaces_http_status_and_check_health_avoids_substring_match():
    """HTTP error preserves status code/body preview and check_health does not match partial prefixes."""

    def _error_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="model not found on server")

    err_client = OpenAICompatibleLLMClient(
        base_url="http://127.0.0.1:8080/v1",
        transport=httpx.MockTransport(_error_handler),
    )
    with pytest.raises(RuntimeError, match="404.*model not found"):
        err_client.chat(model="missing", messages=[{"role": "user", "content": "hi"}])

    models_client = OpenAICompatibleLLMClient(
        base_url="http://127.0.0.1:8080/v1",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, json={"data": [{"id": "qwen2.5-coder:7b"}]})
        ),
    )
    assert models_client.check_health("qwen") == (True, False, None)
    assert models_client.check_health("qwen2.5-coder") == (True, True, None)
