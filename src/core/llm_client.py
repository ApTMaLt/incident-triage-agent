"""Vendor-neutral OpenAI-compatible HTTP client supporting Ollama, llama.cpp, vLLM, and SGLang."""

import logging
import threading
from typing import Any

import httpx

from src.core.config import settings

logger = logging.getLogger(__name__)


class OpenAICompatibleLLMClient:
    """Thin httpx client speaking /v1/chat/completions and /v1/models with connection pooling."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        temperature: float | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = (base_url if base_url is not None else settings.effective_llm_base_url).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.llm_api_key
        self.timeout = timeout if timeout is not None else settings.ollama_timeout_seconds
        self.temperature = temperature if temperature is not None else settings.llm_temperature
        self._transport = transport
        self._client_lock = threading.Lock()
        self._client: httpx.Client | None = None

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key.strip():
            headers["Authorization"] = f"Bearer {self.api_key.strip()}"
        return headers

    def _get_client(self) -> httpx.Client:
        with self._client_lock:
            if self._client is None or self._client.is_closed:
                self._client = httpx.Client(timeout=self.timeout, transport=self._transport)
            return self._client

    def close(self) -> None:
        """Close the pooled httpx.Client instance if open."""
        with self._client_lock:
            if self._client is not None and not self._client.is_closed:
                self._client.close()
            self._client = None

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        format: dict[str, Any] | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Call POST {base_url}/chat/completions and return normalized {'message': ...} dict."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
        }
        if tools:
            payload["tools"] = tools
        if format:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "IncidentReport",
                    "schema": format,
                },
            }

        url = f"{self.base_url}/chat/completions"
        try:
            client = self._get_client()
            response = client.post(url, json=payload, headers=self._headers())
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException as exc:
            raise TimeoutError(f"LLM request timed out after {self.timeout}s") from exc
        except httpx.HTTPStatusError as exc:
            body_preview = exc.response.text.strip().replace("\n", " ")[:240]
            raise RuntimeError(
                f"LLM HTTP {exc.response.status_code}: {body_preview or exc.response.reason_phrase}"
            ) from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"LLM HTTP error: {exc.__class__.__name__}") from exc

        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict) or "message" not in choices[0]:
            raise ValueError("LLM response missing choices[0].message")
        return {"message": choices[0]["message"], "usage": self._normalize_usage(data.get("usage"))}

    @staticmethod
    def _normalize_usage(raw_usage: Any) -> dict[str, int]:
        """Normalize OpenAI-compatible usage; servers that omit it yield zero counts."""
        if not isinstance(raw_usage, dict):
            return {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "reasoning_tokens": 0,
                "text_tokens": 0,
            }

        def _as_int(value: Any) -> int:
            try:
                return max(0, int(value))
            except (TypeError, ValueError):
                return 0

        prompt_tokens = _as_int(raw_usage.get("prompt_tokens"))
        completion_tokens = _as_int(raw_usage.get("completion_tokens"))
        total_tokens = _as_int(raw_usage.get("total_tokens"))
        if total_tokens == 0:
            total_tokens = prompt_tokens + completion_tokens
        details = raw_usage.get("completion_tokens_details")
        if isinstance(details, dict):
            reasoning_tokens = _as_int(details.get("reasoning_tokens"))
            text_tokens = _as_int(details.get("text_tokens"))
        else:
            reasoning_tokens = 0
            text_tokens = 0
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "reasoning_tokens": reasoning_tokens,
            "text_tokens": text_tokens,
        }

    def check_health(self, model_name: str | None = None) -> tuple[bool, bool, str | None]:
        """Query GET {base_url}/models to verify server reachability and model availability."""
        target = model_name or settings.effective_llm_model
        url = f"{self.base_url}/models"
        try:
            client = self._get_client()
            response = client.get(url, headers=self._headers())
            response.raise_for_status()
            data = response.json()
            entries = data.get("data") or []
            model_ids = [
                str(entry.get("id") or entry.get("name") or "")
                for entry in entries
                if isinstance(entry, dict)
            ]
            target_lower = target.lower()
            has_tag = ":" in target
            model_found = any(
                model_id.lower() == target_lower
                or (not has_tag and model_id.split(":", 1)[0].lower() == target_lower)
                for model_id in model_ids
            )
            return True, model_found, None
        except (httpx.HTTPError, ValueError, KeyError, OSError) as exc:
            logger.error("LLM health check error on %s: %s", url, exc)
            return False, False, str(exc)
