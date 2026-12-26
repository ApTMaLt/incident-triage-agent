"""Compatibility provider delegating LLM inference and health checks to OpenAICompatibleLLMClient."""

from src.core.config import settings
from src.core.llm_client import OpenAICompatibleLLMClient


class OllamaClientProvider:
    """Manages shared OpenAI-compatible LLM client instances keyed by base URL."""

    def __init__(self, default_host: str | None = None, timeout: float | None = None):
        self.default_host = default_host or settings.effective_llm_base_url
        self.timeout = timeout if timeout is not None else settings.ollama_timeout_seconds
        self._clients: dict[str, OpenAICompatibleLLMClient] = {}

    @staticmethod
    def _normalize_base_url(host: str) -> str:
        cleaned = host.strip().rstrip("/")
        return cleaned if cleaned.endswith("/v1") else f"{cleaned}/v1"

    def get_client(self, host: str | None = None) -> OpenAICompatibleLLMClient:
        """Return shared OpenAI-compatible client for the given host or base URL."""
        target_url = self._normalize_base_url(host or self.default_host)
        if target_url not in self._clients:
            self._clients[target_url] = OpenAICompatibleLLMClient(
                base_url=target_url,
                timeout=self.timeout,
            )
        return self._clients[target_url]

    def check_health(self, model_name: str | None = None) -> tuple[bool, bool, str | None]:
        """Verify LLM endpoint connectivity and target model availability via /v1/models."""
        target_model = model_name or settings.effective_llm_model
        return self.get_client().check_health(model_name=target_model)


ollama_provider = OllamaClientProvider()
get_ollama_client = ollama_provider.get_client
get_llm_client = ollama_provider.get_client
