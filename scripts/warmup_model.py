"""Model warmup script to preload target LLM weights into GPU VRAM."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import settings
from src.core.ollama_client import get_ollama_client


def warmup_ollama_model() -> None:
    """Preload model into GPU VRAM with configured keep_alive."""
    print("[*] Отправляю запрос в Ollama для загрузки модели qwen2.5-coder:7b в VRAM...")
    client = get_ollama_client()
    try:
        resp = client.chat(
            model=settings.ollama_model,
            messages=[{"role": "user", "content": "ping"}],
            keep_alive="30m",
        )
        msg = resp.message.content if hasattr(resp, "message") else "OK"
        print(f"[+] Модель '{settings.ollama_model}' успешно прогрета в VRAM! Ответ: {msg}")
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"[-] Ошибка прогрева модели: {exc}")


if __name__ == "__main__":
    warmup_ollama_model()
