"""Reset ChromaDB and remove dynamically added Keycloak runbook(s)."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.index_runbooks import index_all_runbooks
from src.core.config import settings

DEFAULT_DEMO_PATTERNS = ("*keycloak*.md",)


def reset_knowledge_base(patterns: tuple[str, ...] = DEFAULT_DEMO_PATTERNS) -> None:
    """Remove demo runbook files from data/runbooks/ and cleanly rebuild ChromaDB."""
    runbooks_dir = settings.runbooks_dir
    removed: list[str] = []

    if runbooks_dir.exists():
        for pattern in patterns:
            for file_path in runbooks_dir.glob(pattern):
                file_path.unlink(missing_ok=True)
                removed.append(file_path.name)

    if removed:
        print(f"[*] Удалены добавленные регламенты: {', '.join(removed)}")
    else:
        print("[*] Дополнительных регламентов Keycloak не найдено.")

    print("[*] Очистка ChromaDB и переиндексация базовых регламентов...")
    index_all_runbooks(clean=True)


if __name__ == "__main__":
    reset_knowledge_base()
