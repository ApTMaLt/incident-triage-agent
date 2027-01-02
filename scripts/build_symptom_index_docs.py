"""Build symptom-only JSONL runbook documents for retrieval indexing without mutating source .md files.

Extracts Title, Error signature, Symptoms, and Root Cause sections while excluding ``## Remediation``
and fenced shell/SQL recovery blocks that inflate cross-runbook similarity.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rag.symptom_text import extract_symptom_only_text  # noqa: E402, F401

DEFAULT_RUNBOOKS_DIR = REPO_ROOT / "data" / "runbooks"
DEFAULT_OUT = REPO_ROOT / "data" / "jev_models" / "symptom_index_docs.jsonl"


def build_symptom_index_docs(runbooks_dir: Path, out_path: Path, *, max_chars: int = 1600) -> list[dict[str, Any]]:
    """Convert all Markdown runbooks under ``runbooks_dir`` into symptom-only JSONL records."""
    docs: list[dict[str, Any]] = []
    for path in sorted(runbooks_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8", errors="replace")
        symptom_text, used_fallback = extract_symptom_only_text(raw, max_chars=max_chars)
        docs.append(
            {
                "source_file": path.name,
                "index_text": symptom_text,
                "used_fallback": used_fallback,
                "char_count": len(symptom_text),
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in docs:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return docs


def main() -> int:
    parser = argparse.ArgumentParser(description="Build symptom-only retrieval index JSONL from runbooks.")
    parser.add_argument("--runbooks-dir", type=Path, default=DEFAULT_RUNBOOKS_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-chars", type=int, default=1600)
    args = parser.parse_args()

    docs = build_symptom_index_docs(args.runbooks_dir, args.out, max_chars=args.max_chars)
    fallbacks = sum(1 for d in docs if d["used_fallback"])
    print(f"Wrote {len(docs)} symptom-only docs -> {args.out} (fallbacks={fallbacks})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
