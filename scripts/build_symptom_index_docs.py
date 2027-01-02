"""Build symptom-only JSONL runbook documents for retrieval indexing without mutating source .md files.

Extracts Title, Error signature, Symptoms, and Root Cause sections while excluding ``## Remediation``
and fenced shell/SQL recovery blocks that inflate cross-runbook similarity.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNBOOKS_DIR = REPO_ROOT / "data" / "runbooks"
DEFAULT_OUT = REPO_ROOT / "data" / "jev_models" / "symptom_index_docs.jsonl"

_SECTION_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
_KEEP_SECTION_KEYWORDS = ("symptom", "симптом", "error", "ошиб", "root cause", "причин", "signature", "сигнатур")
_DROP_SECTION_KEYWORDS = ("remediation", "восстановлен", "fix", "resolution", "mitigation", "rollback", "откат")
_FENCED_BLOCK_RE = re.compile(r"```(?:bash|sh|shell|console|kubectl|sql)?\s*\n.*?```", re.DOTALL | re.IGNORECASE)


def extract_symptom_only_text(markdown: str, *, max_chars: int = 1600) -> tuple[str, bool]:
    """Extract Title + Error signature + Symptoms + Root Cause text (dropping Remediation blocks).

    Returns ``(symptom_text, used_fallback)``.
    """
    lines = markdown.splitlines()
    title_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and not stripped.startswith("## "):
            title_lines.append(stripped)
        elif re.match(r"^-\s*Error signature:", stripped, re.IGNORECASE):
            title_lines.append(stripped)

    matches = list(_SECTION_RE.finditer(markdown))
    kept_blocks: list[str] = []
    for idx, match in enumerate(matches):
        heading = match.group(1).strip()
        heading_low = heading.lower()
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(markdown)
        section_text = markdown[start:end].strip()
        if any(tok in heading_low for tok in _DROP_SECTION_KEYWORDS):
            continue
        if any(tok in heading_low for tok in _KEEP_SECTION_KEYWORDS):
            kept_blocks.append(section_text)

    if not kept_blocks:
        # Clean fallback when a runbook lacks explicit Symptoms/Root Cause headers.
        stripped_md = _FENCED_BLOCK_RE.sub("", markdown).strip()
        return stripped_md[:max_chars], True

    merged = "\n\n".join([*title_lines, *kept_blocks]).strip()
    return merged[:max_chars], False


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
