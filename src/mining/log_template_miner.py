"""Volatile-token normalization and frequency clustering for raw .log and Kaggle CSV logs."""

import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b")
_SYSLOG_TS_RE = re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\b")
_UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b")
_HEX_RE = re.compile(r"\b0x[0-9a-f]+\b", re.IGNORECASE)
_NUM_RE = re.compile(r"\b\d{2,}\b")
_PLACEHOLDER_RE = re.compile(r"<(?:TS|UUID|IP|HEX|NUM)>")
_NON_WORD_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_ERROR_RE = re.compile(
    r"\b(?:error|fatal|exception|failed|failure|timeout|timed\s+out|refused|denied|corrupt|panic|oom|crash|unavail)\b",
    re.IGNORECASE,
)
_COMMON_CSV_COLUMNS = ("raw_log", "log", "message", "content", "text", "event", "line")


@dataclass(frozen=True)
class LogTemplate:
    """Clustered error log template with occurrence count and derived search query."""

    template: str
    count: int
    sample_line: str
    search_query: str
    source_name: str


class LogTemplateMiner:
    """Normalizes raw log lines into deduplicated high-signal error templates."""

    @staticmethod
    def normalize_line(raw_line: str) -> str:
        """Replace volatile tokens (timestamps, IPs, UUIDs, hex, numbers) with placeholders."""
        normalized = _ISO_TS_RE.sub("<TS>", raw_line.strip())
        normalized = _SYSLOG_TS_RE.sub("<TS>", normalized)
        normalized = _UUID_RE.sub("<UUID>", normalized)
        normalized = _IPV4_RE.sub("<IP>", normalized)
        normalized = _HEX_RE.sub("<HEX>", normalized)
        normalized = _NUM_RE.sub("<NUM>", normalized)
        return re.sub(r"\s+", " ", normalized).strip()

    @staticmethod
    def is_high_signal_error(line: str) -> bool:
        """Return True when a line contains a concrete error/exception/failure indicator."""
        return len(line.strip()) >= 20 and bool(_ERROR_RE.search(line))

    @staticmethod
    def build_search_query(template: str, max_tokens: int = 8) -> str:
        """Build a concise StackExchange search query from a normalized error template."""
        without_placeholders = _PLACEHOLDER_RE.sub(" ", template)
        cleaned = _NON_WORD_RE.sub(" ", without_placeholders)
        tokens = [
            tok
            for tok in cleaned.split()
            if len(tok) >= 3 and tok.lower() not in {"info", "warn", "warning", "debug", "com", "org", "net"}
        ]
        deduped = list(dict.fromkeys(tokens))
        return " ".join(deduped[:max_tokens])

    def mine_lines(
        self,
        lines: list[str],
        source_name: str = "logs",
        top_n: int = 10,
    ) -> list[LogTemplate]:
        """Cluster high-signal error lines into frequency-ranked LogTemplate entries."""
        counts: Counter[str] = Counter()
        samples: dict[str, str] = {}
        for raw_line in lines:
            if not self.is_high_signal_error(raw_line):
                continue
            template = self.normalize_line(raw_line)
            counts[template] += 1
            if template not in samples:
                samples[template] = raw_line.strip()[:400]

        results: list[LogTemplate] = []
        for template, count in counts.most_common(max(1, top_n)):
            query = self.build_search_query(template)
            if len(query) < 6:
                continue
            results.append(
                LogTemplate(
                    template=template,
                    count=count,
                    sample_line=samples[template],
                    search_query=query,
                    source_name=source_name,
                )
            )
        return results

    def _read_csv_lines(self, csv_path: Path, log_column: str | None = None) -> list[str]:
        lines: list[str] = []
        with csv_path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            chosen_col = log_column
            if not chosen_col:
                for candidate in _COMMON_CSV_COLUMNS:
                    for field in fieldnames:
                        if field.lower() == candidate:
                            chosen_col = field
                            break
                    if chosen_col:
                        break
            if not chosen_col and fieldnames:
                chosen_col = fieldnames[-1]
            if not chosen_col:
                return []
            for row in reader:
                value = (row.get(chosen_col) or "").strip()
                if value:
                    lines.append(value)
        return lines

    def mine_path(
        self,
        input_path: str | Path,
        top_n: int = 10,
        log_column: str | None = None,
    ) -> list[LogTemplate]:
        """Mine templates from a single .log/.csv file or a directory of log files."""
        target = Path(input_path)
        files: list[Path] = []
        if target.is_file():
            files = [target]
        elif target.is_dir():
            files = sorted(path for path in target.iterdir() if path.suffix.lower() in {".log", ".csv", ".txt"})

        all_lines: list[str] = []
        for file_path in files:
            if file_path.suffix.lower() == ".csv":
                all_lines.extend(self._read_csv_lines(file_path, log_column=log_column))
            else:
                text = file_path.read_text(encoding="utf-8", errors="ignore")
                all_lines.extend(text.splitlines())
        return self.mine_lines(all_lines, source_name=target.name, top_n=top_n)
