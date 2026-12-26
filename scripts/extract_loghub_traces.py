"""Extracts real Loghub session error sequences into data/event_logs/historical_traces.csv."""

import csv
import re
from pathlib import Path

from src.core.config import settings
from src.mining.log_template_miner import LogTemplateMiner

_LOGHUB_SOURCES = [
    ("zookeeper", "Zookeeper_2k.log"),
    ("openstack", "OpenStack_2k.log"),
    ("hadoop", "Hadoop_2k.log"),
]
_SESSION_GROUP_SIZE = 4
_MAX_SESSIONS_PER_SERVICE = 8
_TS_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2})")


def extract_loghub_rows(loghub_dir: Path, start_index: int = 1) -> list[dict[str, str]]:
    """Build normalized ProcessMiner CSV rows from real local Loghub error lines."""
    rows: list[dict[str, str]] = []
    session_counter = start_index
    for service, filename in _LOGHUB_SOURCES:
        log_path = loghub_dir / filename
        if not log_path.exists():
            continue
        error_lines = [
            line.strip()
            for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if LogTemplateMiner.is_high_signal_error(line)
        ]
        max_lines = _SESSION_GROUP_SIZE * _MAX_SESSIONS_PER_SERVICE
        selected = error_lines[:max_lines]
        for offset in range(0, len(selected), _SESSION_GROUP_SIZE):
            chunk = selected[offset : offset + _SESSION_GROUP_SIZE]
            if len(chunk) < 2:
                continue
            case_id = f"LOGHUB-{service.upper()}-{session_counter:03d}"
            session_counter += 1
            for step_idx, raw_line in enumerate(chunk):
                ts_match = _TS_RE.search(raw_line)
                timestamp = ts_match.group(1).replace(" ", "T") + "Z" if ts_match else f"2026-12-26T12:00:{step_idx:02d}Z"
                normalized = LogTemplateMiner.normalize_line(raw_line)[:180]
                rows.append(
                    {
                        "case_id": case_id,
                        "timestamp": timestamp,
                        "service": service,
                        "activity": f"[LOG] {normalized}",
                        "actor": "monitoring_system",
                    }
                )
    return rows


def main() -> None:
    """Append real Loghub traces to historical_traces.csv idempotently."""
    target_csv = Path(settings.event_logs_path)
    loghub_dir = Path(settings.project_root) / "data" / "external" / "loghub"
    existing_rows: list[dict[str, str]] = []
    if target_csv.exists():
        with target_csv.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if not str(row.get("case_id", "")).startswith("LOGHUB-"):
                    existing_rows.append(dict(row))

    new_rows = extract_loghub_rows(loghub_dir)
    combined = existing_rows + new_rows
    target_csv.parent.mkdir(parents=True, exist_ok=True)
    with target_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_id", "timestamp", "service", "activity", "actor"])
        writer.writeheader()
        writer.writerows(combined)
    print(f"Wrote {len(combined)} trace rows ({len(existing_rows)} demo + {len(new_rows)} real Loghub) to {target_csv}")


if __name__ == "__main__":
    main()
