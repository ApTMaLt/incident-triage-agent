"""Unified Day-1 Shadow Pilot Kit & offline 5% FAST_PATH audit report generator.

Reads ``shadow_decisions.jsonl`` and produces a concise Markdown or JSON report covering:
  - Route breakdown (FAST_PATH / FAST_ASSIST / SLOW_PATH / SAFE_ABSTAIN)
  - Top-12 repeatable (service, top_source) classes
  - ExemplarMemory hit share and estimated GPU/LLM time saved
  - Optional drift check against a Teacher-judged audit JSONL (exit code 2 when disagreement > threshold)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def _parse_ts(raw: str) -> datetime | None:
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def load_shadow_records(path: Path, *, since_days: float = 7.0) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    cutoff = datetime.now(timezone.utc) - timedelta(days=since_days) if since_days > 0 else None
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict) or row.get("model_version") == "gate-test":
            continue
        if cutoff is not None:
            ts = _parse_ts(str(row.get("ts") or ""))
            if ts is not None and ts < cutoff:
                continue
        rows.append(row)
    return rows


def build_pilot_summary(
    rows: list[dict[str, Any]],
    *,
    llm_seconds_per_alert: float = 45.0,
    top_n: int = 12,
    teacher_labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    total = len(rows)
    routes: Counter[str] = Counter()
    classes: Counter[tuple[str, str]] = Counter()
    exemplar_hits = 0
    audit_samples = 0

    for row in rows:
        route = str(row.get("would_route") or "SLOW_PATH")
        routes[route] += 1
        if row.get("exemplar_hit"):
            exemplar_hits += 1
        if row.get("audit_sample"):
            audit_samples += 1
        svc = str(row.get("service") or "unknown")
        src = str(row.get("top_source") or "-")
        classes[(svc, src)] += 1

    fp_count = routes.get("FAST_PATH", 0)
    fa_count = routes.get("FAST_ASSIST", 0)
    deflected = fp_count + fa_count
    saved_minutes = round((deflected * max(0.0, llm_seconds_per_alert)) / 60.0, 1)

    audit_summary: dict[str, Any] | None = None
    if teacher_labels:
        checked = agreed = 0
        for row in rows:
            if not row.get("audit_sample") and str(row.get("would_route")) != "FAST_PATH":
                continue
            key = str(row.get("query_sha256") or "")
            if key not in teacher_labels:
                continue
            checked += 1
            if str(row.get("top_source") or "") == teacher_labels[key]:
                agreed += 1
        disagreement_pct = round(((checked - agreed) / checked) * 100.0, 2) if checked else 0.0
        audit_summary = {
            "checked": checked,
            "agreed": agreed,
            "disagreed": checked - agreed,
            "agreement_pct": round((agreed / checked) * 100.0, 2) if checked else 100.0,
            "disagreement_pct": disagreement_pct,
        }

    return {
        "total_alerts": total,
        "routes": dict(routes),
        "fast_path_count": fp_count,
        "fast_assist_count": fa_count,
        "deflection_pct": round((deflected / total) * 100.0, 1) if total else 0.0,
        "exemplar_hits": exemplar_hits,
        "audit_samples": audit_samples,
        "estimated_gpu_minutes_saved": saved_minutes,
        "llm_seconds_per_alert": llm_seconds_per_alert,
        "top_classes": [
            {"service": svc, "top_source": src, "count": cnt}
            for (svc, src), cnt in classes.most_common(top_n)
        ],
        "teacher_audit": audit_summary,
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# SRE-Jev Shadow Pilot Report",
        "",
        f"- **Total alerts analyzed:** `{summary['total_alerts']}`",
        f"- **Would route `FAST_PATH`:** `{summary['fast_path_count']}`",
        f"- **Would route `FAST_ASSIST`:** `{summary['fast_assist_count']}`",
        f"- **Combined deflection:** **`{summary['deflection_pct']}%`** (`{summary['exemplar_hits']}` exemplar hits)",
        f"- **Estimated GPU time saved:** **`{summary['estimated_gpu_minutes_saved']} min`** (@ `{summary['llm_seconds_per_alert']}s` / LLM alert)",
        f"- **Audit samples logged:** `{summary['audit_samples']}`",
    ]
    audit = summary.get("teacher_audit")
    if isinstance(audit, dict):
        lines.extend(
            [
                "",
                "## Teacher Audit Agreement",
                f"- Checked: `{audit['checked']}` | Agreed: `{audit['agreed']}` | "
                f"Agreement: **`{audit['agreement_pct']}%`** (disagreement: `{audit['disagreement_pct']}%`)",
            ]
        )
    top_classes = summary.get("top_classes") or []
    if top_classes:
        lines.extend(["", "## Top Repeatable Classes", "", "| Service | Runbook | Count |", "| --- | --- | ---: |"])
        for item in top_classes:
            lines.append(f"| `{item['service']}` | `{item['top_source']}` | {item['count']} |")
    return "\n".join(lines) + "\n"


def _load_teacher_labels(path: Path | None) -> dict[str, str] | None:
    if path is None or not path.exists():
        return None
    mapping: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        sha = str(row.get("query_sha256") or "").strip()
        expected = str(row.get("teacher_source") or row.get("gold_runbook") or "").strip()
        if sha and expected:
            mapping[sha] = expected
    return mapping or None


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a 7-day Shadow Pilot & 5% audit agreement report.")
    parser.add_argument("--input", type=Path, default=Path("data/jev_models/shadow_decisions.jsonl"))
    parser.add_argument("--since-days", type=float, default=7.0, help="Lookback window in days (0 = all records)")
    parser.add_argument("--llm-seconds", type=float, default=45.0, help="Estimated LLM inference seconds per alert")
    parser.add_argument("--top-n", type=int, default=12)
    parser.add_argument("--teacher-audit", type=Path, default=None, help="Optional JSONL with query_sha256 + teacher_source")
    parser.add_argument("--max-disagreement-pct", type=float, default=2.0)
    parser.add_argument("--format", choices=("md", "json"), default="md")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    rows = load_shadow_records(args.input, since_days=args.since_days)
    teacher_labels = _load_teacher_labels(args.teacher_audit)
    summary = build_pilot_summary(
        rows,
        llm_seconds_per_alert=args.llm_seconds,
        top_n=args.top_n,
        teacher_labels=teacher_labels,
    )
    rendered = (
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        if args.format == "json"
        else render_markdown(summary)
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    audit = summary.get("teacher_audit")
    if isinstance(audit, dict) and audit["checked"] > 0 and audit["disagreement_pct"] > args.max_disagreement_pct:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
