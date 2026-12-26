"""Mines frequent error templates from Kaggle CSV / Loghub .log files into staged StackExchange runbooks."""

import argparse
import hashlib
import html
import json
import re
import time
from pathlib import Path
from typing import Any

import httpx

from src.agent.command_guardrail import command_guardrail
from src.mining.log_template_miner import LogTemplate, LogTemplateMiner
from src.schemas.incident import RiskLevel

_CODE_BLOCK_RE = re.compile(r"<pre[^>]*><code[^>]*>(.*?)</code></pre>", re.DOTALL | re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(value: str) -> str:
    cleaned = _SLUG_RE.sub("_", value.lower()).strip("_")
    return cleaned[:40] or "error_draft"


def extract_commands_from_html(answer_html: str) -> list[str]:
    """Extract shell/SQL command candidates from HTML <pre><code> blocks."""
    commands: list[str] = []
    for block in _CODE_BLOCK_RE.findall(answer_html):
        decoded = html.unescape(_HTML_TAG_RE.sub("", block))
        for raw_line in decoded.splitlines():
            line = raw_line.strip().lstrip("$ ").strip()
            if line and not line.startswith("#") and 3 <= len(line) <= 220:
                commands.append(line)
    return list(dict.fromkeys(commands))[:10]


def format_staged_runbook(
    template: LogTemplate,
    question: dict[str, Any],
    answer: dict[str, Any],
    commands: list[str],
    risk_summary: dict[str, int],
) -> str:
    """Format an unverified draft Markdown runbook with explicit trust frontmatter and attribution."""
    title = html.unescape(str(question.get("title") or template.search_query)).strip()
    question_id = question.get("question_id", "")
    answer_id = answer.get("answer_id", "")
    score = answer.get("score", 0)
    link = str(question.get("link") or "")
    body_text = html.unescape(_HTML_TAG_RE.sub(" ", str(answer.get("body") or "")))
    root_cause_excerpt = re.sub(r"\s+", " ", body_text).strip()[:450]
    cmd_block = "\n".join(commands) if commands else "# No commands extracted — review source link below"
    template_hash = hashlib.sha256(template.template.encode("utf-8")).hexdigest()[:12]

    return "\n".join(
        [
            "---",
            "source: so_draft",
            "verified: false",
            f"template_hash: {template_hash}",
            f"so_question_id: {question_id}",
            f"so_answer_id: {answer_id}",
            f"so_score: {score}",
            f"risk_destructive: {risk_summary.get('DESTRUCTIVE_BLOCKED', 0)}",
            f"risk_needs_approval: {risk_summary.get('NEEDS_APPROVAL', 0)}",
            "---",
            "",
            f"# Title: [DRAFT] {title}",
            "",
            "## Symptoms",
            f"- Occurrences in `{template.source_name}`: `{template.count}`",
            f"- Normalized template: `{template.template[:220]}`",
            f"- Sample line: `{template.sample_line[:220]}`",
            "",
            "## Root Cause",
            root_cause_excerpt or "Review the linked StackExchange answer for full context.",
            "",
            "## Remediation",
            "```bash",
            cmd_block,
            "```",
            "",
            "## Source",
            f"- StackExchange question: {link}",
            f"- Question ID: `{question_id}` | Answer ID: `{answer_id}` | Score: `{score}`",
            "",
        ]
    )


def stage_runbook_draft(
    template: LogTemplate,
    question: dict[str, Any],
    answer: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Run pre-generation safety gate and write draft into staging or quarantine directory."""
    commands = extract_commands_from_html(str(answer.get("body") or ""))
    evaluated = command_guardrail.classify_commands(commands)
    risk_summary = {
        RiskLevel.SAFE_READONLY.value: sum(1 for item in evaluated if item.risk_level == RiskLevel.SAFE_READONLY),
        RiskLevel.NEEDS_APPROVAL.value: sum(1 for item in evaluated if item.risk_level == RiskLevel.NEEDS_APPROVAL),
        RiskLevel.DESTRUCTIVE_BLOCKED.value: sum(
            1 for item in evaluated if item.risk_level == RiskLevel.DESTRUCTIVE_BLOCKED
        ),
    }
    quarantined = risk_summary[RiskLevel.DESTRUCTIVE_BLOCKED.value] > 0

    markdown = format_staged_runbook(template, question, answer, commands, risk_summary)
    content_sha256 = hashlib.sha256(markdown.encode("utf-8")).hexdigest()
    slug = _slugify(str(question.get("title") or template.search_query))
    filename = f"so_draft_{question.get('question_id', 'x')}_{slug}.md"

    target_folder = (output_dir / "quarantine") if quarantined else output_dir
    target_folder.mkdir(parents=True, exist_ok=True)
    target_path = target_folder / filename
    target_path.write_text(markdown, encoding="utf-8")

    return {
        "filename": filename,
        "path": str(target_path),
        "quarantined": quarantined,
        "verified": False,
        "source": "so_draft",
        "template_count": template.count,
        "search_query": template.search_query,
        "so_question_id": question.get("question_id"),
        "so_answer_id": answer.get("answer_id"),
        "so_score": answer.get("score"),
        "so_link": question.get("link"),
        "risk_summary": risk_summary,
        "content_sha256": content_sha256,
    }


def fetch_stackexchange_solution(
    client: httpx.Client,
    query: str,
    site: str,
    min_score: int,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Search StackExchange API for an accepted answer matching query."""
    resp = client.get(
        "https://api.stackexchange.com/2.3/search/advanced",
        params={
            "order": "desc",
            "sort": "relevance",
            "q": query,
            "accepted": "True",
            "site": site,
            "pagesize": 3,
        },
    )
    if resp.status_code != 200:
        return None
    data = resp.json()
    items = [item for item in (data.get("items") or []) if int(item.get("score") or 0) >= min_score]
    backoff = float(data.get("backoff") or 0)
    if backoff > 0:
        time.sleep(backoff)
    if not items:
        return None

    question = items[0]
    answer_id = question.get("accepted_answer_id")
    if not answer_id:
        return None

    ans_resp = client.get(
        f"https://api.stackexchange.com/2.3/answers/{answer_id}",
        params={"site": site, "filter": "withbody"},
    )
    if ans_resp.status_code != 200:
        return None
    ans_data = ans_resp.json()
    ans_items = ans_data.get("items") or []
    ans_backoff = float(ans_data.get("backoff") or 0)
    if ans_backoff > 0:
        time.sleep(ans_backoff)
    if not ans_items:
        return None
    return question, ans_items[0]


def main() -> None:
    """CLI entry point for mining Kaggle CSV / Loghub .log files into staged runbook drafts."""
    parser = argparse.ArgumentParser(description="Mine error templates into staged StackExchange runbooks.")
    parser.add_argument("--input", required=True, help="Path to .log/.csv file or directory of logs")
    parser.add_argument("--top", type=int, default=10, help="Number of top-frequency error templates to query")
    parser.add_argument("--site", default="stackoverflow", choices=["stackoverflow", "serverfault"])
    parser.add_argument("--min-score", type=int, default=1, help="Minimum StackExchange question score")
    parser.add_argument("--log-column", default=None, help="CSV column containing raw log lines")
    parser.add_argument("--output-dir", default="data/runbooks_staging", help="Staging output directory")
    args = parser.parse_args()

    miner = LogTemplateMiner()
    templates = miner.mine_path(args.input, top_n=args.top, log_column=args.log_column)
    print(f"Mined {len(templates)} high-signal error templates from {args.input}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []

    with httpx.Client(timeout=20.0) as client:
        for template in templates:
            try:
                pair = fetch_stackexchange_solution(client, template.search_query, args.site, args.min_score)
            except httpx.HTTPError as exc:
                print(f"  [skip] query='{template.search_query}' HTTP error: {exc}")
                continue
            if pair is None:
                print(f"  [miss] count={template.count} query='{template.search_query}'")
                continue
            question, answer = pair
            entry = stage_runbook_draft(template, question, answer, output_dir)
            manifest.append(entry)
            status_tag = "QUARANTINE" if entry["quarantined"] else "STAGED"
            print(f"  [{status_tag}] {entry['filename']} (count={template.count}, score={entry['so_score']})")
            time.sleep(0.3)

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    quarantined_count = sum(1 for item in manifest if item["quarantined"])
    print(
        f"Done: {len(manifest)} drafts written ({len(manifest) - quarantined_count} staged, "
        f"{quarantined_count} quarantined). Manifest: {manifest_path}"
    )


if __name__ == "__main__":
    main()
