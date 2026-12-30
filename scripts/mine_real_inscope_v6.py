"""Targeted StackExchange miner for real in-scope ops incidents (SRE-Jev v6, Step 1).

Unlike ``mine_real_incidents_v2.py`` (generic tag dumps -> 92.5% OOD), this miner issues
short 3-5 word ``/2.3/search/advanced`` queries derived from each runbook's title across
``stackoverflow``, ``serverfault``, ``dba``, ``devops``, and ``unix`` — yielding high
density of real covered incidents (both Slice A ``strict_rule HIT`` and Slice B
``strict_rule MISS``) plus natural same-domain hard negatives (``PARTIAL`` / ``UNCOVERED``).

Strict anti-leakage guardrails:
1. Excludes EVERY question ID, URL, and normalized text present in ``real_v5``,
   ``data/real_incidents_se.jsonl``, ``hard_paraphrase_*.jsonl``,
   ``data/jev_adversarial_eval.json``, and ``data/benchmark_cases.json``.
2. Strict chronological 60 / 20 / 20 split (``train`` / ``cal`` / ``test``) ordered by
   ``creation_date`` so ``max(train.ts) <= min(cal.ts) <= min(test.ts)``.
3. No synthetic text: 100% real public StackExchange posts with ``accepted_answer`` preferred.
4. Respects StackExchange API ``backoff`` and logs ``quota_remaining``.

Outputs (raw posts gitignored under ``data/external/real_v6/``):
- ``data/external/real_v6/real_inscope_v6_candidates.jsonl``
- ``benchmarks/results/real_inscope_v6_mining_summary.json`` (counts only)
"""

from __future__ import annotations

import argparse
import gzip
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.agent.signature_matcher import match_distinctive_signature
from src.core.sanitizer import sanitize_log

RUNBOOKS_DIR = Path("data/runbooks")
RAW_OUT = Path("data/external/real_v6/real_inscope_v6_candidates.jsonl")
SUMMARY_OUT = Path("benchmarks/results/real_inscope_v6_mining_summary.json")

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:/-]*")
_STOPWORDS = frozenset({
    "title", "and", "the", "for", "with", "from", "into", "that", "this", "not",
    "are", "via", "when", "due", "state", "issue", "issues", "problem", "problems",
    "using", "mode", "error", "failed", "failure", "on", "in", "to", "of", "is",
    "by", "at", "or", "as", "an", "be", "no", "all", "too", "linux", "ports", "port",
    "tasks", "recovery", "bootstrap", "check", "servers", "ingress", "kubernetes",
})

# Preferred StackExchange site & tag per canonical runbook prefix (1 request per runbook).
_SVC_TO_SE: dict[str, tuple[str, str]] = {
    "airflow": ("stackoverflow", "airflow"),
    "ansible": ("serverfault", "ansible"),
    "clickhouse": ("stackoverflow", "clickhouse"),
    "consul": ("stackoverflow", "consul"),
    "dns": ("serverfault", "dns"),
    "docker": ("stackoverflow", "docker"),
    "elasticsearch": ("stackoverflow", "elasticsearch"),
    "etcd": ("stackoverflow", "etcd"),
    "git": ("stackoverflow", "git"),
    "haproxy": ("serverfault", "haproxy"),
    "jvm": ("stackoverflow", "java"),
    "kafka": ("stackoverflow", "apache-kafka"),
    "keycloak": ("stackoverflow", "keycloak"),
    "kubernetes": ("stackoverflow", "kubernetes"),
    "linux": ("unix", "linux"),
    "mongodb": ("stackoverflow", "mongodb"),
    "mysql": ("dba", "mysql"),
    "nginx": ("serverfault", "nginx"),
    "nodejs": ("stackoverflow", "node.js"),
    "postgresql": ("dba", "postgresql"),
    "prometheus": ("stackoverflow", "prometheus"),
    "python": ("stackoverflow", "python"),
    "rabbitmq": ("stackoverflow", "rabbitmq"),
    "redis": ("stackoverflow", "redis"),
    "ssh": ("unix", "ssh"),
    "ssl": ("serverfault", "ssl"),
    "terraform": ("stackoverflow", "terraform"),
    "tls": ("serverfault", "tls"),
    "vault": ("stackoverflow", "hashicorp-vault"),
    "zookeeper": ("stackoverflow", "apache-zookeeper"),
}


def _clean_text(raw: str, max_chars: int = 1200) -> str:
    txt = html.unescape(_HTML_TAG_RE.sub(" ", raw or ""))
    txt = _WS_RE.sub(" ", txt).strip()
    return sanitize_log(txt[:max_chars])


def _norm_text(txt: str) -> str:
    return _WS_RE.sub(" ", txt.strip().lower())


def _http_get_json(url: str, timeout: int = 20) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "incident-triage-agent-research/2.3",
            "Accept-Encoding": "gzip",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip" or raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        return json.loads(raw.decode("utf-8"))


def _build_query_from_runbook(path: Path) -> tuple[str, str, str, str]:
    """Return (service, site, tag, short_query) derived cleanly from runbook title."""
    svc = path.name.split("_", 1)[0].lower()
    site, tag = _SVC_TO_SE.get(svc, ("stackoverflow", svc))
    txt = path.read_text(encoding="utf-8", errors="ignore")
    first = txt.splitlines()[0].lstrip("# ").strip()
    first = re.sub(r"^Title:\s*", "", first, flags=re.IGNORECASE)
    # Remove redundant parenthetical hints that hurt recall on StackExchange search.
    first_clean = re.sub(r"\([^)]*\)", " ", first)
    tokens = [t for t in _TOKEN_RE.findall(first_clean) if t.lower() not in _STOPWORDS]
    # Keep service name at most once and limit to 4 concise content tokens.
    dedup: list[str] = []
    seen_low: set[str] = set()
    svc_low = svc.lower()
    for t in tokens:
        tl = t.lower()
        if tl in seen_low or tl == svc_low or tl in {tag.lower(), "apache"}:
            continue
        seen_low.add(tl)
        dedup.append(t)
        if len(dedup) >= 3:
            break
    if not dedup:
        dedup = path.stem.split("_")[1:5]
    # Special case: cross-namespace DNS lives under kubernetes tag.
    if path.name.startswith("dns_kubernetes_"):
        site, tag = "stackoverflow", "kubernetes"
    elif path.name.startswith("dns_resolution_servfail"):
        site, tag = "stackoverflow", "kubernetes"
    query = " ".join(dedup)
    return svc, site, tag, query


def _load_exclusions() -> tuple[set[str], set[str], set[str]]:
    """Load (ids, urls, normalized_texts) across ALL existing datasets to prevent any leak."""
    ids: set[str] = set()
    urls: set[str] = set()
    norms: set[str] = set()

    def _add(rec: dict[str, Any]) -> None:
        if rec.get("id"):
            ids.add(str(rec["id"]))
        if rec.get("url"):
            urls.add(str(rec["url"]).strip().lower())
        raw = str(rec.get("raw_log") or rec.get("log") or rec.get("query") or "")
        if raw.strip():
            norms.add(_norm_text(raw))

    for p_str in (
        "data/external/real_v5/real_incidents_v2_candidates.jsonl",
        "data/external/real_v5/real_incidents_v2_judged.jsonl",
        "data/real_incidents_se.jsonl",
        "benchmarks/results/hard_paraphrase_holdout.jsonl",
        "benchmarks/results/hard_paraphrase_dev.jsonl",
        "benchmarks/results/hard_paraphrase_dev_expanded.jsonl",
        "data/jev_adversarial_eval.json",
        "data/benchmark_cases.json",
    ):
        p = Path(p_str)
        if not p.exists():
            continue
        if p.suffix == ".jsonl":
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    _add(json.loads(ln))
        else:
            for rec in json.loads(p.read_text(encoding="utf-8")):
                if isinstance(rec, dict):
                    _add(rec)
    return ids, urls, norms


def _check_any_strict_hit(text: str, svc: str, rb_by_svc: dict[str, list[tuple[str, str]]]) -> tuple[bool, str | None]:
    for rb_name, rb_content in rb_by_svc.get(svc, []):
        try:
            res = match_distinctive_signature(text, rb_content, expected_source=rb_name)
        except TypeError:
            res = match_distinctive_signature(text, rb_content)
        if isinstance(res, dict) and res.get("matched"):
            return True, rb_name
        if res is True:
            return True, rb_name
    return False, None


def _fetch_runbook_posts(
    site: str,
    tag: str,
    query: str,
    svc: str,
    target_rb: str,
    max_per_rb: int,
    *,
    excl_ids: set[str],
    excl_urls: set[str],
    excl_norms: set[str],
    seen_ids: set[str],
    seen_norms: set[str],
) -> tuple[list[dict[str, Any]], int]:
    params = urllib.parse.urlencode({
        "order": "desc",
        "sort": "votes",
        "q": query,
        "tagged": tag,
        "accepted": "True",
        "site": site,
        "page": "1",
        "pagesize": str(max(20, max_per_rb * 2)),
        "filter": "withbody",
    })
    url = f"https://api.stackexchange.com/2.3/search/advanced?{params}"
    data = _http_get_json(url)
    quota = int(data.get("quota_remaining", -1))
    out: list[dict[str, Any]] = []
    for it in data.get("items") or []:
        qid = f"se_{site}_{it.get('question_id')}"
        link = str(it.get("link") or "").strip()
        if qid in excl_ids or qid in seen_ids:
            continue
        if link and link.lower() in excl_urls:
            continue
        title = _clean_text(str(it.get("title") or ""), 240)
        body = _clean_text(str(it.get("body") or ""), 950)
        combined = f"{title}\n{body}".strip()
        norm = _norm_text(combined)
        if len(combined) < 50 or norm in excl_norms or norm in seen_norms:
            continue
        ts = int(it.get("creation_date") or 0)
        seen_ids.add(qid)
        seen_norms.add(norm)
        out.append({
            "id": qid,
            "origin": "stackexchange",
            "site": site,
            "service": svc,
            "search_runbook": target_rb,
            "search_query": query,
            "tags": list(it.get("tags") or []),
            "score": int(it.get("score") or 0),
            "has_accepted_answer": bool(it.get("accepted_answer_id")),
            "created_at": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat() if ts else "",
            "created_ts": ts,
            "url": link,
            "raw_log": combined[:1200],
        })
        if len(out) >= max_per_rb:
            break
    if data.get("backoff"):
        time.sleep(min(15, int(data["backoff"])))
    return out, quota


def _assign_chronological_splits(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows_sorted = sorted(rows, key=lambda r: (int(r.get("created_ts") or 0), str(r["id"])))
    n = len(rows_sorted)
    n_train = int(n * 0.60)
    n_cal = int(n * 0.20)
    for idx, r in enumerate(rows_sorted):
        if idx < n_train:
            r["split"] = "train"
        elif idx < n_train + n_cal:
            r["split"] = "cal"
        else:
            r["split"] = "test"
    return rows_sorted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Limit number of runbooks (0 = all 100)")
    parser.add_argument("--max-per-runbook", type=int, default=12, help="Max posts kept per runbook")
    parser.add_argument("--sleep", type=float, default=0.35, help="Delay between SE requests (s)")
    parser.add_argument("--dry-run", action="store_true", help="Print generated queries without HTTP calls")
    args = parser.parse_args()

    rb_paths = sorted(RUNBOOKS_DIR.glob("*.md"))
    if args.limit > 0:
        rb_paths = rb_paths[: args.limit]

    rb_by_svc: dict[str, list[tuple[str, str]]] = {}
    for p in sorted(RUNBOOKS_DIR.glob("*.md")):
        svc = p.name.split("_", 1)[0].lower()
        rb_by_svc.setdefault(svc, []).append((p.name, p.read_text(encoding="utf-8", errors="ignore")))

    if args.dry_run:
        for p in rb_paths:
            svc, site, tag, q = _build_query_from_runbook(p)
            print(f"{p.name:46s} | {site:13s} [{tag:15s}] | q={q!r}")
        return

    excl_ids, excl_urls, excl_norms = _load_exclusions()
    print(f"Loaded exclusions: {len(excl_ids)} ids, {len(excl_urls)} urls, {len(excl_norms)} texts", flush=True)

    seen_ids: set[str] = set()
    seen_norms: set[str] = set()
    collected: list[dict[str, Any]] = []
    empty_rbs: list[str] = []
    errors: list[str] = []
    last_quota = -1

    for idx, p in enumerate(rb_paths, start=1):
        svc, site, tag, q = _build_query_from_runbook(p)
        try:
            posts, last_quota = _fetch_runbook_posts(
                site, tag, q, svc, p.name, args.max_per_runbook,
                excl_ids=excl_ids, excl_urls=excl_urls, excl_norms=excl_norms,
                seen_ids=seen_ids, seen_norms=seen_norms,
            )
            for row in posts:
                hit, rb_name = _check_any_strict_hit(row["raw_log"], svc, rb_by_svc)
                row["strict_rule_hit"] = hit
                row["strict_rule_runbook"] = rb_name
            collected.extend(posts)
            if not posts:
                empty_rbs.append(p.name)
            if idx % 10 == 0 or idx <= 5:
                print(f"[{idx}/{len(rb_paths)}] {p.name} ({site}/{tag}, q={q!r}) -> +{len(posts)} (total={len(collected)}, quota={last_quota})", flush=True)
        except urllib.error.HTTPError as exc:
            errors.append(f"{p.name}: HTTP {exc.code}")
            print(f"[{idx}/{len(rb_paths)}] {p.name} HTTP {exc.code}", flush=True)
            if exc.code == 400 or exc.code == 429:
                break
        except (OSError, ValueError) as exc:
            errors.append(f"{p.name}: {exc}")
            print(f"[{idx}/{len(rb_paths)}] {p.name} err: {exc}", flush=True)
        if last_quota != -1 and last_quota <= 5:
            print("Stopping early to preserve StackExchange API quota.", flush=True)
            break
        time.sleep(args.sleep)

    rows = _assign_chronological_splits(collected)
    RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)
    with RAW_OUT.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    splits = Counter(r["split"] for r in rows)
    train_ts = [r["created_ts"] for r in rows if r["split"] == "train" and r["created_ts"]]
    cal_ts = [r["created_ts"] for r in rows if r["split"] == "cal" and r["created_ts"]]
    test_ts = [r["created_ts"] for r in rows if r["split"] == "test" and r["created_ts"]]
    strict_hits = sum(1 for r in rows if r["strict_rule_hit"])

    summary = {
        "total_candidates": len(rows),
        "runbooks_queried": len(rb_paths),
        "runbooks_with_results": len(rb_paths) - len(empty_rbs),
        "empty_runbooks_count": len(empty_rbs),
        "errors": errors,
        "quota_remaining": last_quota,
        "splits": dict(splits),
        "strict_rule_hit": strict_hits,
        "strict_rule_miss": len(rows) - strict_hits,
        "strict_hit_by_split": {
            s: sum(1 for r in rows if r["split"] == s and r["strict_rule_hit"])
            for s in ("train", "cal", "test")
        },
        "train_max_date": datetime.fromtimestamp(max(train_ts), tz=timezone.utc).date().isoformat() if train_ts else "",
        "cal_min_date": datetime.fromtimestamp(min(cal_ts), tz=timezone.utc).date().isoformat() if cal_ts else "",
        "cal_max_date": datetime.fromtimestamp(max(cal_ts), tz=timezone.utc).date().isoformat() if cal_ts else "",
        "test_min_date": datetime.fromtimestamp(min(test_ts), tz=timezone.utc).date().isoformat() if test_ts else "",
        "test_max_date": datetime.fromtimestamp(max(test_ts), tz=timezone.utc).date().isoformat() if test_ts else "",
        "top_services": dict(Counter(r["service"] for r in rows).most_common(15)),
        "sites": dict(Counter(r["site"] for r in rows)),
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n=== SUMMARY ===\n{json.dumps(summary, indent=2, ensure_ascii=False)}")
    print(f"Wrote {RAW_OUT} and {SUMMARY_OUT}")


if __name__ == "__main__":
    main()
