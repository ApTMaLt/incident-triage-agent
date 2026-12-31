"""Active Learning miner for SRE-Jev v8 targeting v7.1's exact uncertainty hotspots.

Targets the top-15 uncertain runbooks & sibling domains identified from ``v7.1``
(``0.35 <= p <= 0.95`` on ``real_v5_train + real_v6_train``):
  - nginx (504, 403, 413, sibling 502/timeout)
  - postgresql (peer auth, sibling password/role/connection)
  - mongodb (ECONNREFUSED 27017, missing /data/db, sibling connection)
  - elasticsearch (unassigned shards, 9200 refused, sibling yellow/red)
  - git (detached HEAD, unrelated histories, sibling merge/rebase)
  - ssh (remote host key changed, sibling permission denied)
  - redis (docker localhost ECONNREFUSED, sibling connection)
  - jvm (PKIX path building failed, sibling SSL/truststore)
  - docker (docker.sock permission denied, sibling daemon/connect)
  - zookeeper (session expired, sibling connection loss)

Strict anti-leakage guardrails:
1. Excludes EVERY ID, URL, and normalized text from ``real_v5``, ``real_v6``,
   ``real_incidents_se.jsonl``, ``hard_paraphrase_*``, ``jev_adversarial_eval``, ``benchmark_cases``.
2. Enforces ``creation_date <= 2019-07-31`` (strictly BEFORE ``Real240`` test and
   ``real_inscope_v6_test``) so ALL 6 frozen holdouts stay 100% untouched forever!

Output: ``data/external/real_v8_al/raw_hotspot_candidates.jsonl``
        ``benchmarks/results/real_v8_al_mining_summary.json``
"""

from __future__ import annotations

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

from src.core.sanitizer import sanitize_log

OUT_RAW = Path("data/external/real_v8_al/raw_hotspot_candidates.jsonl")
OUT_SUMMARY = Path("benchmarks/results/real_v8_al_mining_summary.json")

# Strictly BEFORE Real240 test (2019-08-02) and real_inscope_v6_test (2020-07-22)!
MAX_CREATION_TS = int(datetime(2019, 7, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp())

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")

# (site, tag, service, query, pages) — exact uncertainty hotspots + hard sibling phrasing.
_HOTSPOT_QUERIES: list[tuple[str, str, str, str, tuple[int, ...]]] = [
    ("serverfault", "nginx", "nginx", "upstream timed out", (1, 2)),
    ("stackoverflow", "nginx", "nginx", "504 gateway timeout upstream", (1, 2)),
    ("serverfault", "nginx", "nginx", "403 forbidden directory index", (1, 2)),
    ("stackoverflow", "nginx", "nginx", "413 request entity large", (1, 2)),
    ("serverfault", "nginx", "nginx", "502 bad gateway upstream", (1,)),
    ("dba", "postgresql", "postgresql", "peer authentication failed", (1, 2)),
    ("stackoverflow", "postgresql", "postgresql", "FATAL authentication failed user", (1, 2)),
    ("stackoverflow", "mongodb", "mongodb", "ECONNREFUSED 27017", (1, 2)),
    ("stackoverflow", "mongodb", "mongodb", "data/db not found mongod", (1, 2)),
    ("stackoverflow", "elasticsearch", "elasticsearch", "unassigned shards yellow", (1, 2)),
    ("stackoverflow", "elasticsearch", "elasticsearch", "connection refused 9200", (1, 2)),
    ("stackoverflow", "redis", "redis", "docker localhost connection refused", (1, 2)),
    ("stackoverflow", "docker", "docker", "docker.sock permission denied", (1, 2)),
    ("stackoverflow", "docker", "docker", "cannot connect docker daemon", (1,)),
    ("stackoverflow", "java", "jvm", "PKIX path building failed", (1, 2)),
    ("unix", "ssh", "ssh", "remote host identification changed", (1, 2)),
    ("stackoverflow", "git", "git", "detached HEAD recover", (1, 2)),
    ("stackoverflow", "git", "git", "refusing merge unrelated histories", (1, 2)),
    ("stackoverflow", "apache-zookeeper", "zookeeper", "session expired keeper", (1, 2)),
    ("stackoverflow", "rabbitmq", "rabbitmq", "PRECONDITION_FAILED queue", (1,)),
    ("stackoverflow", "apache-kafka", "kafka", "rebalance poll timeout", (1,)),
]


def _clean_text(raw: str, max_chars: int = 800) -> str:
    txt = html.unescape(_HTML_TAG_RE.sub(" ", raw or ""))
    return sanitize_log(_WS_RE.sub(" ", txt).strip()[:max_chars])


def _norm_text(txt: str) -> str:
    return _WS_RE.sub(" ", txt.strip().lower())


def _http_get_json(url: str, timeout: int = 20) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "incident-triage-agent-al/3.1", "Accept-Encoding": "gzip"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip" or raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        return json.loads(raw.decode("utf-8"))


def _load_exclusions() -> tuple[set[str], set[str], set[str]]:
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
        "data/external/real_v6/real_inscope_v6_candidates.jsonl",
        "data/external/real_v6/real_inscope_v6_judged.jsonl",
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


def main() -> None:
    excl_ids, excl_urls, excl_norms = _load_exclusions()
    print(f"Loaded exclusions: {len(excl_ids)} ids, {len(excl_urls)} urls, {len(excl_norms)} texts", flush=True)

    seen_ids: set[str] = set()
    seen_norms: set[str] = set()
    collected: list[dict[str, Any]] = []
    last_quota = -1
    errors: list[str] = []

    for site, tag, svc, q, pages in _HOTSPOT_QUERIES:
        for page in pages:
            params = urllib.parse.urlencode({
                "order": "desc",
                "sort": "votes",
                "q": q,
                "tagged": tag,
                "todate": str(MAX_CREATION_TS),
                "site": site,
                "page": str(page),
                "pagesize": "30",
                "filter": "withbody",
            })
            url = f"https://api.stackexchange.com/2.3/search/advanced?{params}"
            try:
                data = _http_get_json(url)
                last_quota = int(data.get("quota_remaining", last_quota))
                added = 0
                for it in data.get("items") or []:
                    ts = int(it.get("creation_date") or 0)
                    if ts > MAX_CREATION_TS:
                        continue
                    qid = f"se_{site}_{it.get('question_id')}"
                    link = str(it.get("link") or "").strip()
                    if qid in excl_ids or qid in seen_ids or (link and link.lower() in excl_urls):
                        continue
                    title = _clean_text(str(it.get("title") or ""), 200)
                    body = _clean_text(str(it.get("body") or ""), 580)
                    combined = f"{title}\n{body}".strip()
                    norm = _norm_text(combined)
                    if len(combined) < 50 or norm in excl_norms or norm in seen_norms:
                        continue
                    seen_ids.add(qid)
                    seen_norms.add(norm)
                    collected.append({
                        "id": qid,
                        "origin": "stackexchange_al",
                        "site": site,
                        "service": svc,
                        "al_query": q,
                        "split": "train_al",
                        "tags": list(it.get("tags") or []),
                        "score": int(it.get("score") or 0),
                        "has_accepted_answer": bool(it.get("accepted_answer_id")),
                        "created_at": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat() if ts else "",
                        "created_ts": ts,
                        "url": link,
                        "raw_log": combined[:780],
                    })
                    added += 1
                print(f"  {site}/{tag} p{page} q={q!r} -> +{added} (total={len(collected)}, quota={last_quota})", flush=True)
                if data.get("backoff"):
                    time.sleep(min(15, int(data["backoff"])))
                if not data.get("has_more"):
                    break
            except (urllib.error.HTTPError, OSError, ValueError) as exc:
                errors.append(f"{site}/{tag}/p{page}: {exc}")
                print(f"  ERR {site}/{tag} p{page}: {exc}", flush=True)
                if "429" in str(exc):
                    break
            time.sleep(0.35)
        if last_quota != -1 and last_quota <= 10:
            break

    assert all(r["created_ts"] <= MAX_CREATION_TS for r in collected), "Date leakage detected!"
    OUT_RAW.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    with OUT_RAW.open("w", encoding="utf-8") as fh:
        for r in collected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    max_dt = datetime.fromtimestamp(max((r["created_ts"] for r in collected), default=0), tz=timezone.utc).date().isoformat() if collected else ""
    summary = {
        "total_raw_candidates": len(collected),
        "max_creation_date": max_dt,
        "date_cap": "2019-07-31",
        "quota_remaining": last_quota,
        "errors": errors,
        "by_service": dict(Counter(r["service"] for r in collected).most_common()),
        "by_site": dict(Counter(r["site"] for r in collected)),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n=== AL RAW SUMMARY ===\n{json.dumps(summary, indent=2, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
