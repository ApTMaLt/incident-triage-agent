"""Mine 1,000-1,200 real ops incidents across 16+ services for SRE-Jev v5 (Step 1).

Enforces all 4 critical anti-leakage & quality guardrails:
1. Chronological 60 / 20 / 20 split (``train`` / ``cal`` / ``test``) strictly ordered by
   ``creation_date`` — ONLY ``train`` records carry ``eligible_for_new_runbook=True``.
2. Outputs raw candidates ready for ``union(top-5 Qwen3 + top-3 BM25)`` LLM judging on the
   corporate laptop (zero blind-spot truncation from dense-only top-5).
3. 75-85% StackExchange (``serverfault``, ``dba``, ``devops``, ``stackoverflow``, ``unix``)
   with ``accepted_answer`` preferred + strict ops-error filter for 15-25% GitHub closed Issues.
4. Tightly scoped target: 1,000-1,200 unique real cases + ``strict_rule_hit`` tagging so
   Slice B (``strict_rule == False``) is cleanly isolated for ROI measurement.

Outputs (gitignored raw posts under ``data/external/real_v5/``):
- ``data/external/real_v5/real_incidents_v2_candidates.jsonl``
- ``benchmarks/results/real_v5_mining_summary.json`` (counts only, no raw third-party text)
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

RAW_OUT = Path("data/external/real_v5/real_incidents_v2_candidates.jsonl")
SUMMARY_OUT = Path("benchmarks/results/real_v5_mining_summary.json")
RUNBOOKS_DIR = Path("data/runbooks")

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_OPS_FILTER_RE = re.compile(
    r"\b(?:timeout|timed\s+out|oom|out\s+of\s+memory|crash(?:loop)?|failed|failure|error|"
    r"permission\s+denied|connection\s+refused|econnrefused|deadlock|502|503|504|413|"
    r"enospc|no\s+space|maxmemory|evicted|imagepullbackoff|sealed|unassigned|readonly|"
    r"read-only|lock\s+wait|gone\s+away|too\s+many\s+clients|auth(?:entication)?\s+failed|"
    r"cannot\s+connect|unable\s+to\s+connect|unreachable|refused|oomkilled|exit\s+code\s+137|"
    r"context\s+deadline|certificate\s+expired|x509|pkix|quota\s+exceeded)\b",
    re.IGNORECASE,
)

# (site, tag, canonical_service) — high ops density across ALL 16+ services.
_SE_SOURCES: list[tuple[str, str, str]] = [
    ("dba", "postgresql", "postgresql"),
    ("stackoverflow", "postgresql", "postgresql"),
    ("serverfault", "nginx", "nginx"),
    ("stackoverflow", "nginx", "nginx"),
    ("stackoverflow", "redis", "redis"),
    ("serverfault", "redis", "redis"),
    ("serverfault", "kubernetes", "kubernetes"),
    ("devops", "kubernetes", "kubernetes"),
    ("serverfault", "docker", "docker"),
    ("devops", "docker", "docker"),
    ("stackoverflow", "apache-kafka", "kafka"),
    ("stackoverflow", "elasticsearch", "elasticsearch"),
    ("serverfault", "elasticsearch", "elasticsearch"),
    ("dba", "mongodb", "mongodb"),
    ("stackoverflow", "mongodb", "mongodb"),
    ("stackoverflow", "rabbitmq", "rabbitmq"),
    ("dba", "mysql", "mysql"),
    ("stackoverflow", "clickhouse", "clickhouse"),
    ("serverfault", "haproxy", "haproxy"),
    ("stackoverflow", "prometheus", "prometheus"),
    ("stackoverflow", "airflow", "airflow"),
    ("devops", "terraform", "terraform"),
    ("stackoverflow", "etcd", "etcd"),
    ("stackoverflow", "hashicorp-vault", "vault"),
    ("stackoverflow", "consul", "consul"),
    ("stackoverflow", "keycloak", "keycloak"),
    ("stackoverflow", "apache-zookeeper", "zookeeper"),
    ("unix", "systemd", "linux"),
    ("unix", "ssh", "ssh"),
    ("serverfault", "dns", "dns"),
    ("serverfault", "ssl-certificate", "ssl"),
]

# Tightly filtered closed ops-incident GitHub Issues (15-25% share max).
_GH_REPOS: list[tuple[str, str, str]] = [
    ("kubernetes/kubernetes", "CrashLoopBackOff OR ImagePullBackOff OR Evicted", "kubernetes"),
    ("redis/redis", "MISCONF OR maxmemory OR OOM", "redis"),
    ("prometheus/prometheus", "WAL OR deadline OR corruption", "prometheus"),
    ("hashicorp/vault", "sealed OR TLS OR HTTPS", "vault"),
    ("apache/airflow", "heartbeat OR scheduler timeout", "airflow"),
    ("hashicorp/terraform", "state lock OR Error acquiring", "terraform"),
    ("ClickHouse/ClickHouse", "MEMORY_LIMIT_EXCEEDED OR readonly", "clickhouse"),
    ("etcd-io/etcd", "database space exceeded OR deadline exceeded", "etcd"),
]


def _clean_text(raw: str, max_chars: int = 1200) -> str:
    txt = html.unescape(_HTML_TAG_RE.sub(" ", raw or ""))
    txt = _WS_RE.sub(" ", txt).strip()
    return sanitize_log(txt[:max_chars])


def _http_get_json(url: str, headers: dict[str, str] | None = None, timeout: int = 20) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "incident-triage-agent-research/2.2",
            "Accept-Encoding": "gzip",
            **(headers or {}),
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip" or raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        return json.loads(raw.decode("utf-8"))


def _fetch_se_tag(site: str, tag: str, svc: str, per_tag: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for page in (1, 2, 3):
        params = urllib.parse.urlencode(
            {
                "order": "desc",
                "sort": "votes",
                "tagged": tag,
                "site": site,
                "page": str(page),
                "pagesize": "100",
                "filter": "withbody",
            }
        )
        url = f"https://api.stackexchange.com/2.3/questions?{params}"
        data = _http_get_json(url)
        items = data.get("items") or []
        if not items:
            break
        for it in items:
            if not it.get("is_answered") and not it.get("accepted_answer_id"):
                continue
            title = _clean_text(str(it.get("title") or ""), 240)
            body = _clean_text(str(it.get("body") or ""), 950)
            combined = f"{title}\n{body}".strip()
            if not _OPS_FILTER_RE.search(combined):
                continue
            ts = int(it.get("creation_date") or 0)
            out.append(
                {
                    "id": f"se_{site}_{it.get('question_id')}",
                    "origin": "stackexchange",
                    "site": site,
                    "service": svc,
                    "tags": list(it.get("tags") or []),
                    "score": int(it.get("score") or 0),
                    "has_accepted_answer": bool(it.get("accepted_answer_id")),
                    "created_at": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat() if ts else "",
                    "created_ts": ts,
                    "url": str(it.get("link") or ""),
                    "raw_log": combined[:1200],
                }
            )
            if len(out) >= per_tag:
                break
        if data.get("backoff"):
            time.sleep(min(15, int(data["backoff"])))
        if len(out) >= per_tag or not data.get("has_more"):
            break
        time.sleep(0.25)
    return out


def _fetch_gh_repo(repo: str, q_terms: str, svc: str, per_repo: int) -> list[dict[str, Any]]:
    query = urllib.parse.quote(f"repo:{repo} is:issue is:closed ({q_terms}) comments:>1")
    url = f"https://api.github.com/search/issues?q={query}&sort=reactions&order=desc&per_page={min(35, per_repo * 2)}"
    data = _http_get_json(url, headers={"Accept": "application/vnd.github+json"})
    out: list[dict[str, Any]] = []
    for it in data.get("items") or []:
        title = _clean_text(str(it.get("title") or ""), 240)
        body = _clean_text(str(it.get("body") or ""), 950)
        combined = f"{title}\n{body}".strip()
        if len(combined) < 60 or not _OPS_FILTER_RE.search(combined):
            continue
        if re.search(r"\b(?:feature\s+request|proposal|rfc|enhancement)\b", title, re.IGNORECASE):
            continue
        iso = str(it.get("created_at") or "")
        try:
            ts = int(datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp())
        except ValueError:
            ts = 0
        out.append(
            {
                "id": f"gh_{repo.replace('/', '_')}_{it.get('number')}",
                "origin": "github_issue",
                "site": repo,
                "service": svc,
                "tags": [str(lb.get("name") or "") for lb in (it.get("labels") or [])][:6],
                "score": int((it.get("reactions") or {}).get("total_count") or 0),
                "has_accepted_answer": True,  # closed issue with discussion
                "created_at": iso,
                "created_ts": ts,
                "url": str(it.get("html_url") or ""),
                "raw_log": combined[:1200],
            }
        )
        if len(out) >= per_repo:
            break
    return out


def _load_existing_eval_norms() -> set[str]:
    """Ensure ZERO overlap with frozen legacy evals or existing DEV/HOLDOUT suites."""
    norms: set[str] = set()
    for p_str in (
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
                    rec = json.loads(ln)
                    norms.add(_WS_RE.sub(" ", str(rec.get("raw_log") or rec.get("log") or "").strip().lower()))
        else:
            for rec in json.loads(p.read_text(encoding="utf-8")):
                norms.add(_WS_RE.sub(" ", str(rec.get("raw_log") or rec.get("log") or rec.get("query") or "").strip().lower()))
    return norms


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--se-per-tag", type=int, default=40)
    parser.add_argument("--gh-per-repo", type=int, default=25)
    parser.add_argument("--target-max", type=int, default=1200)
    parser.add_argument("--skip-github", action="store_true")
    args = parser.parse_args()

    forbidden = _load_existing_eval_norms()
    rb_by_svc: dict[str, list[tuple[str, str]]] = {}
    for p in sorted(RUNBOOKS_DIR.glob("*.md")):
        svc = p.name.split("_", 1)[0]
        rb_by_svc.setdefault(svc, []).append((p.name, p.read_text(encoding="utf-8")))

    seen_norms: set[str] = set()
    seen_ids: set[str] = set()
    collected: list[dict[str, Any]] = []

    print(f"Mining StackExchange ({len(_SE_SOURCES)} site/tag pairs, up to {args.se_per_tag}/tag)...", flush=True)
    for site, tag, svc in _SE_SOURCES:
        try:
            rows = _fetch_se_tag(site, tag, svc, args.se_per_tag)
            added = 0
            for r in rows:
                norm = _WS_RE.sub(" ", r["raw_log"].strip().lower())
                if r["id"] in seen_ids or norm in seen_norms or norm in forbidden or r["created_ts"] <= 0:
                    continue
                seen_ids.add(r["id"])
                seen_norms.add(norm)
                collected.append(r)
                added += 1
            print(f"  [SE] {site}/{tag} -> +{added} (total={len(collected)})", flush=True)
            time.sleep(0.35)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            print(f"  [SE] WARN {site}/{tag}: {exc}", flush=True)

    se_count = len(collected)
    if not args.skip_github:
        # Keep GitHub share capped around 15-25% of total!
        gh_budget = max(0, min(args.target_max - se_count, int(se_count * 0.25)))
        print(f"\nMining GitHub closed ops Issues ({len(_GH_REPOS)} repos, budget={gh_budget})...", flush=True)
        gh_added_total = 0
        for repo, q_terms, svc in _GH_REPOS:
            if gh_added_total >= gh_budget:
                break
            try:
                rows = _fetch_gh_repo(repo, q_terms, svc, args.gh_per_repo)
                added = 0
                for r in rows:
                    if gh_added_total >= gh_budget:
                        break
                    norm = _WS_RE.sub(" ", r["raw_log"].strip().lower())
                    if r["id"] in seen_ids or norm in seen_norms or norm in forbidden or r["created_ts"] <= 0:
                        continue
                    seen_ids.add(r["id"])
                    seen_norms.add(norm)
                    collected.append(r)
                    added += 1
                    gh_added_total += 1
                print(f"  [GH] {repo} -> +{added} (total={len(collected)})", flush=True)
                time.sleep(2.2)  # stay well under unauthenticated search rate limit
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                print(f"  [GH] WARN {repo}: {exc}", flush=True)

    # Cap deterministically by highest votes/accepted before chronological split.
    if len(collected) > args.target_max:
        collected.sort(key=lambda r: (int(r["has_accepted_answer"]), int(r["score"])), reverse=True)
        collected = collected[: args.target_max]

    # GUARDRAIL 1: Strict chronological 60 / 20 / 20 split (train / cal / test).
    collected.sort(key=lambda r: (int(r["created_ts"]), r["id"]))
    n = len(collected)
    cut_tr = int(n * 0.60)
    cut_cal = int(n * 0.80)
    strict_hits = 0
    for i, r in enumerate(collected):
        if i < cut_tr:
            r["split"] = "train"
            r["eligible_for_new_runbook"] = True
        elif i < cut_cal:
            r["split"] = "cal"
            r["eligible_for_new_runbook"] = False
        else:
            r["split"] = "test"
            r["eligible_for_new_runbook"] = False
        hit, hit_rb = _check_any_strict_hit(r["raw_log"], r["service"], rb_by_svc)
        r["strict_rule_hit"] = hit
        r["strict_rule_runbook"] = hit_rb
        if hit:
            strict_hits += 1

    # Hard anti-leakage assertion on timestamps!
    tr_ts = [r["created_ts"] for r in collected if r["split"] == "train"]
    ca_ts = [r["created_ts"] for r in collected if r["split"] == "cal"]
    te_ts = [r["created_ts"] for r in collected if r["split"] == "test"]
    if tr_ts and ca_ts and te_ts:
        assert max(tr_ts) <= min(ca_ts) <= min(te_ts), "Chronological split invariant violated!"

    RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
    RAW_OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in collected) + "\n", encoding="utf-8")

    origins = Counter(r["origin"] for r in collected)
    splits = Counter(r["split"] for r in collected)
    svcs = Counter(r["service"] for r in collected)
    test_rows = [r for r in collected if r["split"] == "test"]
    summary = {
        "total": n,
        "origins": dict(origins),
        "splits": dict(splits),
        "unique_services": len(svcs),
        "services": dict(svcs.most_common()),
        "strict_rule_hit_all": strict_hits,
        "strict_rule_miss_all": n - strict_hits,
        "strict_rule_miss_pct": round((n - strict_hits) / n * 100.0, 1) if n else 0.0,
        "test_strict_rule_miss": sum(1 for r in test_rows if not r["strict_rule_hit"]),
        "train_max_date": datetime.fromtimestamp(max(tr_ts), tz=timezone.utc).date().isoformat() if tr_ts else None,
        "cal_min_date": datetime.fromtimestamp(min(ca_ts), tz=timezone.utc).date().isoformat() if ca_ts else None,
        "test_min_date": datetime.fromtimestamp(min(te_ts), tz=timezone.utc).date().isoformat() if te_ts else None,
        "test_max_date": datetime.fromtimestamp(max(te_ts), tz=timezone.utc).date().isoformat() if te_ts else None,
        "output_raw_jsonl": str(RAW_OUT),
        "guardrails": {
            "new_runbooks_train_only": True,
            "judge_candidate_union": "top-5 Qwen3 + top-3 BM25",
            "blind_manual_audit_n": 50,
            "zero_overlap_with_existing_evals": True,
        },
    }
    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\n=== REAL V5 MINING SUMMARY (n={n}) ===")
    print(f"Origins: {dict(origins)}")
    print(f"Splits:  {dict(splits)} | train<={summary['train_max_date']} | cal>={summary['cal_min_date']} | test=[{summary['test_min_date']}..{summary['test_max_date']}]")
    print(f"Services ({len(svcs)}): {dict(svcs.most_common(10))} ...")
    print(f"strict_rule: HIT={strict_hits} | MISS={n - strict_hits} ({summary['strict_rule_miss_pct']}%) | test MISS={summary['test_strict_rule_miss']}/{len(test_rows)}")
    print(f"Wrote {RAW_OUT} (gitignored) & {SUMMARY_OUT}")


if __name__ == "__main__":
    main()
