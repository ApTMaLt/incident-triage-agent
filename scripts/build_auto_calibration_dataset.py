"""Automated, zero-leakage calibration dataset builder from public StackExchange error posts.

Fetches real infrastructure error questions (CC BY-SA, read-only public API, cached in
gitignored ``data/external/se_calibration/``), strictly EXCLUDES all StackOverflow IDs
already referenced in ``data/runbooks/*.md`` to prevent train/test leakage, assigns
independent oracle labels via ``match_distinctive_signature()`` (never using router scores
or cosine similarity), embeds questions and runbooks with the active FastEmbed encoder,
and evaluates ``scripts/calibrate_real_incidents.py`` on strict ``time`` and ``group`` splits.
"""

from __future__ import annotations

import argparse
import gzip
import html
import json
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from scripts.calibrate_real_incidents import calibrate
from src.agent.signature_matcher import extract_error_signature, match_distinctive_signature
from src.agent.tools.log_parser import extract_high_signal_query, strip_transport_wrappers
from src.core.config import settings
from src.core.sanitizer import sanitize_log
from src.jev.features import _canonical_service

SE_API_URL = "https://api.stackexchange.com/2.3/search/advanced"
CACHE_DIR = Path("data/external/se_calibration")
RAW_CACHE_PATH = CACHE_DIR / "se_raw_questions.jsonl"
DEFAULT_OUT_JSONL = Path("data/real_incidents_se.jsonl")
DEFAULT_REPORT_JSON = Path("data/incident_factory/se_calibration_report.json")
SERVICES = ("postgresql", "redis", "nginx", "docker", "kubernetes", "kafka")

_SO_ID_RE = re.compile(r"stackoverflow\.com/questions/(\d+)|StackOverflow #(\d+)", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def extract_excluded_so_ids(runbooks_dir: Path = Path("data/runbooks")) -> set[int]:
    """Collect every StackOverflow question ID already cited in data/runbooks/*.md."""
    excluded: set[int] = set()
    for path in runbooks_dir.glob("*.md"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        for m in _SO_ID_RE.findall(text):
            excluded.add(int(m[0] or m[1]))
    return excluded


def _strip_html(raw: str) -> str:
    return _WS_RE.sub(" ", html.unescape(_HTML_TAG_RE.sub(" ", raw or ""))).strip()


def _fetch_se_page(tag: str, sort: str, pagesize: int = 100) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode(
        {
            "order": "desc",
            "sort": sort,
            "tagged": tag,
            "q": "error",
            "accepted": "True",
            "site": "stackoverflow",
            "pagesize": str(pagesize),
            "filter": "withbody",
        }
    )
    url = f"{SE_API_URL}?{params}"
    curl_bin = shutil.which("curl") or shutil.which("curl.exe")
    if curl_bin:
        proc = subprocess.run(
            [
                curl_bin,
                "-L",
                "--compressed",
                "--fail",
                "--retry",
                "3",
                "--retry-delay",
                "2",
                "--connect-timeout",
                "15",
                "--max-time",
                "45",
                "-sS",
                "-A",
                "incident-triage-agent/calibration-builder",
                url,
            ],
            capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"curl SE API failed ({proc.returncode}) for {tag}/{sort}")
        raw = proc.stdout
    else:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "incident-triage-agent/calibration-builder",
                "Accept-Encoding": "gzip",
            },
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = resp.read()
    try:
        data = json.loads(gzip.decompress(raw).decode("utf-8"))
    except OSError:
        data = json.loads(raw.decode("utf-8"))
    backoff = int(data.get("backoff") or 0)
    if backoff > 0:
        time.sleep(min(backoff, 15))
    return list(data.get("items") or [])


def fetch_or_load_questions(
    *,
    excluded_ids: set[int],
    services: tuple[str, ...] = SERVICES,
    refresh: bool = False,
) -> list[dict[str, Any]]:
    """Fetch fresh real SO questions once and cache sanitized records in gitignored storage."""
    if RAW_CACHE_PATH.exists() and not refresh:
        return [
            json.loads(line)
            for line in RAW_CACHE_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    seen_ids: set[int] = set(excluded_ids)
    kept: list[dict[str, Any]] = []
    skipped_existing = 0

    for svc in services:
        for sort in ("votes", "creation"):
            items = _fetch_se_page(svc, sort=sort, pagesize=100)
            for item in items:
                qid = int(item.get("question_id") or 0)
                if not qid:
                    continue
                if qid in excluded_ids:
                    skipped_existing += 1
                    continue
                if qid in seen_ids:
                    continue
                seen_ids.add(qid)
                title = _strip_html(str(item.get("title") or ""))
                body = _strip_html(str(item.get("body") or ""))[:1500]
                full_text = sanitize_log(f"{title}\n{body}")
                ts = datetime.fromtimestamp(int(item.get("creation_date") or 0), tz=timezone.utc).isoformat()
                kept.append(
                    {
                        "source": "stackoverflow",
                        "question_id": qid,
                        "service": svc,
                        "timestamp": ts,
                        "score": int(item.get("score") or 0),
                        "title": sanitize_log(title)[:240],
                        "raw_log": full_text[:1800],
                    }
                )
            time.sleep(0.35)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with RAW_CACHE_PATH.open("w", encoding="utf-8") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Fetched {len(kept)} fresh StackOverflow questions (excluded {skipped_existing} matching runbook SO IDs).")
    return kept


def _load_runbooks_by_service(runbooks_dir: Path = Path("data/runbooks")) -> dict[str, list[dict[str, Any]]]:
    by_svc: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(runbooks_dir.glob("*.md")):
        prefix = path.stem.split("_")[0]
        svc = _canonical_service(prefix)
        if not svc:
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        sig = extract_error_signature(content) or path.stem.replace("_", " ")
        by_svc.setdefault(svc, []).append(
            {
                "source_file": path.name,
                "service": svc,
                "content": content,
                "symptom_text": f"{svc} {sig}",
            }
        )
    return by_svc


def _unit_matrix(vectors: list[list[float]]) -> np.ndarray:
    mat = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    return mat / norms


def build_dataset(
    *,
    out_jsonl: Path = DEFAULT_OUT_JSONL,
    report_json: Path = DEFAULT_REPORT_JSON,
    refresh: bool = False,
) -> dict[str, Any]:
    excluded_ids = extract_excluded_so_ids()
    questions = fetch_or_load_questions(excluded_ids=excluded_ids, refresh=refresh)
    runbooks_by_svc = _load_runbooks_by_service()

    # Keep only services present in both runbook catalog and fetched questions.
    active_services = [s for s in SERVICES if s in runbooks_by_svc]
    flat_rbs: list[dict[str, Any]] = []
    rb_index_by_svc: dict[str, list[int]] = {}
    for svc in active_services:
        for rb in runbooks_by_svc[svc]:
            rb_index_by_svc.setdefault(svc, []).append(len(flat_rbs))
            flat_rbs.append(rb)

    # Embed runbooks and stripped queries with the active production FastEmbed model.
    from src.rag.vector_store import VectorStoreManager

    store = VectorStoreManager()
    rb_texts = [rb["symptom_text"] for rb in flat_rbs]
    q_texts = [
        strip_transport_wrappers(extract_high_signal_query(q["raw_log"])) or q["title"]
        for q in questions
    ]
    print(f"Embedding {len(rb_texts)} runbooks + {len(q_texts)} fresh questions with {settings.embedding_model}...")
    rb_mat = _unit_matrix(store.generate_embeddings(rb_texts))
    q_mat = _unit_matrix(store.generate_embeddings(q_texts, is_query=True))

    rows: list[dict[str, Any]] = []
    skipped_ambiguous = 0
    pos_count = 0
    neg_count = 0

    for idx, q in enumerate(questions):
        svc = _canonical_service(q["service"])
        if not svc or svc not in rb_index_by_svc:
            continue
        rb_indices = rb_index_by_svc[svc]
        matched = [
            ri
            for ri in rb_indices
            if match_distinctive_signature(q["raw_log"], flat_rbs[ri]["content"], service=svc)
        ]
        if len(matched) >= 2:
            skipped_ambiguous += 1
            continue

        q_vec = q_mat[idx]
        svc_sims = {ri: float(rb_mat[ri] @ q_vec) for ri in rb_indices}
        if len(matched) == 1:
            target_ri = matched[0]
            label = 1
            pos_count += 1
        else:
            # Hard same-service negative: pair against the closest unrelated runbook of the SAME service!
            target_ri = max(svc_sims, key=lambda ri: svc_sims[ri])
            label = 0
            neg_count += 1

        target_rb = flat_rbs[target_ri]
        pos_sim = svc_sims[target_ri]
        other_sims = [sim for ri, sim in svc_sims.items() if ri != target_ri]
        neg_sim = max(other_sims) if other_sims else 0.0

        rows.append(
            {
                "source": "stackoverflow_auto_oracle",
                "question_id": q["question_id"],
                "timestamp": q["timestamp"],
                "group": f"{svc}:{target_rb['source_file']}",
                "service": svc,
                "runbook_source": target_rb["source_file"],
                "raw_log": q["raw_log"][:500],
                "label": label,
                "pos_sim": round(pos_sim, 4),
                "neg_sim": round(neg_sim, 4),
                "service_mismatch": 0,
            }
        )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    cal_time = calibrate(rows, split_mode="time", dev_ratio=0.6) if len(rows) >= 2 else {}
    cal_group = calibrate(rows, split_mode="group", dev_ratio=0.6) if len(rows) >= 2 else {}
    report = {
        "source": "stackoverflow_public_api_cc_by_sa",
        "embedding_model": settings.embedding_model,
        "excluded_runbook_so_ids": len(excluded_ids),
        "fetched_fresh_questions": len(questions),
        "skipped_ambiguous_multi_match": skipped_ambiguous,
        "dataset_total": len(rows),
        "dataset_positives": pos_count,
        "dataset_hard_negatives": neg_count,
        "calibration_time_split": cal_time,
        "calibration_group_split": cal_group,
    }
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build leak-free automated calibration dataset (StackExchange)")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    args = parser.parse_args()
    build_dataset(out_jsonl=args.output_jsonl, report_json=args.report_json, refresh=args.refresh)
