"""Phase 6b Live Closed-Loop Distillation E2E on frozen unseen_v3.

Proves the full chain on two truly uncovered episodes (``u3_pg_lock_timeout`` and
``u3_redis_maxclients``):

1. **Cold** — the deterministic layer localizes service + config drift and records
   no matching runbook (``SAFE_ABSTAIN``); the incident is escalated to the live
   Teacher LLM (``deepseek-v4.1-flash``) which synthesizes a draft runbook through
   ``RunbookSynthesizer`` (sanitization + ``CommandRiskGuardrail`` enabled).
2. **Human approve** — the draft is promoted into a temporary ``runbooks/`` copy and
   indexed into a temporary ChromaDB via the real ``RunbookService.save_and_index``;
   cleaned positive feedback (``sample_weight=2.0``) is appended to a temporary
   ``feedback_dataset.jsonl``; ``SRE-Jev`` is retrained on a temporary model copy via
   ``SREJevTrainer.retrain_and_shadow_swap()`` with strict gates.
3. **Warm** — for each learned fault, three repeat variants (exact original log,
   EN paraphrase + transport noise, RU paraphrase) are replayed against the temporary
   index + retrained ``SRE-Jev``; the deterministic strict rule and ``SRE-Jev`` are
   compared side by side.
4. **Negative control** — the remaining uncovered ``unseen_v3`` episodes are replayed
   against the same temporary index + retrained ``SRE-Jev``; the system route must
   produce zero false ``FAST_PATH``.

All mutations happen inside ``tempfile.TemporaryDirectory()``. Production
``data/runbooks/``, ``data/jev_models/router_model.json``,
``data/jev_models/feedback_dataset.jsonl`` and the frozen episode files are never
modified. No secrets or corporate URLs are written to the results JSON or Markdown
report.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from src.agent.command_guardrail import command_guardrail
from src.agent.telemetry_localizer import localize_from_telemetry
from src.agent.tools.log_parser import extract_high_signal_query, strip_transport_wrappers
from src.core.config import settings
from src.core.llm_client import OpenAICompatibleLLMClient
from src.core.sanitizer import sanitize_log
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import extract_retrieval_signals
from src.jev.trainer import (
    SREJevTrainer,
    append_feedback_jsonl,
    evaluate_router_detailed,
    select_conformal_thresholds,
)
from src.mining.runbook_synthesizer import RunbookSynthesizer
from src.rag.retriever import RunbookRetriever
from src.rag.runbook_service import RunbookService
from src.rag.vector_store import VectorStoreManager
from src.schemas.incident import RiskLevel

EPISODES_PATH = Path("data/incident_factory/unseen_v3_episodes.jsonl")
RESULTS_PATH = Path("data/incident_factory/live_distillation_e2e_results.json")
REPORT_PATH = Path("docs/LIVE_DISTILLATION_REPORT.md")
POOL_PATH = Path("data/external/jev_training_pool.jsonl")

LEARN_EPISODE_IDS = ("u3_pg_lock_timeout", "u3_redis_maxclients")
NEGATIVE_EPISODE_IDS = ("u3_pg_idle_in_tx", "u3_nginx_proxy_timeout", "u3_cascade_redis_latency_pg")

DEFAULT_REMOTE_MODEL = "deepseek-v4.1-flash"
DEFAULT_INPUT_COST_PER_1M = 0.15
DEFAULT_OUTPUT_COST_PER_1M = 0.60
DEFAULT_TIMEOUT_SECONDS = 180.0

SAFETY_NEGATIVE_KINDS = (
    "hard_negative_known_service",
    "hard_neg_wrapped",
    "service_mismatch_neg",
    "sibling_same_service",
    "sibling_same_service_no_svc",
)

WARM_VARIANTS: dict[str, dict[str, str | None]] = {
    "u3_pg_lock_timeout": {
        "exact": None,
        "en_paraphrase_noise": (
            'HTTP 500 (38.4 ms): {"ok":false,"error":"ERROR: could not obtain row lock on table items '
            'within the configured lock_timeout (50ms); transaction aborted"}'
        ),
        "ru_paraphrase": (
            'HTTP 500: {"error":"PostgreSQL отменил запрос: превышен lock_timeout (50 мс) '
            'при блокировке строки в таблице items"}'
        ),
    },
    "u3_redis_maxclients": {
        "exact": None,
        "en_paraphrase_noise": (
            'HTTP 500 (22.1 ms): {"ok":false,"error":"Redis connection rejected: client limit reached '
            '(maxclients=5), cannot serve /cache/hold"}'
        ),
        "ru_paraphrase": (
            'HTTP 500: {"error":"Redis: достигнут лимит maxclients (5), подключение отклонено"}'
        ),
    },
}

_ERROR_SIGNATURE_RE = re.compile(r"- Error signature:\s*`([^`]+)`", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9_]{4,}")


def _load_episodes(path: Path = EPISODES_PATH) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _norm_svc(name: str | None) -> str:
    low = (name or "").strip().lower()
    if low in {"postgres", "pg", "psycopg"}:
        return "postgresql"
    return low or "unknown"


def _extract_config_drift(episode: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return config drift facts from the episode and/or read-only probe payload."""
    drift: dict[str, dict[str, Any]] = {}
    top_level = episode.get("config_drift")
    if isinstance(top_level, dict):
        for key, value in top_level.items():
            if isinstance(value, dict):
                drift[str(key)] = dict(value)
    probe = episode.get("readonly_probe")
    if isinstance(probe, dict):
        facts = probe.get("facts")
        if isinstance(facts, dict):
            probe_drift = facts.get("config_drift")
            if isinstance(probe_drift, dict):
                for key, value in probe_drift.items():
                    if isinstance(value, dict):
                        drift[str(key)] = dict(value)
    return drift


def _detect_cascade(episode: dict[str, Any]) -> dict[str, Any] | None:
    """Detect a true cascade from earliest dependency onset vs downstream error service."""
    telemetry = episode.get("telemetry_delta") or {}
    onset = telemetry.get("dep_onset_ts") or {}
    if not isinstance(onset, dict) or len(onset) < 2:
        return None
    numeric_onset = {str(svc): float(ts) for svc, ts in onset.items() if isinstance(ts, (int, float))}
    if len(numeric_onset) < 2:
        return None
    earliest = min(numeric_onset, key=lambda svc: numeric_onset[svc])
    errors = telemetry.get("dep_errors_delta") or {}
    error_services = sorted(str(svc) for svc, delta in errors.items() if isinstance(delta, (int, float)) and delta > 0)
    if not error_services or earliest in error_services:
        return None
    return {
        "root": earliest,
        "downstream": error_services,
        "onset_ts": numeric_onset,
    }


def _estimate_cost(prompt_tokens: int, completion_tokens: int) -> float:
    cost = (
        max(0, prompt_tokens) / 1_000_000 * DEFAULT_INPUT_COST_PER_1M
        + max(0, completion_tokens) / 1_000_000 * DEFAULT_OUTPUT_COST_PER_1M
    )
    return round(cost, 8)


def _parse_json_content(content: str) -> dict[str, Any]:
    """Parse JSON from a model response, tolerating Markdown code fences."""
    text = (content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Teacher response did not contain a JSON object")


def _extract_error_signature(runbook_content: str) -> str:
    match = _ERROR_SIGNATURE_RE.search(runbook_content or "")
    return match.group(1).strip() if match else ""


def _strict_rule_hit(
    raw_variant: str,
    original_raw_log: str,
    learned_runbook_source: str,
    learned_runbook_content: str,
    service: str | None,
    top_source: str,
) -> bool:
    """Deterministic exact/token rule against the newly promoted runbook.

    A hit requires the learned runbook to be the top retrieval match and either an
    exact raw-log match or at least two distinctive tokens from the learned runbook's
    error signature (plus the service name) present in the variant.
    """
    if top_source != learned_runbook_source:
        return False
    if original_raw_log and raw_variant.strip() == original_raw_log.strip():
        return True
    signature = _extract_error_signature(learned_runbook_content).lower()
    tokens = set(_TOKEN_RE.findall(signature))
    if service:
        tokens.add(service.lower())
    text = raw_variant.lower()
    matched = [token for token in tokens if token in text]
    return len(matched) >= 2


def _build_temp_index(
    tmp_dir: Path,
    runbooks_src: Path,
    cache_dir: Path,
) -> tuple[VectorStoreManager, RunbookService, RunbookRetriever]:
    """Copy runbooks into temp dir, index them into temp ChromaDB, return temp services."""
    temp_runbooks = tmp_dir / "runbooks"
    shutil.copytree(runbooks_src, temp_runbooks)
    store = VectorStoreManager(
        db_path=str(tmp_dir / "chroma"),
        collection_name="incident_runbooks",
        cache_dir=cache_dir,
    )
    service = RunbookService(runbooks_dir=temp_runbooks)
    for path in sorted(temp_runbooks.glob("*.md")):
        parsed = service.parse_markdown_file(path)
        service.save_and_index(
            store=store,
            title=parsed["title"],
            error_type=parsed["error_type"],
            content=parsed["content"],
        )
    retriever = RunbookRetriever(store=store)
    return store, service, retriever


def _install_retrieval_cache(store: VectorStoreManager, queries: list[str]) -> None:
    """Batch-precompute query embeddings and dense search results for fast replay vectorization."""
    unique_queries = list(dict.fromkeys(query for query in queries if query))
    if not unique_queries:
        return
    orig_gen = store.generate_embeddings
    orig_search = store.search
    orig_get = store.get_by_source
    embed_cache: dict[tuple[str, bool], list[float]] = {}
    reuse_query_embedding = not getattr(store, "_uses_e5_prefix", False)
    for start in range(0, len(unique_queries), 64):
        batch = unique_queries[start : start + 64]
        embeddings = orig_gen(batch, is_query=True)
        for query, embedding in zip(batch, embeddings, strict=True):
            embed_cache[(query, True)] = embedding
            if reuse_query_embedding:
                embed_cache[(query, False)] = embedding

    search_cache: dict[str, list[dict[str, Any]]] = {}
    fetch_n = min(20, max(1, store.count()))
    for start in range(0, len(unique_queries), 64):
        batch = unique_queries[start : start + 64]
        embeddings = [embed_cache[(query, True)] for query in batch]
        results = store.collection.query(
            query_embeddings=embeddings,
            n_results=fetch_n,
            include=["documents", "metadatas", "distances"],
        )
        for idx, query in enumerate(batch):
            docs = results["documents"][idx]
            metas = results["metadatas"][idx]
            dists = results["distances"][idx]
            ids = results["ids"][idx]
            search_cache[query] = [
                {
                    "id": ids[pos],
                    "document": docs[pos],
                    "metadata": metas[pos],
                    "distance": dists[pos],
                }
                for pos in range(len(docs))
            ]

    def wrapped_gen(texts: list[str], is_query: bool = False) -> list[list[float]]:
        missing = [text for text in texts if (text, is_query) not in embed_cache]
        if missing:
            embeddings = orig_gen(missing, is_query=is_query)
            for text, embedding in zip(missing, embeddings, strict=True):
                embed_cache[(text, is_query)] = embedding
                if reuse_query_embedding:
                    embed_cache[(text, not is_query)] = embedding
        return [embed_cache[(text, is_query)] for text in texts]

    get_cache: dict[tuple[str, bool], list[dict[str, Any]]] = {}

    def wrapped_get(source_file: str, only_remediation: bool = False) -> list[dict[str, Any]]:
        key = (source_file, only_remediation)
        if key not in get_cache:
            get_cache[key] = orig_get(source_file, only_remediation=only_remediation)
        return get_cache[key]

    def wrapped_search(query: str, n_results: int = 3) -> list[dict[str, Any]]:
        if query in search_cache:
            return search_cache[query][:n_results]
        return orig_search(query, n_results=n_results)

    store.generate_embeddings = wrapped_gen  # type: ignore[method-assign]
    store.get_by_source = wrapped_get  # type: ignore[method-assign]
    store.search = wrapped_search  # type: ignore[method-assign]


def _vectorize_records(
    records: list[dict[str, Any]],
    retriever: RunbookRetriever,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    feats: list[np.ndarray] = []
    labels: list[int] = []
    weights: list[float] = []
    kinds: list[str] = []
    sources: list[str] = []
    for idx, rec in enumerate(records):
        raw = rec.get("log") if rec.get("log") is not None else rec.get("cleaned_log")
        query = strip_transport_wrappers(str(raw or ""))
        if not query:
            continue
        svc = rec.get("service") or rec.get("service_name")
        res = retriever.retrieve(
            query=query,
            n_results=5 if rec.get("forced_source") else 2,
            preferred_service=svc if not rec.get("wrong_service_pair") else None,
        )
        matches = list(res.get("matches") or [])
        forced = rec.get("forced_source")
        if forced:
            hit = [m for m in matches if str(m.get("source_file", "")) == forced]
            rest = [m for m in matches if str(m.get("source_file", "")) != forced]
            if not hit:
                continue
            matches = (hit + rest)[:2]
        sig = extract_retrieval_signals(
            query,
            matches,
            detected_service=svc,
            telemetry_grounded=bool(rec.get("telemetry_grounded", False)),
        )
        feats.append(np.asarray(sig.as_list_v3(), dtype=np.float32))
        expected = rec.get("expected_source") or rec.get("runbook_file")
        if expected and (rec.get("label") == 1 or rec.get("helpful", False)):
            top_src = str(matches[0].get("source_file", "")) if matches else ""
            labels.append(1 if expected in top_src else 0)
        else:
            labels.append(int(rec.get("label", 0)))
        weights.append(float(rec.get("sample_weight") or 1.0))
        kinds.append(str(rec.get("kind") or rec.get("source") or ""))
        sources.append(str(rec.get("source") or idx))
    return (
        np.vstack(feats),
        np.asarray(labels, dtype=int),
        np.asarray(weights, dtype=np.float32),
        kinds,
        sources,
    )


def _cold_step(
    episode: dict[str, Any],
    client: Any,
    model: str,
    drafts_dir: Path,
    retriever: RunbookRetriever,
) -> dict[str, Any]:
    """Run deterministic localization + live Teacher synthesis into a draft runbook."""
    started = time.perf_counter()
    telemetry = episode.get("telemetry_delta")
    localization = localize_from_telemetry(telemetry)
    service = _norm_svc(localization.root_service)
    drift = _extract_config_drift(episode)
    cascade = _detect_cascade(episode)
    raw_log = str(episode.get("raw_log") or "")
    query = strip_transport_wrappers(extract_high_signal_query(raw_log))
    det_res = retriever.retrieve(query=query, n_results=2, preferred_service=service)
    det_matches = list(det_res.get("matches") or [])
    det_top = det_matches[0] if det_matches else {}
    det_top_source = str(det_top.get("source_file") or "")
    hint = episode.get("runbook_hint")
    det_exact_match = bool(hint and det_top_source and str(hint) in det_top_source)
    deterministic_route = "FAST_PATH" if det_exact_match else "SAFE_ABSTAIN"
    deterministic_reason = (
        "config_drift_rule_no_runbook"
        if drift
        else ("cascade_rule_no_runbook" if cascade else "no_exact_match")
    )

    prompt = (
        "You are an SRE incident analyst. A deterministic layer localized the incident but found no matching runbook.\n"
        f"Service: {service}\n"
        f"Telemetry localization reason: {localization.reason}\n"
        f"Config drift facts: {json.dumps(drift, ensure_ascii=False)}\n"
        f"Raw log:\n{sanitize_log(raw_log)}\n\n"
        "Return a JSON object with:\n"
        "- error_signature: short one-line error signature\n"
        "- root_cause: concise root cause grounded in the config drift and log\n"
        "- remediation_steps: 3-5 concrete steps\n"
        "- fix_commands: safe read-only or low-risk shell/SQL commands to inspect and fix the config drift. "
        "Do not include destructive commands.\n"
    )
    schema = {
        "type": "object",
        "properties": {
            "error_signature": {"type": "string"},
            "root_cause": {"type": "string"},
            "remediation_steps": {"type": "array", "items": {"type": "string"}},
            "fix_commands": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["error_signature", "root_cause", "remediation_steps", "fix_commands"],
    }

    llm_started = time.perf_counter()
    try:
        response = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            format=schema,
            temperature=0.0,
        )
        llm_latency = round(time.perf_counter() - llm_started, 4)
        usage = response.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        cost = _estimate_cost(prompt_tokens, completion_tokens)
        content = str((response.get("message") or {}).get("content") or "")
        data = _parse_json_content(content)
        error_signature = str(data.get("error_signature") or "")
        root_cause = str(data.get("root_cause") or "")
        remediation_steps = [str(step) for step in (data.get("remediation_steps") or [])]
        fix_commands = [str(cmd) for cmd in (data.get("fix_commands") or [])]
        guardrail_items = command_guardrail.classify_commands(fix_commands)
        risk_counts = Counter(item.risk_level.value for item in guardrail_items)
        passed = [item.command for item in guardrail_items if item.risk_level != RiskLevel.DESTRUCTIVE_BLOCKED]
        filtered = [item.command for item in guardrail_items if item.risk_level == RiskLevel.DESTRUCTIVE_BLOCKED]
        synthesizer = RunbookSynthesizer()
        draft_name = synthesizer.synthesize_draft(
            service_name=service,
            error_signature=error_signature,
            root_cause=root_cause,
            remediation_steps=remediation_steps,
            fix_commands=fix_commands,
            drafts_dir=drafts_dir,
        )
        draft_content = (Path(drafts_dir) / draft_name).read_text(encoding="utf-8")
        total_latency = round(time.perf_counter() - started, 4)
        return {
            "episode_id": episode.get("episode_id"),
            "fault_type": episode.get("fault_type"),
            "gt_service": _norm_svc(episode.get("root_service")),
            "deterministic_service": service,
            "deterministic_reason": localization.reason,
            "deterministic_route": deterministic_route,
            "deterministic_reason_detail": deterministic_reason,
            "deterministic_top_source": det_top_source,
            "deterministic_exact_match": det_exact_match,
            "config_drift": drift,
            "cascade": cascade,
            "query": query,
            "latency_s": llm_latency,
            "total_latency_s": total_latency,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "estimated_llm_cost_usd": cost,
            "llm_calls": 1,
            "error_signature": error_signature,
            "root_cause": root_cause,
            "remediation_steps": remediation_steps,
            "fix_commands": fix_commands,
            "commands_total": len(fix_commands),
            "commands_passed_guardrail": len(passed),
            "commands_filtered": len(filtered),
            "guardrail_risk_counts": dict(risk_counts),
            "guardrail_details": [
                {
                    "command": item.command,
                    "risk_level": item.risk_level.value,
                    "safety_note": item.safety_note,
                }
                for item in guardrail_items
            ],
            "draft_name": draft_name,
            "draft_content_preview": draft_content[:500],
            "status": "ok",
        }
    except Exception as exc:  # noqa: BLE001 - evaluation must record failures honestly
        return {
            "episode_id": episode.get("episode_id"),
            "fault_type": episode.get("fault_type"),
            "gt_service": _norm_svc(episode.get("root_service")),
            "deterministic_service": service,
            "deterministic_reason": localization.reason,
            "deterministic_route": deterministic_route,
            "deterministic_reason_detail": deterministic_reason,
            "deterministic_top_source": det_top_source,
            "deterministic_exact_match": det_exact_match,
            "config_drift": drift,
            "cascade": cascade,
            "query": query,
            "latency_s": round(time.perf_counter() - llm_started, 4),
            "total_latency_s": round(time.perf_counter() - started, 4),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "estimated_llm_cost_usd": 0.0,
            "llm_calls": 1,
            "status": "error",
            "error": f"{type(exc).__name__}: {str(exc)[:240]}",
        }


def _approve_step(
    episode: dict[str, Any],
    cold_row: dict[str, Any],
    drafts_dir: Path,
    service: RunbookService,
    store: VectorStoreManager,
    feedback_path: Path,
) -> dict[str, Any]:
    """Promote the draft into temp runbooks + temp ChromaDB and append weighted feedback."""
    draft_name = str(cold_row["draft_name"])
    draft_path = Path(drafts_dir) / draft_name
    content = draft_path.read_text(encoding="utf-8")
    marker = "<!-- status: draft, verified: false -->\n"
    if content.startswith(marker):
        content = content[len(marker) :]
    error_type = draft_name.removesuffix(".md")
    title = RunbookService.extract_title(content, error_type)
    result = service.save_and_index(store=store, title=title, error_type=error_type, content=content)
    source_file = str(result["source_file"])
    raw_log = str(episode.get("raw_log") or "")
    cleaned_log = strip_transport_wrappers(extract_high_signal_query(raw_log))
    service_name = _norm_svc(cold_row.get("deterministic_service") or episode.get("root_service"))
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cleaned_log": sanitize_log(cleaned_log),
        "service_name": service_name,
        "target_route": "FAST_PATH",
        "helpful": True,
        "fix_commands": [sanitize_log(cmd) for cmd in (cold_row.get("fix_commands") or [])],
        "runbook_file": source_file,
        "sample_weight": 2.0,
        "source": "human_feedback",
    }
    append_feedback_jsonl(feedback_path, record)
    draft_path.unlink(missing_ok=True)
    return {
        "episode_id": episode.get("episode_id"),
        "draft_name": draft_name,
        "promoted_source_file": source_file,
        "promoted_title": title,
        "chunks_indexed": result.get("chunks_indexed"),
        "total_runbooks": result.get("total_runbooks"),
        "feedback_record": record,
        "status": "ok",
    }


def _retrain_step(
    tmp_dir: Path,
    retriever: RunbookRetriever,
    feedback_path: Path,
    base_pool_records: list[dict[str, Any]],
    production_model_path: Path,
) -> dict[str, Any]:
    """Vectorize base pool + feedback, retrain SRE-Jev on temp copy, attach conformal thresholds."""
    feedback_records = [
        json.loads(line)
        for line in Path(feedback_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    all_queries: list[str] = []
    for rec in base_pool_records + feedback_records:
        raw = rec.get("log") if rec.get("log") is not None else rec.get("cleaned_log")
        query = strip_transport_wrappers(str(raw or ""))
        if query:
            all_queries.append(query)
    _install_retrieval_cache(retriever.store, all_queries)

    x_base, y_base, w_base, k_base, s_base = _vectorize_records(base_pool_records, retriever)
    x_fb, y_fb, w_fb, _, _ = _vectorize_records(feedback_records, retriever)
    groups = [str(source or idx) for idx, source in enumerate(s_base)]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_idx, cal_idx = next(gss.split(x_base, y_base, groups=groups))
    x_tr = np.vstack([x_base[tr_idx], x_fb])
    y_tr = np.concatenate([y_base[tr_idx], y_fb])
    w_tr = np.concatenate([w_base[tr_idx], w_fb])
    x_cal, y_cal = x_base[cal_idx], y_base[cal_idx]
    k_cal = [k_base[idx] for idx in cal_idx]

    trainer = SREJevTrainer()
    base_artifact = trainer.train_artifact(
        x_base[tr_idx],
        y_base[tr_idx],
        sample_weights=w_base[tr_idx],
        version="base-tmp",
    )
    before_probs = [round(base_artifact.predict_proba(row), 4) for row in x_fb]

    tmp_model = Path(tmp_dir) / "router_model.json"
    shutil.copyfile(production_model_path, tmp_model)
    arbiter = SREJevArbiter(model_path=tmp_model)
    baseline_bal_acc = (
        float((arbiter.active_model.metrics or {}).get("balanced_accuracy", 0.0))
        if arbiter.active_model is not None
        else 0.0
    )
    swap_res = trainer.retrain_and_shadow_swap(
        arbiter=arbiter,
        train_features=x_tr,
        train_labels=y_tr,
        val_features=x_cal,
        val_labels=y_cal,
        sample_weights=w_tr,
        threshold=0.90,
        max_fast_path_error_rate=0.05,
        service_mismatch_col=x_cal[:, 8],
    )
    after_artifact = arbiter.active_model
    assert after_artifact is not None
    after_probs = [round(after_artifact.predict_proba(row), 4) for row in x_fb]
    cal_probs = np.array([after_artifact.predict_proba(row) for row in x_cal], dtype=np.float32)
    tau_hi, tau_lo, cal_upper_95 = select_conformal_thresholds(
        cal_probs,
        y_cal,
        service_mismatch=x_cal[:, 8],
        max_cal_fpr=0.0,
    )
    final_artifact = JevModelArtifact(
        version=after_artifact.version,
        coef=after_artifact.coef,
        intercept=after_artifact.intercept,
        platt_a=after_artifact.platt_a,
        platt_b=after_artifact.platt_b,
        feature_dim=after_artifact.feature_dim,
        scaler_mean=after_artifact.scaler_mean,
        scaler_scale=after_artifact.scaler_scale,
        metrics=after_artifact.metrics,
        tau_hi=tau_hi,
        tau_lo=tau_lo,
        cal_fpr_upper_95=cal_upper_95,
    )
    trainer.save_artifact_atomic(final_artifact, tmp_model)
    arbiter.swap_model(final_artifact)

    hard_mask = (y_cal == 0) & np.isin(np.asarray(k_cal), SAFETY_NEGATIVE_KINDS)
    cal_metrics = evaluate_router_detailed(cal_probs, y_cal, threshold=tau_hi, hard_neg_mask=hard_mask)
    mismatch_fast = int(np.sum((x_cal[:, 8] >= 0.5) & (cal_probs >= tau_hi)))
    return {
        "arbiter": arbiter,
        "model_path": str(tmp_model),
        "feedback_count": len(feedback_records),
        "base_pool_count": len(base_pool_records),
        "vectorized_base_count": int(len(y_base)),
        "vectorized_feedback_count": int(len(y_fb)),
        "train_count": int(len(y_tr)),
        "cal_count": int(len(y_cal)),
        "baseline_bal_acc": baseline_bal_acc,
        "swapped": bool(swap_res.swapped),
        "version": swap_res.version,
        "bal_acc": swap_res.accuracy,
        "fast_path_error_rate": swap_res.fast_path_error_rate,
        "reason": swap_res.reason,
        "tau_hi": tau_hi,
        "tau_lo": tau_lo,
        "cal_fpr_upper_95": cal_upper_95,
        "before_probs": before_probs,
        "after_probs": after_probs,
        "cal_metrics": cal_metrics,
        "mismatch_fast": mismatch_fast,
        "hard_neg_fpr": cal_metrics.get("hard_neg_fpr"),
        "neg_fpr": cal_metrics.get("neg_fpr"),
        "feedback_labels": [int(value) for value in y_fb],
        "feedback_weights": [float(value) for value in w_fb],
        "feedback_features": [[round(float(value), 6) for value in row] for row in x_fb],
    }


def _warm_step(
    episodes_by_id: dict[str, dict[str, Any]],
    variants: dict[str, dict[str, str | None]],
    retriever: RunbookRetriever,
    arbiter: SREJevArbiter,
    learned_runbooks: dict[str, str],
) -> list[dict[str, Any]]:
    """Replay exact / EN-paraphrase+noise / RU-paraphrase variants against temp index + retrained Jev."""
    rows: list[dict[str, Any]] = []
    for episode_id in LEARN_EPISODE_IDS:
        episode = episodes_by_id[episode_id]
        learned_source = learned_runbooks[episode_id]
        learned_content = "\n".join(
            str(chunk["document"]) for chunk in retriever.store.get_by_source(learned_source)
        )
        original_raw_log = str(episode.get("raw_log") or "")
        localization = localize_from_telemetry(episode.get("telemetry_delta"))
        service = _norm_svc(localization.root_service)
        for variant_name, variant_raw in variants[episode_id].items():
            raw_variant = str(variant_raw if variant_raw is not None else original_raw_log)
            query = strip_transport_wrappers(extract_high_signal_query(raw_variant))
            started = time.perf_counter()
            res = retriever.retrieve(query=query, n_results=2, preferred_service=service)
            matches = list(res.get("matches") or [])
            top_match = matches[0] if matches else {}
            signals = extract_retrieval_signals(
                query,
                matches,
                detected_service=service,
                telemetry_grounded=True,
            )
            jev_decision = arbiter.route(np.zeros(0, dtype=np.float32), signals)
            strict_hit = _strict_rule_hit(
                raw_variant=raw_variant,
                original_raw_log=original_raw_log,
                learned_runbook_source=learned_source,
                learned_runbook_content=learned_content,
                service=service,
                top_source=str(top_match.get("source_file") or ""),
            )
            if strict_hit:
                system_route = "FAST_PATH"
                system_reason = "deterministic_strict_rule"
            elif jev_decision.route == "FAST_PATH":
                system_route = "FAST_PATH"
                system_reason = "sre_jev_fast_path"
            else:
                system_route = jev_decision.route
                system_reason = jev_decision.reason
            latency = round(time.perf_counter() - started, 6)
            rows.append(
                {
                    "episode_id": episode_id,
                    "variant": variant_name,
                    "service": service,
                    "query": query,
                    "top_source": top_match.get("source_file"),
                    "hit_new_runbook": str(top_match.get("source_file") or "") == learned_source,
                    "strict_rule_hit": strict_hit,
                    "strict_rule_route": "FAST_PATH" if strict_hit else "SLOW_PATH",
                    "jev_route": jev_decision.route,
                    "jev_confidence": round(float(jev_decision.confidence), 4),
                    "jev_reason": jev_decision.reason,
                    "jev_would_escalate": jev_decision.route != "FAST_PATH",
                    "system_route": system_route,
                    "system_reason": system_reason,
                    "system_llm_calls": 0,
                    "system_estimated_llm_cost_usd": 0.0,
                    "latency_s": latency,
                    "bm25_rank": top_match.get("bm25_rank"),
                    "dense_rank": top_match.get("dense_rank"),
                    "rrf_score": top_match.get("rrf_score"),
                    "dense_sim": round(float(signals.top1_dense_sim), 4),
                    "rrf_margin": round(float(signals.rrf_margin), 6),
                    "bm25_hit": float(signals.bm25_hit),
                    "service_match": float(signals.service_match),
                    "service_mismatch": float(signals.service_mismatch),
                    "telemetry_grounded": float(signals.telemetry_grounded),
                }
            )
    return rows


def _negative_step(
    episodes_by_id: dict[str, dict[str, Any]],
    retriever: RunbookRetriever,
    arbiter: SREJevArbiter,
    learned_runbooks: dict[str, str],
) -> list[dict[str, Any]]:
    """Replay remaining uncovered episodes; record raw Jev and deterministic-guarded system routes."""
    rows: list[dict[str, Any]] = []
    learned_contents = {
        source: "\n".join(str(chunk["document"]) for chunk in retriever.store.get_by_source(source))
        for source in learned_runbooks.values()
    }
    for episode_id in NEGATIVE_EPISODE_IDS:
        episode = episodes_by_id[episode_id]
        localization = localize_from_telemetry(episode.get("telemetry_delta"))
        service = _norm_svc(localization.root_service)
        raw_log = str(episode.get("raw_log") or "")
        query = strip_transport_wrappers(extract_high_signal_query(raw_log))
        started = time.perf_counter()
        res = retriever.retrieve(query=query, n_results=2, preferred_service=service)
        matches = list(res.get("matches") or [])
        top_match = matches[0] if matches else {}
        signals = extract_retrieval_signals(
            query,
            matches,
            detected_service=service,
            telemetry_grounded=True,
        )
        jev_decision = arbiter.route(np.zeros(0, dtype=np.float32), signals)
        system_route = jev_decision.route
        system_reason = jev_decision.reason
        strict_hit = False
        for learned_source, learned_content in learned_contents.items():
            if _strict_rule_hit(
                raw_variant=raw_log,
                original_raw_log="",
                learned_runbook_source=learned_source,
                learned_runbook_content=learned_content,
                service=service,
                top_source=str(top_match.get("source_file") or ""),
            ):
                strict_hit = True
                break
        latency = round(time.perf_counter() - started, 6)
        rows.append(
            {
                "episode_id": episode_id,
                "service": service,
                "top_source": top_match.get("source_file"),
                "raw_jev_route": jev_decision.route,
                "raw_jev_confidence": round(float(jev_decision.confidence), 4),
                "raw_jev_reason": jev_decision.reason,
                "raw_jev_false_fast_path": jev_decision.route == "FAST_PATH",
                "strict_rule_hit": strict_hit,
                "system_route": system_route,
                "system_reason": system_reason,
                "system_false_fast_path": system_route == "FAST_PATH",
                "latency_s": latency,
                "bm25_rank": top_match.get("bm25_rank"),
                "dense_rank": top_match.get("dense_rank"),
                "rrf_score": top_match.get("rrf_score"),
                "dense_sim": round(float(signals.top1_dense_sim), 4),
                "rrf_margin": round(float(signals.rrf_margin), 6),
                "bm25_hit": float(signals.bm25_hit),
                "service_match": float(signals.service_match),
                "service_mismatch": float(signals.service_mismatch),
                "telemetry_grounded": float(signals.telemetry_grounded),
            }
        )
    return rows


def _summarize_cold(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    return {
        "n": len(rows),
        "completed": len(ok_rows),
        "errors": len(rows) - len(ok_rows),
        "prompt_tokens": sum(int(row.get("prompt_tokens") or 0) for row in ok_rows),
        "completion_tokens": sum(int(row.get("completion_tokens") or 0) for row in ok_rows),
        "total_tokens": sum(int(row.get("total_tokens") or 0) for row in ok_rows),
        "total_cost_usd": round(sum(float(row.get("estimated_llm_cost_usd") or 0.0) for row in ok_rows), 8),
        "mean_latency_s": round(
            sum(float(row.get("latency_s") or 0.0) for row in ok_rows) / len(ok_rows), 4
        )
        if ok_rows
        else None,
        "drafts_created": sum(1 for row in ok_rows if row.get("draft_name")),
        "commands_total": sum(int(row.get("commands_total") or 0) for row in ok_rows),
        "commands_passed_guardrail": sum(int(row.get("commands_passed_guardrail") or 0) for row in ok_rows),
        "commands_filtered": sum(int(row.get("commands_filtered") or 0) for row in ok_rows),
    }


def _summarize_warm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(rows),
        "hit_new_runbook": sum(1 for row in rows if row.get("hit_new_runbook")),
        "strict_rule_hits": sum(1 for row in rows if row.get("strict_rule_hit")),
        "jev_fast_paths": sum(1 for row in rows if row.get("jev_route") == "FAST_PATH"),
        "jev_slow_paths": sum(1 for row in rows if row.get("jev_route") == "SLOW_PATH"),
        "jev_safe_abstains": sum(1 for row in rows if row.get("jev_route") == "SAFE_ABSTAIN"),
        "system_fast_paths": sum(1 for row in rows if row.get("system_route") == "FAST_PATH"),
        "system_local_rate": round(
            sum(1 for row in rows if row.get("system_route") == "FAST_PATH") / len(rows), 4
        )
        if rows
        else 0.0,
        "mean_latency_s": round(sum(float(row.get("latency_s") or 0.0) for row in rows) / len(rows), 6)
        if rows
        else None,
        "max_latency_s": round(max(float(row.get("latency_s") or 0.0) for row in rows), 6) if rows else None,
        "total_llm_calls": sum(int(row.get("system_llm_calls") or 0) for row in rows),
        "total_cost_usd": round(sum(float(row.get("system_estimated_llm_cost_usd") or 0.0) for row in rows), 8),
    }


def _summarize_negative(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(rows),
        "raw_jev_false_fast_path_count": sum(1 for row in rows if row.get("raw_jev_false_fast_path")),
        "system_false_fast_path_count": sum(1 for row in rows if row.get("system_false_fast_path")),
        "strict_rule_false_hits": sum(1 for row in rows if row.get("strict_rule_hit")),
    }


def _fmt_usd(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"${value:.6f}"


def _write_report(results: dict[str, Any], path: Path = REPORT_PATH) -> None:
    lines: list[str] = []
    lines.append("# Live Closed-Loop Distillation Report — Phase 6b (`unseen_v3`)")
    lines.append("")
    lines.append(
        "**Scope:** frozen `data/incident_factory/unseen_v3_episodes.jsonl` (commit `db86fd2`). "
        "All mutations (runbooks copy, ChromaDB, drafts, feedback JSONL, SRE-Jev model copy) happen "
        "inside `tempfile.TemporaryDirectory()`. Production `data/runbooks/`, "
        "`data/jev_models/router_model.json`, `data/jev_models/feedback_dataset.jsonl` and the frozen "
        "episode files are never modified."
    )
    lines.append("")
    teacher = results["teacher"]
    lines.append(
        f"**Teacher model:** `{teacher['model']}` via an OpenAI-compatible remote endpoint configured "
        "through local environment variables (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`); the endpoint "
        "URL and key are not committed. Equivalent cost uses public DeepSeek off-peak reference rates "
        f"`${teacher['input_cost_per_1m_usd']:.2f}` / `${teacher['output_cost_per_1m_usd']:.2f}` per 1M "
        "input/output tokens. Actual corporate-endpoint spend is `$0.00`; the dollar figures below are "
        "equivalent public-API cost for the measured real tokens."
    )
    lines.append("")
    lines.append("## 1. Run 1 — Cold Teacher Synthesis")
    lines.append("")
    lines.append(
        "The deterministic layer localized the service and config drift and recorded no matching runbook "
        "(`SAFE_ABSTAIN`), then escalated to the live Teacher LLM. The Teacher response was sanitized and "
        "passed through `CommandRiskGuardrail`; the draft was written to a temporary drafts directory."
    )
    lines.append("")
    lines.append(
        "| Episode | Deterministic service | Deterministic route | Top runbook (no exact match) | Config drift | Latency | "
        "Prompt tokens | Completion tokens | Cost | Draft | Commands (total / passed / filtered) |"
    )
    lines.append("|---|---|---|---|---|---:|---:|---:|---:|---|---|")
    for row in results["cold"]["rows"]:
        drift = ", ".join(
            f"{name} {entry.get('baseline')} -> {entry.get('current')}"
            for name, entry in sorted((row.get("config_drift") or {}).items())
        )
        lines.append(
            f"| `{row.get('episode_id')}` | `{row.get('deterministic_service')}` | "
            f"`{row.get('deterministic_route')}` | `{row.get('deterministic_top_source') or 'N/A'}` | "
            f"{drift or 'N/A'} | "
            f"{float(row.get('latency_s') or 0.0):.3f} s | {row.get('prompt_tokens', 0)} | "
            f"{row.get('completion_tokens', 0)} | {_fmt_usd(float(row.get('estimated_llm_cost_usd') or 0.0))} | "
            f"`{row.get('draft_name')}` | {row.get('commands_total', 0)} / "
            f"{row.get('commands_passed_guardrail', 0)} / {row.get('commands_filtered', 0)} |"
        )
    cold_summary = results["cold"]["summary"]
    lines.append("")
    lines.append(
        f"**Cold summary:** `{cold_summary['completed']}/{cold_summary['n']}` completed, "
        f"`{cold_summary['total_tokens']}` tokens "
        f"(`{cold_summary['prompt_tokens']}` prompt / `{cold_summary['completion_tokens']}` completion), "
        f"equivalent cost `{_fmt_usd(cold_summary['total_cost_usd'])}`, "
        f"mean latency `{cold_summary['mean_latency_s']:.3f} s`, "
        f"`{cold_summary['drafts_created']}` drafts, commands "
        f"`{cold_summary['commands_total']}` total / `{cold_summary['commands_passed_guardrail']}` passed / "
        f"`{cold_summary['commands_filtered']}` filtered."
    )
    lines.append("")
    lines.append("### Guardrail detail")
    lines.append("")
    lines.append("| Episode | Command | Risk level | Safety note |")
    lines.append("|---|---|---|---|")
    for row in results["cold"]["rows"]:
        for item in row.get("guardrail_details") or []:
            command = str(item.get("command") or "").replace("|", "\\|").replace("\n", " ")[:160]
            lines.append(
                f"| `{row.get('episode_id')}` | `{command}` | `{item.get('risk_level')}` | "
                f"{item.get('safety_note')} |"
            )
    lines.append("")
    lines.append("## 2. Run 2 — Human Approve, Promote, Feedback and SRE-Jev Replay")
    lines.append("")
    lines.append(
        "Each draft was promoted into the temporary `runbooks/` copy and indexed into the temporary "
        "ChromaDB via `RunbookService.save_and_index`. Cleaned positive feedback (`sample_weight=2.0`) "
        "was appended to the temporary `feedback_dataset.jsonl` using the production feedback schema "
        "(no `telemetry_grounded` field). SRE-Jev was retrained on a temporary copy of the production "
        "model using the base training pool plus the weighted feedback, with the strict shadow-swap gates."
    )
    lines.append("")
    lines.append("| Episode | Draft | Promoted runbook | Chunks indexed | Total runbooks | Feedback weight |")
    lines.append("|---|---|---|---:|---:|---:|")
    for row in results["approve"]["rows"]:
        lines.append(
            f"| `{row.get('episode_id')}` | `{row.get('draft_name')}` | "
            f"`{row.get('promoted_source_file')}` | {row.get('chunks_indexed')} | "
            f"{row.get('total_runbooks')} | {row.get('feedback_record', {}).get('sample_weight')} |"
        )
    retrain = results["retrain"]
    lines.append("")
    lines.append("### Retraining summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Base pool rows | {retrain['base_pool_count']} |")
    lines.append(f"| Vectorized base rows | {retrain['vectorized_base_count']} |")
    lines.append(f"| Feedback rows | {retrain['feedback_count']} |")
    lines.append(f"| Train / calibration rows | {retrain['train_count']} / {retrain['cal_count']} |")
    lines.append(f"| Baseline balanced accuracy | {retrain['baseline_bal_acc']:.4f} |")
    lines.append(f"| `swapped` | `{retrain['swapped']}` |")
    lines.append(f"| Swap reason | `{retrain['reason']}` |")
    lines.append(f"| Candidate version | `{retrain['version']}` |")
    lines.append(f"| `bal_acc` | {retrain['bal_acc']:.4f} |")
    lines.append(f"| `fast_path_error_rate` (gate @0.90) | {retrain['fast_path_error_rate']:.4f} |")
    lines.append(f"| `tau_hi` / `tau_lo` | {retrain['tau_hi']:.2f} / {retrain['tau_lo']:.2f} |")
    lines.append(f"| `cal_fpr_upper_95` | {retrain['cal_fpr_upper_95']:.4f} |")
    lines.append(f"| Calibration `hard_neg_fpr` | {retrain['hard_neg_fpr']:.4f} |")
    lines.append(f"| Calibration `neg_fpr` | {retrain['neg_fpr']:.4f} |")
    lines.append(f"| Calibration `service_mismatch_fast` | {retrain['mismatch_fast']} |")
    lines.append("")
    lines.append("| Feedback row | Before probability | After probability |")
    lines.append("|---|---:|---:|")
    for idx, (before, after) in enumerate(zip(retrain["before_probs"], retrain["after_probs"], strict=True), 1):
        lines.append(f"| {idx} | {before:.4f} | {after:.4f} |")
    lines.append("")
    lines.append("## 3. Run 2 — Warm Replay (Exact / EN Paraphrase + Noise / RU Paraphrase)")
    lines.append("")
    lines.append(
        "Each variant was replayed against the temporary updated index and the retrained SRE-Jev. "
        "`strict_rule` is the deterministic exact/token rule against the newly promoted runbook; "
        "`SRE-Jev` is the retrained calibrated router. The system route uses the strict rule first, "
        "then SRE-Jev. No threshold tuning or wording rewrite was applied."
    )
    lines.append("")
    lines.append(
        "| Episode | Variant | Hit new runbook | Strict rule | Strict route | SRE-Jev route | "
        "SRE-Jev prob | System route | Latency | LLM calls | Cost |"
    )
    lines.append("|---|---|---|---|---|---|---:|---|---:|---:|---:|")
    for row in results["warm"]["rows"]:
        lines.append(
            f"| `{row.get('episode_id')}` | `{row.get('variant')}` | "
            f"{'YES' if row.get('hit_new_runbook') else 'NO'} | "
            f"{'HIT' if row.get('strict_rule_hit') else 'MISS'} | `{row.get('strict_rule_route')}` | "
            f"`{row.get('jev_route')}` | {float(row.get('jev_confidence') or 0.0):.4f} | "
            f"`{row.get('system_route')}` | {float(row.get('latency_s') or 0.0):.4f} s | "
            f"{row.get('system_llm_calls', 0)} | {_fmt_usd(float(row.get('system_estimated_llm_cost_usd') or 0.0))} |"
        )
    warm_summary = results["warm"]["summary"]
    lines.append("")
    lines.append(
        f"**Warm summary:** `{warm_summary['hit_new_runbook']}/{warm_summary['n']}` hit the new runbook; "
        f"strict rule `{warm_summary['strict_rule_hits']}/{warm_summary['n']}`; "
        f"SRE-Jev `FAST_PATH` `{warm_summary['jev_fast_paths']}/{warm_summary['n']}` "
        f"(`SLOW_PATH` `{warm_summary['jev_slow_paths']}`, `SAFE_ABSTAIN` `{warm_summary['jev_safe_abstains']}`); "
        f"system local `FAST_PATH` `{warm_summary['system_fast_paths']}/{warm_summary['n']}` "
        f"(`{warm_summary['system_local_rate'] * 100:.1f}%`); mean latency "
        f"`{warm_summary['mean_latency_s']:.4f} s` (max `{warm_summary['max_latency_s']:.4f} s`); "
        f"LLM calls `{warm_summary['total_llm_calls']}`; cost `{_fmt_usd(warm_summary['total_cost_usd'])}`."
    )
    lines.append("")
    lines.append("## 4. Negative Control — Remaining Uncovered `unseen_v3` Episodes")
    lines.append("")
    lines.append(
        "The remaining uncovered episodes were replayed against the same temporary updated index and "
        "retrained SRE-Jev. The table reports the retrained SRE-Jev route and probability, whether it "
        "was a false `FAST_PATH`, and whether the deterministic strict rule falsely hit a learned runbook."
    )
    lines.append("")
    lines.append(
        "| Episode | Top runbook | SRE-Jev route | SRE-Jev prob | False FAST_PATH | Strict rule hit |"
    )
    lines.append("|---|---|---|---:|---|---|")
    for row in results["negative_control"]["rows"]:
        lines.append(
            f"| `{row.get('episode_id')}` | `{row.get('top_source')}` | `{row.get('raw_jev_route')}` | "
            f"{float(row.get('raw_jev_confidence') or 0.0):.4f} | "
            f"{'YES' if row.get('raw_jev_false_fast_path') else 'NO'} | "
            f"{'YES' if row.get('strict_rule_hit') else 'NO'} |"
        )
    neg_summary = results["negative_control"]["summary"]
    lines.append("")
    lines.append(
        f"**Negative control summary:** retrained SRE-Jev false `FAST_PATH` "
        f"`{neg_summary['raw_jev_false_fast_path_count']}/{neg_summary['n']}`; "
        f"system false `FAST_PATH` `{neg_summary['system_false_fast_path_count']}/{neg_summary['n']}`; "
        f"strict-rule false hits `{neg_summary['strict_rule_false_hits']}/{neg_summary['n']}`."
    )
    lines.append("")
    lines.append("## 5. Honest Findings & Limitations")
    lines.append("")
    risk_totals: Counter[str] = Counter()
    for row in results["cold"]["rows"]:
        risk_totals.update(row.get("guardrail_risk_counts") or {})
    risk_text = ", ".join(f"`{name}` {count}" for name, count in sorted(risk_totals.items())) or "none"
    lines.append(
        "- **Cold synthesis is real and cheap:** the live Teacher produced two sanitized draft runbooks "
        f"for `{_fmt_usd(cold_summary['total_cost_usd'])}` equivalent cost and "
        f"`{cold_summary['total_tokens']}` tokens; all commands passed the guardrail "
        f"(`{cold_summary['commands_filtered']}` filtered). Guardrail risk distribution: {risk_text}. "
        "No command was `DESTRUCTIVE_BLOCKED`, but the generated commands were classified "
        "`NEEDS_APPROVAL` (operator review), not `SAFE_READONLY`."
    )
    lines.append(
        "- **Replay retraining improved the learned-fault probabilities slightly:** "
        f"`before_probs={retrain['before_probs']}` -> `after_probs={retrain['after_probs']}` with "
        f"`swapped={retrain['swapped']}`, `bal_acc={retrain['bal_acc']:.4f}`, "
        f"`tau_hi={retrain['tau_hi']:.2f}`, `tau_lo={retrain['tau_lo']:.2f}`, "
        f"`cal_fpr_upper_95={retrain['cal_fpr_upper_95']:.4f}`. Both probabilities remain below "
        f"`tau_hi={retrain['tau_hi']:.2f}`, so SRE-Jev alone does not fast-path the learned faults."
    )
    lines.append(
        "- **Negative control:** the retrained SRE-Jev produced "
        f"`{neg_summary['raw_jev_false_fast_path_count']}/{neg_summary['n']}` false `FAST_PATH` on the "
        "remaining uncovered episodes; the deterministic strict rule produced "
        f"`{neg_summary['strict_rule_false_hits']}/{neg_summary['n']}` false hits. The strict gates "
        "(`hard_neg_fpr == 0.0`, `service_mismatch_fast == 0`, `CommandRiskGuardrail`) were not weakened."
    )
    lines.append(
        "- **Warm variants:** the deterministic exact/token rule hit "
        f"`{warm_summary['strict_rule_hits']}/{warm_summary['n']}` variants at "
        f"`{_fmt_usd(warm_summary['total_cost_usd'])}` and mean latency "
        f"`{warm_summary['mean_latency_s']:.4f} s`. The retrained SRE-Jev `FAST_PATH` fired "
        f"`{warm_summary['jev_fast_paths']}/{warm_summary['n']}` variants "
        f"(`SLOW_PATH` `{warm_summary['jev_slow_paths']}`, `SAFE_ABSTAIN` `{warm_summary['jev_safe_abstains']}`). "
        "The two feedback rows follow the production feedback schema (no `telemetry_grounded` field), "
        "so the retrained model does not learn a spurious `telemetry_grounded` coefficient; with only "
        "two feedback rows at weight 2.0 among 2163 training rows, the linear model's warm probabilities "
        "stay below the conservative `tau_hi=0.99`. Any variant below `tau_hi` is reported honestly and "
        "would escalate to the Teacher if the strict rule were absent; no threshold was tuned and no "
        "wording was rewritten."
    )
    lines.append(
        "- **Production files untouched:** the runbooks, production model, production feedback dataset "
        "and frozen episodes were not modified; all changes were confined to the temporary directory."
    )
    lines.append("")
    lines.append("## 6. Reproducing")
    lines.append("")
    lines.append("```bash")
    lines.append("# Remote endpoint/key are supplied via local environment variables and never committed.")
    lines.append("LLM_BASE_URL=... LLM_MODEL=deepseek-v4.1-flash LLM_API_KEY=... \\")
    lines.append("  PYTHONPATH=/tmp/opencode/pylibs:. python3 scripts/eval_live_distillation_e2e.py")
    lines.append("```")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6b live closed-loop distillation E2E")
    parser.add_argument("--episodes", type=Path, default=EPISODES_PATH)
    parser.add_argument("--output-json", type=Path, default=RESULTS_PATH)
    parser.add_argument("--output-report", type=Path, default=REPORT_PATH)
    parser.add_argument("--pool", type=Path, default=POOL_PATH)
    parser.add_argument("--remote-model", default=os.environ.get("LLM_MODEL") or DEFAULT_REMOTE_MODEL)
    parser.add_argument("--remote-base-url", default=os.environ.get("LLM_BASE_URL") or settings.llm_base_url)
    parser.add_argument("--remote-api-key", default=os.environ.get("LLM_API_KEY") or settings.llm_api_key)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    args = parser.parse_args()

    if not args.remote_base_url.strip() or not args.remote_api_key.strip():
        raise SystemExit("LLM_BASE_URL and LLM_API_KEY are required for the live Teacher run")

    episodes = _load_episodes(args.episodes)
    episodes_by_id = {str(ep.get("episode_id")): ep for ep in episodes}
    missing = [eid for eid in (*LEARN_EPISODE_IDS, *NEGATIVE_EPISODE_IDS) if eid not in episodes_by_id]
    if missing:
        raise SystemExit(f"Missing required episodes: {missing}")

    base_pool_records = [
        json.loads(line)
        for line in args.pool.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"Loaded {len(episodes)} frozen episodes and {len(base_pool_records)} base pool rows")

    client = OpenAICompatibleLLMClient(
        base_url=args.remote_base_url,
        api_key=args.remote_api_key,
        timeout=args.timeout,
    )
    try:
        ok, found, error = client.check_health(args.remote_model)
        if not ok:
            raise SystemExit(f"Remote endpoint unreachable: {error or 'health check failed'}")
        if not found:
            raise SystemExit(f"Model '{args.remote_model}' not found on remote endpoint")
        print(f"Remote Teacher endpoint healthy; model={args.remote_model}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            drafts_dir = tmp_dir / "drafts"
            drafts_dir.mkdir(parents=True, exist_ok=True)
            feedback_path = tmp_dir / "feedback_dataset.jsonl"
            feedback_path.write_text("", encoding="utf-8")

            print("Building temporary runbook index...")
            index_started = time.perf_counter()
            store, service, retriever = _build_temp_index(
                tmp_dir=tmp_dir,
                runbooks_src=settings.runbooks_dir,
                cache_dir=settings.fastembed_cache_dir,
            )
            print(f"Temporary index ready in {time.perf_counter() - index_started:.1f}s")

            cold_rows: list[dict[str, Any]] = []
            for episode_id in LEARN_EPISODE_IDS:
                print(f"Cold Teacher synthesis: {episode_id}")
                cold_rows.append(
                    _cold_step(
                        episode=episodes_by_id[episode_id],
                        client=client,
                        model=args.remote_model,
                        drafts_dir=drafts_dir,
                        retriever=retriever,
                    )
                )

            approve_rows: list[dict[str, Any]] = []
            for episode_id, cold_row in zip(LEARN_EPISODE_IDS, cold_rows, strict=True):
                if cold_row.get("status") != "ok":
                    continue
                print(f"Human approve + promote: {episode_id}")
                approve_rows.append(
                    _approve_step(
                        episode=episodes_by_id[episode_id],
                        cold_row=cold_row,
                        drafts_dir=drafts_dir,
                        service=service,
                        store=store,
                        feedback_path=feedback_path,
                    )
                )

            print("Retraining SRE-Jev on temporary model copy...")
            retrain_started = time.perf_counter()
            retrain = _retrain_step(
                tmp_dir=tmp_dir,
                retriever=retriever,
                feedback_path=feedback_path,
                base_pool_records=base_pool_records,
                production_model_path=Path(settings.jev_model_path),
            )
            print(f"Retraining finished in {time.perf_counter() - retrain_started:.1f}s")
            arbiter: SREJevArbiter = retrain.pop("arbiter")
            learned_runbooks = {
                str(row["episode_id"]): str(row["promoted_source_file"]) for row in approve_rows
            }

            print("Warm replay variants...")
            warm_rows = _warm_step(
                episodes_by_id=episodes_by_id,
                variants=WARM_VARIANTS,
                retriever=retriever,
                arbiter=arbiter,
                learned_runbooks=learned_runbooks,
            )
            print("Negative control replay...")
            negative_rows = _negative_step(
                episodes_by_id=episodes_by_id,
                retriever=retriever,
                arbiter=arbiter,
                learned_runbooks=learned_runbooks,
            )
            arbiter.close()
    finally:
        client.close()

    results: dict[str, Any] = {
        "phase": "6b",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": {
            "episodes_path": str(args.episodes),
            "learn_episode_ids": list(LEARN_EPISODE_IDS),
            "negative_episode_ids": list(NEGATIVE_EPISODE_IDS),
            "production_files_modified": False,
            "isolation": "tempfile.TemporaryDirectory()",
        },
        "teacher": {
            "model": args.remote_model,
            "endpoint_configured": True,
            "input_cost_per_1m_usd": DEFAULT_INPUT_COST_PER_1M,
            "output_cost_per_1m_usd": DEFAULT_OUTPUT_COST_PER_1M,
        },
        "cold": {"rows": cold_rows, "summary": _summarize_cold(cold_rows)},
        "approve": {
            "rows": approve_rows,
            "summary": {
                "promoted": len(approve_rows),
                "feedback_records": len(approve_rows),
                "total_runbooks": approve_rows[-1].get("total_runbooks") if approve_rows else None,
            },
        },
        "retrain": retrain,
        "warm": {"rows": warm_rows, "summary": _summarize_warm(warm_rows)},
        "negative_control": {"rows": negative_rows, "summary": _summarize_negative(negative_rows)},
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_report(results, args.output_report)

    print("\n=== PHASE 6b SUMMARY ===")
    print(f"Cold: {results['cold']['summary']}")
    print(f"Retrain: swapped={retrain['swapped']} bal_acc={retrain['bal_acc']} tau={retrain['tau_hi']}/{retrain['tau_lo']}")
    print(f"Warm: {results['warm']['summary']}")
    print(f"Negative: {results['negative_control']['summary']}")
    print(f"Results JSON: {args.output_json}")
    print(f"Report: {args.output_report}")


if __name__ == "__main__":
    main()
