"""Honest scenario-level evaluation of ServiceDetector, BM25, Hybrid RAG (independent vs service-reranked), and router."""

import json
import math
from pathlib import Path

from src.agent.service_detector import detect_target_service
from src.agent.telemetry_localizer import localize_from_telemetry
from src.agent.tools import get_vector_store
from src.agent.tools.log_parser import extract_high_signal_query
from src.core.config import settings
from src.jev.arbiter import jev_arbiter
from src.jev.features import extract_retrieval_signals
from src.rag.bm25 import BM25Scorer
from src.rag.retriever import RunbookRetriever

EPISODES_PATH = Path("data/incident_factory/episodes.jsonl")

FAULT_TO_RUNBOOK_HINT: dict[str, str | None] = {
    "pg_pool_exhaustion": "postgresql_pool_exhaustion",
    "pg_lock_contention": None,
    "pg_latency_spike": None,
    "pg_dependency_down": "postgresql_connection_refused",
    "pg_connection_reset": None,
    "pg_schema_drift": None,
    "redis_oom_maxmemory": "redis_oom_maxmemory",
    "redis_latency_spike": None,
    "redis_dependency_down": "redis_docker_localhost_econnrefused",
    "redis_connection_reset": None,
    "nginx_502_upstream_down": "nginx_502_bad_gateway",
    "nginx_504_gateway_timeout": "nginx_504_gateway_timeout",
    "nginx_413_payload_too_large": "nginx_413_request_entity_too_large",
    "dual_fault_pg_redis": None,
    "healthy_baseline": None,
    "healthy_benign_warning": None,
}


def wilson_ci(successes: int, total: int, z_score: float = 1.96) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (low, high) for a binomial proportion."""
    if total == 0:
        return 0.0, 0.0
    phat = successes / total
    denom = 1.0 + (z_score**2) / total
    center = (phat + (z_score**2) / (2.0 * total)) / denom
    half = (z_score * math.sqrt((phat * (1.0 - phat) + (z_score**2) / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _service_from_runbook(source_file: str) -> str:
    return source_file.split("_", 1)[0].lower() if source_file else "unknown"


def _load_unique_manifested_scenarios() -> tuple[list[dict], int]:
    """Keep 1 episode per unique fault_type and drop episodes where the injected fault did not manifest."""
    raw = [json.loads(line) for line in EPISODES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen: set[str] = set()
    kept: list[dict] = []
    dropped = 0
    for ep in raw:
        if ep["fault_type"] in seen:
            continue
        if not ep.get("fault_manifested", True):
            dropped += 1
            print(f"[SKIP unmanifested] {ep['episode_id']} ({ep['fault_type']}): http={ep['probe']['status_code']}")
            continue
        seen.add(ep["fault_type"])
        kept.append(ep)
    return kept, dropped


def _eval_mode(
    label: str,
    episodes: list[dict],
    bm25: BM25Scorer,
    retriever: RunbookRetriever,
    use_extractor: bool,
    use_service_rerank: bool,
    use_telemetry_l1: bool = False,
) -> None:
    total_inc = sum(1 for ep in episodes if ep["is_incident"])
    classic_l1 = 0
    bm25_l1 = 0
    rag_l1 = 0
    rag_l3 = 0
    l3_total = 0
    fast_cnt = 0
    false_fast = 0
    no_rb_total = 0

    for ep in episodes:
        raw_log = str(ep["raw_log"])
        query = extract_high_signal_query(raw_log) if use_extractor else raw_log
        gt_svc = str(ep["root_service"])
        hint = FAULT_TO_RUNBOOK_HINT.get(ep["fault_type"])

        text_svc = detect_target_service(raw_log)
        det_svc = (
            localize_from_telemetry(ep.get("telemetry_delta"), fallback_service=text_svc).root_service
            if use_telemetry_l1
            else text_svc
        )
        bm25_res = bm25.score(query)
        bm25_src = str(bm25_res[0].get("metadata", {}).get("source_file", "")) if bm25_res else ""

        rag_res = retriever.retrieve(
            query=query,
            n_results=2,
            preferred_service=det_svc if use_service_rerank else None,
        )
        matches = list(rag_res.get("matches") or [])
        rag_src = str(matches[0].get("source_file", "")) if matches else ""

        signals = extract_retrieval_signals(query, matches, detected_service=det_svc)
        dec = jev_arbiter.route([], signals)

        if ep["is_incident"]:
            if det_svc == gt_svc:
                classic_l1 += 1
            if _service_from_runbook(bm25_src) == gt_svc:
                bm25_l1 += 1
            if _service_from_runbook(rag_src) == gt_svc:
                rag_l1 += 1
            if hint is not None:
                l3_total += 1
                if hint in rag_src:
                    rag_l3 += 1

        if hint is None:
            no_rb_total += 1
            if dec.route == "FAST_PATH":
                false_fast += 1
        if dec.route == "FAST_PATH":
            fast_cnt += 1

    print(f"\n=== {label} (unique scenarios n={len(episodes)}, faults={total_inc}, thr={settings.jev_confidence_threshold}) ===")
    l1_label = "L1 Telemetry+Topology" if use_telemetry_l1 else "L1 ServiceDetector (text)"
    for name, ok, tot in (
        (l1_label, classic_l1, total_inc),
        ("L1 BM25-only (independent)", bm25_l1, total_inc),
        ("L1 Hybrid RAG", rag_l1, total_inc),
        ("L3 Exact runbook Top-1", rag_l3, l3_total),
        ("Router FALSE_FAST (no-rb)", false_fast, no_rb_total),
    ):
        lo, hi = wilson_ci(ok, tot)
        print(f"  {name:<30}: {ok:>2}/{tot:<2} = {ok / max(1, tot):.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    print(f"  {'Router FAST_PATH coverage':<30}: {fast_cnt:>2}/{len(episodes):<2}")


def main() -> None:
    """Compare baselines strictly on unique manifested scenarios (no repeat inflation, no label leak)."""
    episodes, dropped = _load_unique_manifested_scenarios()
    print(f"Loaded {len(episodes)} unique manifested scenarios (dropped {dropped} unmanifested).")
    store = get_vector_store()
    retriever = RunbookRetriever(store=store)
    bm25 = BM25Scorer()
    bm25.fit(store.get_all_chunks())

    _eval_mode("1. Raw telemetry (no leak)", episodes, bm25, retriever, use_extractor=False, use_service_rerank=False)
    _eval_mode("2. + ErrorLineExtractor", episodes, bm25, retriever, use_extractor=True, use_service_rerank=False)
    _eval_mode("3. + ErrorLineExtractor + Text Service-Aware Rerank", episodes, bm25, retriever, use_extractor=True, use_service_rerank=True)
    _eval_mode("4. + ErrorLineExtractor + RED Telemetry L1 + Service-Aware Rerank", episodes, bm25, retriever, use_extractor=True, use_service_rerank=True, use_telemetry_l1=True)


if __name__ == "__main__":
    main()
