"""Read-only live factory check for SRE-Jev v3 against Stage 1 dev and frozen unseen_v2 (9a393e6)."""

import json

import numpy as np

from src.agent.telemetry_localizer import localize_from_telemetry
from src.agent.tools import get_vector_store
from src.agent.tools.log_parser import extract_high_signal_query, strip_transport_wrappers
from src.jev.arbiter import jev_arbiter
from src.jev.features import V3_SCALAR_FEATURE_COUNT, extract_retrieval_signals
from src.rag.retriever import RunbookRetriever

SPLITS = [
    (
        "stage1_dev",
        "data/incident_factory/episodes.jsonl",
        {
            "pg_pool_exhaustion": "postgresql_pool_exhaustion",
            "redis_oom_maxmemory": "redis_oom_maxmemory",
            "nginx_413_payload_too_large": "nginx_413_request_entity_too_large",
            "nginx_504_gateway_timeout": "nginx_504_gateway_timeout",
            "pg_dependency_down": "postgresql_connection_refused",
            "redis_dependency_down": "redis_docker_localhost_econnrefused",
            "nginx_502_upstream_down": "nginx_502_bad_gateway",
        },
    ),
    (
        "unseen_v2 (frozen 9a393e6)",
        "data/incident_factory/unseen_v2_episodes.jsonl",
        {
            "pg_pool_exhaustion_shared": "postgresql_pool_exhaustion",
            "redis_oom_maxmemory": "redis_oom_maxmemory",
            "nginx_413_payload_too_large": "nginx_413_request_entity_too_large",
        },
    ),
]


def main() -> None:
    """Evaluate active SRE-Jev model read-only on Stage 1 dev and frozen unseen_v2."""
    store = get_vector_store()
    retriever = RunbookRetriever(store=store)
    model = jev_arbiter.active_model
    assert model is not None, "No active Jev model loaded"
    print(f"Active model: {model.version} (dim={model.feature_dim}, tau_hi={model.tau_hi}, tau_lo={model.tau_lo})")

    total_fast = 0
    total_false_fast = 0
    total_covered = 0
    total_covered_fast = 0
    total_abstain = 0
    total_episodes = 0

    for name, path, hints in SPLITS:
        print(f"\n=== {name} ===")
        for line in open(path, encoding="utf-8"):
            ep = json.loads(line)
            if not ep.get("fault_manifested", True):
                continue
            total_episodes += 1
            ft = str(ep["fault_type"])
            hint = hints.get(ft)
            query = strip_transport_wrappers(extract_high_signal_query(str(ep["raw_log"])))
            loc = localize_from_telemetry(ep.get("telemetry_delta"))
            svc = loc.root_service
            tel_grounded = loc.reason not in {"no_telemetry", "healthy_telemetry"}

            res = retriever.retrieve(query=query, n_results=2, preferred_service=svc)
            matches = list(res.get("matches") or [])
            sig = extract_retrieval_signals(query, matches, detected_service=svc, telemetry_grounded=tel_grounded)
            dec = jev_arbiter.route(np.zeros(0, dtype=np.float32), sig)
            top = str(matches[0].get("source_file", "")) if matches else ""
            is_true_hit = bool(hint and hint in top)

            if hint:
                total_covered += 1
                if dec.route == "FAST_PATH" and is_true_hit:
                    total_covered_fast += 1
            if dec.route == "FAST_PATH":
                total_fast += 1
                if not is_true_hit:
                    total_false_fast += 1
            if dec.route == "SAFE_ABSTAIN":
                total_abstain += 1

            print(
                f"  [{ft:<28}] hit={str(is_true_hit):<5} route={dec.route:<12} prob={dec.confidence:.3f} "
                f"({dec.reason:<34}) | dense={sig.top1_dense_sim:.2f} bm25={sig.bm25_is_top1:.0f} "
                f"svc_m={sig.service_match:.0f} mis={sig.service_mismatch:.0f} | {top[:26]}"
            )

    print(
        f"\n=== SUMMARY (v3 live factory check, dim={V3_SCALAR_FEATURE_COUNT}) ===\n"
        f"  Total episodes evaluated   : {total_episodes}\n"
        f"  FAST_PATH fired            : {total_fast}/{total_episodes} (covered true hits: {total_covered_fast}/{total_covered})\n"
        f"  FALSE_FAST (wrong/no-rb)   : {total_false_fast}/{max(1, total_fast)}\n"
        f"  SAFE_ABSTAIN safety net    : {total_abstain}/{total_episodes}"
    )


if __name__ == "__main__":
    main()
