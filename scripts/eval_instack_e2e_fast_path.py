"""End-to-end evaluation of in_stack_v1 TEST (n=144) through the real src/agent/fast_path.py:run_fast_path().

Uses:
  - SRE-Jev v10.2 (router_model_v9_lora.json, Symptom-Only dense + Full-text BM25 + z_col)
  - Single production corpus data/runbooks/ (with the 3 persistent resource verification-probes)
  - Real IncidentFingerprint + default incomplete_to_assist policy + VerificationProbeGate
  - Optional 1-shot ExemplarMemory (1 TRAIN exemplar per covered scenario, sim >= 0.90)
"""

from __future__ import annotations

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_instack_benchmark import resolve_service_hint  # noqa: E402
from src.agent.fast_path import run_fast_path  # noqa: E402
from src.agent.incident_fingerprint import extract_incident_fingerprint  # noqa: E402
from src.core.config import settings  # noqa: E402
from src.jev.arbiter import SREJevArbiter  # noqa: E402
from src.jev.exemplar_memory import ExemplarMemory  # noqa: E402
from src.rag.bm25 import BM25Scorer  # noqa: E402
from src.rag.runbook_service import runbook_service  # noqa: E402

DEFAULT_EPISODES = REPO_ROOT / "data/external/in_stack_v1/in_stack_v1_episodes.jsonl"
DEFAULT_EMBS = REPO_ROOT / "data/external/in_stack_v1/in_stack_v1_embs.npz"
DEFAULT_SYM_EMBS = REPO_ROOT / "data/external/lora_v1/symptom_only_d_embs.npz"
DEFAULT_MODEL = REPO_ROOT / "data/jev_models/router_model_v9_lora.json"
DEFAULT_RUNBOOKS = REPO_ROOT / "data/runbooks"
DEFAULT_OUT = REPO_ROOT / "benchmarks/results/instack_e2e_fast_path_v10_2.json"


class _PrecomputedStore:
    """Minimal read-only VectorStoreManager shim backed by precomputed LoRA v1 embeddings."""

    def __init__(self, doc_names: list[str], doc_embs: np.ndarray) -> None:
        self.doc_names = doc_names
        self.doc_embs = doc_embs
        self.src_to_idx = {name: i for i, name in enumerate(doc_names)}
        self.embedding_model_name = "Qwen/Qwen3-Embedding-0.6B-LoRA-v1"
        self.embedding_dim = int(doc_embs.shape[1])
        self.current_query_vec: np.ndarray | None = None

    def generate_embeddings(self, texts: list[str], is_query: bool = False, batch_size: int | None = None) -> list[list[float]]:
        if self.current_query_vec is None:
            raise RuntimeError("current_query_vec was not set for episode")
        vec_list = self.current_query_vec.astype(np.float32).tolist()
        return [vec_list for _ in texts]

    def get_best_embedding_for_source(self, source_file: str, query_embedding: list[float] | None = None) -> list[float] | None:
        idx = self.src_to_idx.get(source_file)
        if idx is None:
            return None
        return self.doc_embs[idx].astype(np.float32).tolist()


def _load_runbooks(runbooks_dir: Path) -> tuple[list[str], list[dict[str, Any]]]:
    paths = sorted(runbooks_dir.glob("*.md"))
    names = [p.name for p in paths]
    docs: list[dict[str, Any]] = []
    for i, p in enumerate(paths):
        parsed = runbook_service.parse_markdown_file(p)
        content = str(parsed["content"])
        docs.append(
            {
                "id": f"runbook_{parsed['error_type']}_whole",
                "document": content[:1600],
                "content": content,
                "metadata": {
                    "source_file": p.name,
                    "title": parsed["title"],
                    "error_type": parsed["error_type"],
                    "chunk_index": 0,
                    "is_remediation": True,
                },
                "idx": i,
            }
        )
    return names, docs


def _hybrid_search(
    query: str,
    q_vec: np.ndarray,
    *,
    doc_names: list[str],
    doc_embs: np.ndarray,
    docs: list[dict[str, Any]],
    bm25: BM25Scorer,
    preferred_service: str | None,
    rrf_k: int = 60,
    top_k: int = 5,
) -> dict[str, Any]:
    sims = doc_embs @ q_vec
    dense_order = np.argsort(-sims)[:20]
    dense_rank = {int(idx): r + 1 for r, idx in enumerate(dense_order)}

    bm25_hits = bm25.score(query)[:20]
    bm25_rank = {doc_names.index(h["metadata"]["source_file"]): r + 1 for r, h in enumerate(bm25_hits) if h["metadata"]["source_file"] in doc_names}

    pool = set(dense_rank.keys()) | set(bm25_rank.keys())
    scored: list[tuple[float, int]] = []
    for idx in pool:
        rrf = 0.0
        if idx in dense_rank:
            rrf += 1.0 / (rrf_k + dense_rank[idx])
        if idx in bm25_rank:
            rrf += 1.0 / (rrf_k + bm25_rank[idx])
        scored.append((rrf, idx))
    scored.sort(key=lambda x: (-x[0], -float(sims[x[1]])))

    # Match RunbookRetriever preferred_service promotion inside top-5 RRF pool.
    top_slice = scored[:top_k]
    if preferred_service:
        pref = preferred_service.lower().strip()
        if pref and pref not in {"app", "api", "backend", "web", "frontend", "service", "server", "unknown", "none"}:
            promoted = [item for item in top_slice if doc_names[item[1]].lower().startswith(pref)]
            others = [item for item in top_slice if item not in promoted]
            if promoted:
                top_slice = promoted + others

    matches: list[dict[str, Any]] = []
    for rrf, idx in top_slice:
        d = docs[idx]
        matches.append(
            {
                "source_file": doc_names[idx],
                "title": d["metadata"]["title"],
                "content": d["content"],
                "runbook_content": d["content"],
                "rrf_score": float(rrf),
                "bm25_rank": bm25_rank.get(idx),
                "relevance_distance": float(1.0 - float(sims[idx])),
                "cosine_similarity": float(sims[idx]),
            }
        )
    return {"status": "found" if matches else "empty", "matches": matches}


def _evaluate_config(
    *,
    label: str,
    test_eps: list[dict[str, Any]],
    test_vecs: np.ndarray,
    train_eps: list[dict[str, Any]],
    train_vecs: np.ndarray,
    doc_names: list[str],
    doc_embs: np.ndarray,
    docs: list[dict[str, Any]],
    bm25: BM25Scorer,
    service_source: str,
    use_one_shot: bool,
    fp_policy: str,
    probe_policy: str,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        mem = ExemplarMemory(
            path=Path(td) / "mem.db",
            embedding_model="Qwen/Qwen3-Embedding-0.6B-LoRA-v1",
            embedding_dim=int(doc_embs.shape[1]),
        )
        if use_one_shot:
            seeded_scenarios: set[str] = set()
            for ep, vec in zip(train_eps, train_vecs, strict=True):
                gold = str(ep.get("gold_runbook") or "")
                scen = str(ep.get("scenario_id") or "")
                if not gold or ep.get("category") != "covered" or scen in seeded_scenarios:
                    continue
                if ep.get("log_format") != "raw":
                    continue
                seeded_scenarios.add(scen)
                fp = extract_incident_fingerprint(str(ep.get("raw_log") or ""), service=str(ep.get("root_service") or ""))
                mem.add(
                    vec,
                    runbook_source=gold,
                    label=1,
                    service=str(ep.get("root_service") or ""),
                    signature=str(ep.get("raw_log") or "")[:200],
                    fingerprint=fp.to_dict(),
                )

        arbiter = SREJevArbiter(model_path=DEFAULT_MODEL, exemplar_memory=mem)
        settings_obj = SimpleNamespace(
            embedding_model="Qwen/Qwen3-Embedding-0.6B-LoRA-v1",
            jev_enabled=True,
            jev_exemplar_enabled=use_one_shot,
            jev_exemplar_sim_threshold=0.90,
            jev_exemplar_margin=0.05,
            jev_exemplar_normalize_entities=False,
            jev_assist_enabled=True,
            jev_assist_threshold=0.55,
            jev_stage15_enabled=False,
            jev_shadow_mode=False,
            jev_shadow_log_path=str(Path(td) / "shadow.jsonl"),
            jev_audit_sample_rate=0.0,
            jev_fingerprint_policy=fp_policy,
            jev_probe_policy=probe_policy,
            jev_probe_missing_policy="allow",
            jev_probe_enabled=False,  # Offline replay: no live Docker/PG/Redis sockets
        )

        store = _PrecomputedStore(doc_names, doc_embs)

        routes: Counter[str] = Counter()
        fp_tp = fp_wrb = fp_ood = 0
        fa_tp = fa_wrb = fa_ood = 0
        fa_from_incomplete = 0
        fa_from_zcol = 0
        probe_blocked = 0
        cov_n = ood_n = 0

        settings.jev_enabled = True
        settings.jev_exemplar_enabled = use_one_shot
        settings.jev_exemplar_sim_threshold = 0.90
        settings.jev_exemplar_margin = 0.05
        settings.jev_exemplar_normalize_entities = False
        settings.jev_assist_enabled = True
        settings.jev_assist_threshold = 0.55
        settings.jev_stage15_enabled = False
        settings.jev_shadow_mode = False
        settings.jev_fingerprint_policy = fp_policy
        settings.jev_probe_policy = probe_policy
        settings.jev_probe_missing_policy = "allow"
        settings.jev_probe_enabled = False

        with patch("src.agent.tools.get_vector_store", return_value=store):
            for ep, vec in zip(test_eps, test_vecs, strict=True):
                store.current_query_vec = vec
                raw_log = str(ep.get("raw_log") or "")
                gold = str(ep.get("gold_runbook") or "")
                is_cov = bool(gold)
                if is_cov:
                    cov_n += 1
                else:
                    ood_n += 1
                svc_hint = resolve_service_hint(ep, service_source=service_source)
                gate_info: dict[str, Any] = {}

                def _search(query: str, preferred_service: str | None = None, _v: np.ndarray = vec, **_kw: Any) -> dict[str, Any]:
                    return _hybrid_search(
                        query,
                        _v,
                        doc_names=doc_names,
                        doc_embs=doc_embs,
                        docs=docs,
                        bm25=bm25,
                        preferred_service=preferred_service,
                    )

                report, _conf, matches, route = run_fast_path(
                    arbiter,
                    raw_log,
                    svc_hint or None,
                    0.0,
                    search_fn=_search,
                    health_fn=lambda _svc: {"status": "HEALTHY", "host": "127.0.0.1", "port": 0},
                    reranker=None,
                    settings_obj=settings_obj,
                    telemetry_grounded=bool(svc_hint),
                    gate_info=gate_info,
                )
                routes[route] += 1
                if "verification probe blocked" in str(gate_info.get("blocked_reason") or ""):
                    probe_blocked += 1
                top_src = matches[0]["source_file"] if matches else ""
                if route == "FAST_PATH":
                    if is_cov and top_src == gold:
                        fp_tp += 1
                    elif is_cov:
                        fp_wrb += 1
                    else:
                        fp_ood += 1
                elif route == "FAST_ASSIST":
                    if gate_info.get("downgraded_from") == "FAST_PATH":
                        fa_from_incomplete += 1
                    else:
                        fa_from_zcol += 1
                    if is_cov and top_src == gold:
                        fa_tp += 1
                    elif is_cov:
                        fa_wrb += 1
                    else:
                        fa_ood += 1

        return {
            "label": label,
            "service_source": service_source,
            "one_shot": use_one_shot,
            "fp_policy": fp_policy,
            "probe_policy": probe_policy,
            "cov_n": cov_n,
            "ood_n": ood_n,
            "routes": dict(routes),
            "fast_path_tp": fp_tp,
            "fast_path_wrb": fp_wrb,
            "fast_path_ood_fp": fp_ood,
            "fast_assist_tp": fa_tp,
            "fast_assist_wrb": fa_wrb,
            "fast_assist_ood_fp": fa_ood,
            "fa_from_incomplete": fa_from_incomplete,
            "fa_from_zcol": fa_from_zcol,
            "probe_blocked": probe_blocked,
        }


def main() -> int:
    # Align global settings with precomputed LoRA v1 embeddings so the double lock passes cleanly.
    settings.embedding_model = "Qwen/Qwen3-Embedding-0.6B-LoRA-v1"
    settings.embedding_onnx_path = str(REPO_ROOT / "data/external/lora_v1/model_fp16.onnx")
    raw_eps = [json.loads(ln) for ln in DEFAULT_EPISODES.read_text(encoding="utf-8").splitlines() if ln.strip()]
    eps = [e for e in raw_eps if e.get("manifested") and e.get("rollback_ok")]
    q_embs = np.load(DEFAULT_EMBS)["q_embs"].astype(np.float32)
    doc_embs = np.load(DEFAULT_SYM_EMBS)["d_sym"].astype(np.float32)
    doc_names, docs = _load_runbooks(DEFAULT_RUNBOOKS)
    bm25 = BM25Scorer()
    bm25.fit(docs)

    train_idx = [i for i, e in enumerate(eps) if e.get("split") == "train"]
    test_idx = [i for i, e in enumerate(eps) if e.get("split") == "test"]
    train_eps = [eps[i] for i in train_idx]
    train_vecs = q_embs[train_idx]
    test_eps = [eps[i] for i in test_idx]
    test_vecs = q_embs[test_idx]

    configs = [
        ("auto_cold_default", "auto", False, "incomplete_to_assist", "abstain"),
        ("auto_1shot_default", "auto", True, "incomplete_to_assist", "abstain"),
        ("auto_1shot_allow_unav", "auto", True, "incomplete_to_assist", "allow_unavailable"),
        ("oracle_cold_default", "oracle", False, "incomplete_to_assist", "abstain"),
        ("oracle_1shot_default", "oracle", True, "incomplete_to_assist", "abstain"),
        ("oracle_1shot_allow_unav", "oracle", True, "incomplete_to_assist", "allow_unavailable"),
    ]
    results: list[dict[str, Any]] = []
    print(f"in_stack_v1 TEST n={len(test_eps)} (through real run_fast_path + v10.2 + data/runbooks/)\n")
    print(
        f"{'config':24s} | {'FP TP/102':10s} | {'FP W/O':6s} | {'FA TP/102':10s} | {'FA W/O':6s} | "
        f"{'inc/zcol':8s} | {'prb_blk':7s} | {'SLOW+ABST':9s}"
    )
    print("-" * 102)
    for label, svc_src, one_shot, fp_pol, prb_pol in configs:
        res = _evaluate_config(
            label=label,
            test_eps=test_eps,
            test_vecs=test_vecs,
            train_eps=train_eps,
            train_vecs=train_vecs,
            doc_names=doc_names,
            doc_embs=doc_embs,
            docs=docs,
            bm25=bm25,
            service_source=svc_src,
            use_one_shot=one_shot,
            fp_policy=fp_pol,
            probe_policy=prb_pol,
        )
        results.append(res)
        slow_abst = res["routes"].get("SLOW_PATH", 0) + res["routes"].get("SAFE_ABSTAIN", 0)
        print(
            f"{label:24s} | {res['fast_path_tp']:3d}/{res['cov_n']:<3d}   | "
            f"{res['fast_path_wrb']}/{res['fast_path_ood_fp']:<4d} | "
            f"{res['fast_assist_tp']:3d}/{res['cov_n']:<3d}   | "
            f"{res['fast_assist_wrb']}/{res['fast_assist_ood_fp']:<4d} | "
            f"{res['fa_from_incomplete']:2d}/{res['fa_from_zcol']:<5d} | "
            f"{res['probe_blocked']:7d} | {slow_abst:9d}"
        )

    DEFAULT_OUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {DEFAULT_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
