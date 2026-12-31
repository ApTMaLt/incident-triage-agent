"""Final 4-mode E2E Cost-Cascade comparison for promoted SRE-Jev v4.2 (Qwen3-Embedding-0.6B-Q 1024d).

Compares on frozen ``hard_paraphrase_holdout`` E2E69 (44 pos + 25 disjoint real SO negs):
- deterministic_strict_rule (0/44)
- always_teacher_deepseek (Step 3 live ref: $0.057151 / 45 = $0.001270/query, 14.003 s)
- v3_lr_router (MiniLM-L12 384d, git 952646b)
- v4_1_mlp_rerank_router (MiniLM-L12 384d, git 2c301ab / tag v2.1.0)
- v4_2_qwen3_mlp_rerank_router (Qwen3-0.6B-Q 1024d, promoted, standalone, zero kNN bypass!)

Also verifies cold-start ``unseen_v3`` (n=8) safety with promoted Qwen3 v4.2 (0 false FAST_PATH expected).
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from scripts.research.eval_jev_v4_semantic import (
    _assemble_features,
    _compute_exemplar_features,
    _eval_standalone_arbiter,
)
from src.agent.tools import get_vector_store
from src.agent.tools.log_parser import strip_transport_wrappers
from src.core.config import settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import extract_retrieval_signals
from src.rag.reranker import RunbookReranker
from src.rag.retriever import RunbookRetriever

QWEN_CACHE = Path("data/external/jev_v4_2_qwen3_cache")
MINILM_V41_CACHE = Path("data/external/jev_v4_1_feature_cache.npz")
UNSEEN_V3 = Path("benchmarks/results/unseen_v3_episodes.jsonl")
STEP3_REF = Path("benchmarks/results/step3_teacher_hard_results.json")
OUT_PATH = Path("benchmarks/results/v4_2_cost_cascade_eval.json")


def _load_git_artifact(rev: str) -> JevModelArtifact:
    raw = subprocess.check_output(
        ["git", "show", f"{rev}:data/jev_models/router_model.json"],
        text=True,
        encoding="utf-8",
    )
    return JevModelArtifact.from_dict(json.loads(raw))


def main() -> None:
    step3 = json.loads(STEP3_REF.read_text(encoding="utf-8"))
    ref_n = int(step3.get("summary", {}).get("completed", 45))
    ref_cost_total = float(step3.get("summary", {}).get("total_cost_usd", 0.057151))
    cost_per_llm = ref_cost_total / ref_n if ref_n else 0.001270
    lat_per_llm = float(step3.get("summary", {}).get("mean_latency_sec", 14.003))

    # MiniLM baseline results (v3, v4.1) from v4.1 cache.
    c41 = np.load(MINILM_V41_CACHE, allow_pickle=True)
    m_dev = {k.split("__", 1)[1]: c41[k] for k in c41.files if k.startswith("dev_exp__")}
    m_ho = {k.split("__", 1)[1]: c41[k] for k in c41.files if k.startswith("hard_holdout__")}
    m_pos_q = {str(m_ho["clean_query"][i]) for i in range(len(m_ho["y"])) if int(m_ho["y"][i]) == 1}
    m_e2e = np.array([int(m_ho["y"][i]) == 1 or str(m_ho["clean_query"][i]) not in m_pos_q for i in range(len(m_ho["y"]))], dtype=bool)
    m_ex = _compute_exemplar_features(
        m_ho["emb"], m_ho["service"], m_ho["top1_source"],
        m_dev["emb"], m_dev["y"], m_dev["service"], m_dev["gt_source"],
    )
    v3_art = _load_git_artifact("952646b")
    v41_art = _load_git_artifact("2c301ab")
    v3_res = _eval_standalone_arbiter(
        v3_art, m_ho["x12"][m_e2e, :11], m_ho["y"][m_e2e],
        non_ascii=m_ho["non_ascii"][m_e2e],
        top1_source=m_ho["top1_source"][m_e2e], expected_source=m_ho["gt_source"][m_e2e],
        require_source_match_for_pos=True,
    )
    v41_res = _eval_standalone_arbiter(
        v41_art, _assemble_features(m_ho["x12"][m_e2e], m_ex[m_e2e], m_ho["rerank"][m_e2e], "v4_rerank"), m_ho["y"][m_e2e],
        non_ascii=m_ho["non_ascii"][m_e2e],
        top1_source=m_ho["top1_source"][m_e2e], expected_source=m_ho["gt_source"][m_e2e],
        require_source_match_for_pos=True,
    )

    # Promoted Qwen3 v4.2 results.
    q_dev = dict(np.load(QWEN_CACHE / "dev_exp.npz", allow_pickle=True))
    q_ho = dict(np.load(QWEN_CACHE / "hard_holdout.npz", allow_pickle=True))
    q_pos_q = {str(q_ho["clean_query"][i]) for i in range(len(q_ho["y"])) if int(q_ho["y"][i]) == 1}
    q_e2e = np.array([int(q_ho["y"][i]) == 1 or str(q_ho["clean_query"][i]) not in q_pos_q for i in range(len(q_ho["y"]))], dtype=bool)
    n_e2e = int(q_e2e.sum())
    q_ex = _compute_exemplar_features(
        q_ho["emb"], q_ho["service"], q_ho["top1_source"],
        q_dev["emb"], q_dev["y"], q_dev["service"], q_dev["gt_source"],
    )
    v42_art = JevModelArtifact.from_dict(json.loads(Path(settings.jev_model_path).read_text(encoding="utf-8")))
    t0 = time.perf_counter()
    v42_res = _eval_standalone_arbiter(
        v42_art, _assemble_features(q_ho["x12"][q_e2e], q_ex[q_e2e], q_ho["rerank"][q_e2e], "v4_rerank"), q_ho["y"][q_e2e],
        non_ascii=q_ho["non_ascii"][q_e2e],
        top1_source=q_ho["top1_source"][q_e2e], expected_source=q_ho["gt_source"][q_e2e],
        require_source_match_for_pos=True,
    )
    mlp_ms = (time.perf_counter() - t0) / n_e2e * 1000.0

    def _row(label: str, tp: int, en_tp: int, ru_tp: int, fp: int, router_ms: float) -> dict[str, Any]:
        fast_calls = tp + fp
        llm_calls = n_e2e - fast_calls
        defl = fast_calls / n_e2e * 100.0
        cost = llm_calls * cost_per_llm
        base = n_e2e * cost_per_llm
        mean_lat = (fast_calls * (router_ms / 1000.0) + llm_calls * lat_per_llm) / n_e2e
        return {
            "mode": label,
            "tp_pos": f"{tp}/44",
            "en_ru": f"{en_tp}/{ru_tp}",
            "fp_e2e": fp,
            "fast_path_deflected": fast_calls,
            "llm_calls": llm_calls,
            "deflection_pct": round(defl, 2),
            "est_cost_usd": round(cost, 6),
            "est_savings_pct": round((1.0 - cost / base) * 100.0, 2),
            "est_mean_latency_sec": round(mean_lat, 3),
            "router_overhead_ms": round(router_ms, 2),
        }

    # Measured on CPU: MiniLM retrieval ~15ms, Qwen3-0.6B-Q query ~872ms (956ms on hard_holdout), top-1 rerank ~47ms.
    table = [
        _row("deterministic_strict_rule", 0, 0, 0, 0, 0.10),
        {
            "mode": "always_teacher_deepseek",
            "tp_pos": "44/44",
            "en_ru": "23/21",
            "fp_e2e": 0,
            "fast_path_deflected": 0,
            "llm_calls": n_e2e,
            "deflection_pct": 0.0,
            "est_cost_usd": round(n_e2e * cost_per_llm, 6),
            "est_savings_pct": 0.0,
            "est_mean_latency_sec": round(lat_per_llm, 3),
            "router_overhead_ms": 0.0,
        },
        _row("v3_lr_minilm384", v3_res["tp"], v3_res["en_tp"], v3_res["ru_tp"], v3_res["fp"], 15.1),
        _row("v4_1_mlp_rr_minilm384", v41_res["tp"], v41_res["en_tp"], v41_res["ru_tp"], v41_res["fp"], 62.1),
        _row("v4_2_mlp_rr_qwen3_1024", v42_res["tp"], v42_res["en_tp"], v42_res["ru_tp"], v42_res["fp"], 956.0 + 47.0 + mlp_ms),
    ]

    # Live cold-start unseen_v3 (n=8) check with Qwen3-0.6B-Q + promoted v4.2 artifact.
    u3_rows = [json.loads(ln) for ln in UNSEEN_V3.read_text(encoding="utf-8").splitlines() if ln.strip()]
    store = get_vector_store()
    retriever = RunbookRetriever(store=store)
    reranker = RunbookReranker()
    arb_v42 = SREJevArbiter(model_path=Path(settings.jev_model_path), exemplar_memory=None)
    u3_fast = u3_false_fast = 0
    u3_details: list[dict[str, Any]] = []
    for ep in u3_rows:
        q = strip_transport_wrappers(str(ep.get("raw_log") or ""))
        svc = ep.get("root_service") or ep.get("service")
        ms = list(retriever.retrieve(query=q, n_results=5, preferred_service=svc).get("matches") or [])
        rr_sc = 0.0
        if ms:
            doc = f"{ms[0].get('title') or ''} {ms[0].get('runbook_content') or ''}".strip()[:400]
            try:
                scores = reranker._get_scores(q, [doc])
                if scores:
                    rr_sc = float(scores[0])
            except (ImportError, OSError, RuntimeError, ValueError):
                pass
        sig = extract_retrieval_signals(q, ms, detected_service=svc, rerank_score=rr_sc)
        top_src = Path(str(ms[0].get("source_file", ""))).name if ms else ""
        dec = arb_v42.route(np.zeros(0, dtype=np.float32), sig, top_source=top_src, detected_service=svc)
        hint = str(ep.get("runbook_hint") or "").strip()
        is_exact_cov = bool(hint) and (hint in top_src)
        if dec.route == "FAST_PATH":
            u3_fast += 1
            if not is_exact_cov:
                u3_false_fast += 1
        u3_details.append({
            "episode_id": ep.get("episode_id"),
            "hint": hint or None,
            "top_source": top_src,
            "route": dec.route,
            "confidence": dec.confidence,
            "reason": dec.reason,
        })

    out = {
        "teacher_reference": {
            "model": "deepseek-v4.1-flash",
            "cost_per_call_usd": round(cost_per_llm, 6),
            "mean_latency_sec": round(lat_per_llm, 3),
        },
        "v4_2_artifact": {
            "version": v42_art.version,
            "embedding_model": v42_art.embedding_model,
            "embedding_dim": v42_art.embedding_dim,
            "tau_hi": v42_art.tau_hi,
            "tau_lo": v42_art.tau_lo,
            "uses_reranker": v42_art.requires_reranker,
        },
        "hard_holdout_e2e_69_modes": table,
        "unseen_v3_cold_start": {
            "n_episodes": len(u3_rows),
            "fast_path": u3_fast,
            "false_fast": u3_false_fast,
            "details": u3_details,
        },
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== 5-MODE E2E COST-CASCADE PROGRESSION (hard_paraphrase_holdout E2E69, n=69) ===")
    print(f"{'Mode':28s} | {'TP':5s} {'EN/RU':5s} {'FP':2s} | {'Defl%':6s} {'LLM':3s} | {'Cost$':9s} {'Save%':6s} | {'MeanLat':8s}")
    print("-" * 92)
    for r in table:
        print(
            f"{r['mode']:28s} | {r['tp_pos']:5s} {r['en_ru']:5s} {r['fp_e2e']:2d} | "
            f"{r['deflection_pct']:5.1f}% {r['llm_calls']:3d} | "
            f"${r['est_cost_usd']:.6f} {r['est_savings_pct']:5.1f}% | {r['est_mean_latency_sec']:6.2f} s"
        )
    print(f"\nCold-start unseen_v3 (n={len(u3_rows)}): FAST={u3_fast} (false_fast={u3_false_fast})")
    for d in u3_details:
        print(f"  {str(d['episode_id']):28s} | {d['route']:12s} p={d['confidence']:.3f} | {d['top_source']}")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
