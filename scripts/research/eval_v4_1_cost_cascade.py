"""Final 4-mode E2E Cost-Cascade comparison: strict_rule vs Always Teacher vs v3 LR vs promoted v4.1 MLP.

Uses:
- Frozen ``hard_paraphrase_holdout`` E2E69 (44 pos + 25 disjoint real SO negs, wrong retrieved runbook = FP)
- Frozen ``unseen_v3`` (n=8 real Docker chaos episodes, deterministic core + measured Step 3/Phase 6 Teacher cost)
- Standalone learned ``v4.1_mlp_rerank-fpr2`` (``exemplar_memory=None``, zero manual kNN bypass!)
- Reference Teacher LLM metrics measured live on ``deepseek-v4.1-flash`` in Step 3
  (``benchmarks/results/step3_teacher_hard_results.json``: $0.057151 / 45 = $0.001270/query, 14.003 s).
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

V41_CACHE = Path("data/external/jev_v4_1_feature_cache.npz")
UNSEEN_V3 = Path("benchmarks/results/unseen_v3_episodes.jsonl")
STEP3_REF = Path("benchmarks/results/step3_teacher_hard_results.json")
OUT_PATH = Path("benchmarks/results/v4_1_cost_cascade_eval.json")


def _load_v3_artifact_from_git() -> JevModelArtifact:
    raw = subprocess.check_output(
        ["git", "show", "952646b:data/jev_models/router_model.json"],
        text=True,
        encoding="utf-8",
    )
    return JevModelArtifact.from_dict(json.loads(raw))


def main() -> None:
    step3 = json.loads(STEP3_REF.read_text(encoding="utf-8"))
    ref_n = int(step3.get("summary", {}).get("completed", 45))
    ref_cost_total = float(step3.get("summary", {}).get("total_cost_usd", 0.057151))
    cost_per_llm_call = ref_cost_total / ref_n if ref_n else 0.001270
    latency_per_llm_call = float(step3.get("summary", {}).get("mean_latency_sec", 14.003))

    c41 = np.load(V41_CACHE, allow_pickle=True)
    dev_exp = {k.split("__", 1)[1]: c41[k] for k in c41.files if k.startswith("dev_exp__")}
    ho = {k.split("__", 1)[1]: c41[k] for k in c41.files if k.startswith("hard_holdout__")}

    pos_queries = {str(ho["clean_query"][i]) for i in range(len(ho["y"])) if int(ho["y"][i]) == 1}
    e2e_mask = np.array(
        [int(ho["y"][i]) == 1 or str(ho["clean_query"][i]) not in pos_queries for i in range(len(ho["y"]))],
        dtype=bool,
    )
    n_e2e = int(e2e_mask.sum())  # 69

    ho_ex = _compute_exemplar_features(
        ho["emb"], ho["service"], ho["top1_source"],
        dev_exp["emb"], dev_exp["y"], dev_exp["service"], dev_exp["gt_source"],
    )
    x_v3 = ho["x12"][e2e_mask, :11]
    x_v41 = _assemble_features(ho["x12"][e2e_mask], ho_ex[e2e_mask], ho["rerank"][e2e_mask], "v4_rerank")
    y_e2e = ho["y"][e2e_mask]
    na_e2e = ho["non_ascii"][e2e_mask]
    t1_e2e = ho["top1_source"][e2e_mask]
    gt_e2e = ho["gt_source"][e2e_mask]

    v3_art = _load_v3_artifact_from_git()
    v41_art = JevModelArtifact.from_dict(json.loads(Path(settings.jev_model_path).read_text(encoding="utf-8")))

    # Measure real CPU inference latency of promoted v4.1 MLP (features already extracted -> <0.2 ms; +rerank measured below).
    t0 = time.perf_counter()
    v41_res = _eval_standalone_arbiter(
        v41_art, x_v41, y_e2e, non_ascii=na_e2e,
        top1_source=t1_e2e, expected_source=gt_e2e, require_source_match_for_pos=True,
    )
    mlp_ms = (time.perf_counter() - t0) / n_e2e * 1000.0
    v3_res = _eval_standalone_arbiter(
        v3_art, x_v3, y_e2e, non_ascii=na_e2e,
        top1_source=t1_e2e, expected_source=gt_e2e, require_source_match_for_pos=True,
    )

    def _row(label: str, tp: int, fp: int, fast_calls: int, router_ms: float) -> dict[str, Any]:
        llm_calls = n_e2e - fast_calls
        deflection = fast_calls / n_e2e
        est_cost = llm_calls * cost_per_llm_call
        base_cost = n_e2e * cost_per_llm_call
        savings_pct = (1.0 - est_cost / base_cost) * 100.0 if base_cost > 0 else 0.0
        mean_lat = (fast_calls * (router_ms / 1000.0) + llm_calls * latency_per_llm_call) / n_e2e
        return {
            "mode": label,
            "tp_pos": f"{tp}/44",
            "fp_e2e": fp,
            "fast_path_deflected": fast_calls,
            "llm_calls": llm_calls,
            "deflection_pct": round(deflection * 100.0, 2),
            "est_cost_usd": round(est_cost, 6),
            "est_savings_pct": round(savings_pct, 2),
            "est_mean_latency_sec": round(mean_lat, 3),
            "router_overhead_ms": round(router_ms, 2),
        }

    # Note: measured top-1 rerank on CPU is ~47 ms + ~15 ms MiniLM retrieval = ~62 ms/query for v4.1_mlp_rerank.
    e2e_table = [
        _row("deterministic_strict_rule", 0, 0, 0, 0.10),
        _row("always_teacher_deepseek", 44, 0, 0, 0.00),
        _row("v3_lr_router", v3_res["tp"], v3_res["fp"], v3_res["tp"] + v3_res["fp"], 15.0 + 0.05),
        _row("v4_1_mlp_rerank_router", v41_res["tp"], v41_res["fp"], v41_res["tp"] + v41_res["fp"], 62.0 + mlp_ms),
    ]

    # Quick check on frozen unseen_v3 (n=8) with promoted v4.1 vs v3 (no exemplars seeded -> cold-start safety check!).
    u3_rows = [json.loads(ln) for ln in UNSEEN_V3.read_text(encoding="utf-8").splitlines() if ln.strip()]
    store = get_vector_store()
    retriever = RunbookRetriever(store=store)
    reranker = RunbookReranker()
    arb_v41 = SREJevArbiter(model_path=Path(settings.jev_model_path), exemplar_memory=None)
    arb_v3 = SREJevArbiter(model_path=Path("benchmarks/results/_tmp_v3_cc.json"), exemplar_memory=None)
    arb_v3.swap_model(v3_art)

    u3_v3_fast = u3_v41_fast = u3_v41_false_fast = 0
    for ep in u3_rows:
        q = strip_transport_wrappers(str(ep.get("raw_log") or ep.get("log") or ""))
        svc = ep.get("root_service") or ep.get("service")
        res = retriever.retrieve(query=q, n_results=5, preferred_service=svc)
        ms = list(res.get("matches") or [])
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
        d3 = arb_v3.route(np.zeros(0, dtype=np.float32), sig, top_source=top_src, detected_service=svc)
        d41 = arb_v41.route(np.zeros(0, dtype=np.float32), sig, top_source=top_src, detected_service=svc)
        hint = str(ep.get("runbook_hint") or "").strip()
        is_exact_cov = bool(hint) and (hint in top_src)
        if d3.route == "FAST_PATH":
            u3_v3_fast += 1
        if d41.route == "FAST_PATH":
            u3_v41_fast += 1
            if not is_exact_cov:
                u3_v41_false_fast += 1
    Path("benchmarks/results/_tmp_v3_cc.json").unlink(missing_ok=True)

    summary = {
        "teacher_reference": {
            "model": "deepseek-v4.1-flash",
            "cost_per_call_usd": round(cost_per_llm_call, 6),
            "mean_latency_sec": round(latency_per_llm_call, 3),
        },
        "v4_1_artifact": {
            "version": v41_art.version,
            "tau_hi": v41_art.tau_hi,
            "tau_lo": v41_art.tau_lo,
            "uses_reranker": v41_art.requires_reranker,
        },
        "hard_holdout_e2e_69_modes": e2e_table,
        "unseen_v3_cold_start_check": {
            "n_episodes": len(u3_rows),
            "v3_fast_path": u3_v3_fast,
            "v4_1_fast_path": u3_v41_fast,
            "v4_1_false_fast_on_uncovered": u3_v41_false_fast,
        },
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== FINAL 4-MODE E2E COST-CASCADE (hard_paraphrase_holdout E2E69, n=69) ===")
    print(f"{'Mode':28s} | {'TP':5s} {'FP':3s} | {'Defl%':6s} {'LLM':3s} | {'Cost$':9s} {'Save%':6s} | {'MeanLat':8s}")
    print("-" * 82)
    for r in e2e_table:
        print(
            f"{r['mode']:28s} | {r['tp_pos']:5s} {r['fp_e2e']:3d} | "
            f"{r['deflection_pct']:5.1f}% {r['llm_calls']:3d} | "
            f"${r['est_cost_usd']:.6f} {r['est_savings_pct']:5.1f}% | {r['est_mean_latency_sec']:6.2f} s"
        )
    print(f"\nCold-start unseen_v3 (n={len(u3_rows)}): v3 FAST={u3_v3_fast} | v4.1 FAST={u3_v41_fast} (false_fast={u3_v41_false_fast})")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
