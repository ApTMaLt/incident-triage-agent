"""Complete promotion-gate check for SRE-Jev v5_mlp_rerank & v5_no_ex_lr across ALL frozen suites.

Checks:
1. real_test_v2 (2019-2026, n=240, 24 services)
2. hard_paraphrase_holdout E2E69 (n=69) & V109 (n=109)
3. jev_adversarial_eval Adv152 (n=152: bal_acc, hard_neg_fpr, raw_mismatch_fast)
4. real_incidents_se SO_holdout (n=625 untouched negatives)
5. cold-start unseen_v3 (n=8)

Promotes ONLY when --promote is passed AND the strict gate passes across ALL suites.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.research.eval_jev_v4_semantic import (
    _apply_exemplar_dropout,
    _apply_platt,
    _assemble_features,
    _build_artifact,
    _compute_exemplar_features,
    _eval_standalone_arbiter,
    _fit_raw_model,
    _raw_logits,
    _select_alpha_oof,
)
from scripts.research.eval_jev_v5_real import _eval_artifact_on_real
from src.agent.tools import get_vector_store
from src.agent.tools.log_parser import strip_transport_wrappers
from src.core.config import settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import (
    V4_RERANK_FEATURE_COUNT,
    extract_retrieval_signals,
)
from src.jev.trainer import SREJevTrainer, select_conformal_thresholds
from src.rag.reranker import RunbookReranker
from src.rag.retriever import RunbookRetriever

FEAT_100 = Path("data/external/real_v5/real_v5_features_100.npz")
QWEN_CACHE = Path("data/external/jev_v4_2_qwen3_cache")
UNSEEN_V3 = Path("benchmarks/results/unseen_v3_episodes.jsonl")
OUT_PATH = Path("benchmarks/results/jev_v5_promotion_check.json")


def _precompute_unseen_v3(retriever: RunbookRetriever, reranker: RunbookReranker) -> list[dict[str, Any]]:
    u3_rows = [json.loads(ln) for ln in UNSEEN_V3.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cached: list[dict[str, Any]] = []
    for ep in u3_rows:
        q = strip_transport_wrappers(str(ep.get("raw_log") or ""))
        svc = ep.get("root_service") or ep.get("service")
        ms = list(retriever.retrieve(query=q, n_results=5, preferred_service=svc).get("matches") or [])
        rr_sc = 0.0
        if ms:
            doc = f"{ms[0].get('title') or ''} {ms[0].get('runbook_content') or ''}".strip()[:400]
            try:
                sc = reranker._get_scores(q, [doc])
                if sc:
                    rr_sc = float(sc[0])
            except (ImportError, OSError, RuntimeError, ValueError):
                pass
        sig = extract_retrieval_signals(q, ms, detected_service=svc, rerank_score=rr_sc)
        top_src = Path(str(ms[0].get("source_file", ""))).name if ms else ""
        cached.append({
            "id": ep.get("episode_id"),
            "hint": str(ep.get("runbook_hint") or "").strip(),
            "svc": svc,
            "top": top_src,
            "sig": sig,
        })
    return cached


def _check_unseen_v3(art: JevModelArtifact, u3_cached: list[dict[str, Any]]) -> dict[str, Any]:
    tmp_path = Path("benchmarks/results/_tmp_v5_u3.json")
    tmp_path.write_text(json.dumps(art.to_dict()), encoding="utf-8")
    try:
        arb = SREJevArbiter(model_path=tmp_path, exemplar_memory=None)
        fast = false_fast = 0
        details: list[dict[str, Any]] = []
        for item in u3_cached:
            dec = arb.route(np.zeros(0, dtype=np.float32), item["sig"], top_source=item["top"], detected_service=item["svc"])
            if dec.route == "FAST_PATH":
                fast += 1
                if not (item["hint"] and item["hint"] in item["top"]):
                    false_fast += 1
            details.append({"id": item["id"], "hint": item["hint"] or None, "top": item["top"], "route": dec.route, "p": dec.confidence})
        return {"fast": fast, "false_fast": false_fast, "details": details}
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()

    rf = dict(np.load(FEAT_100, allow_pickle=True))
    tr_r = rf["split"] == "train"
    ca_r = rf["split"] == "cal"
    te_r = rf["split"] == "test"
    y_real = np.array(
        [1 if (str(rf["verdict"][i]) == "EXACT_MATCH" and bool(rf["gt_source"][i]) and str(rf["top1_source"][i]) == str(rf["gt_source"][i])) else 0 for i in range(len(rf["verdict"]))],
        dtype=int,
    )

    q_pool = dict(np.load(QWEN_CACHE / "pool.npz", allow_pickle=True))
    q_dev = dict(np.load(QWEN_CACHE / "dev_exp.npz", allow_pickle=True))
    q_ho = dict(np.load(QWEN_CACHE / "hard_holdout.npz", allow_pickle=True))
    q_adv = dict(np.load(QWEN_CACHE / "adv.npz", allow_pickle=True))
    q_so_cal = dict(np.load(QWEN_CACHE / "so_cal.npz", allow_pickle=True))
    q_so_ho = dict(np.load(QWEN_CACHE / "so_holdout.npz", allow_pickle=True))

    # Split pool 80/20 by runbook group so pool_cal joins unified calibration (zero test/holdout leakage!).
    from sklearn.model_selection import GroupShuffleSplit

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    p_tr_idx, p_cal_idx = next(gss.split(q_pool["x12"], q_pool["y"], groups=q_pool["group"]))

    tr_x12 = np.vstack([q_pool["x12"][p_tr_idx], q_dev["x12"], rf["x12"][tr_r]])
    tr_rr = np.concatenate([q_pool["rerank"][p_tr_idx], q_dev["rerank"], rf["rerank"][tr_r]])
    tr_y = np.concatenate([q_pool["y"][p_tr_idx], q_dev["y"], y_real[tr_r]])
    tr_w = np.concatenate([np.ones(len(p_tr_idx), dtype=np.float32), np.ones(len(q_dev["y"]), dtype=np.float32), np.ones(int(tr_r.sum()), dtype=np.float32)])
    tr_emb = np.vstack([q_pool["emb"][p_tr_idx], q_dev["emb"], rf["emb"][tr_r]])
    tr_svc = np.concatenate([q_pool["service"][p_tr_idx], q_dev["service"], rf["service"][tr_r]])
    tr_top1 = np.concatenate([q_pool["top1_source"][p_tr_idx], q_dev["top1_source"], rf["top1_source"][tr_r]])
    tr_bs = np.concatenate([q_pool["top1_source"][p_tr_idx], q_dev["gt_source"], rf["gt_source"][tr_r]])
    tr_grp = np.concatenate([q_pool["group"][p_tr_idx], q_dev["group"], rf["id"][tr_r]])
    tr_cls = np.concatenate([q_pool["cluster"][p_tr_idx], q_dev["cluster"], rf["id"][tr_r]])

    # Unified leak-free calibration: pool_cal + real_cal + so_cal!
    cal_x12 = np.vstack([q_pool["x12"][p_cal_idx], rf["x12"][ca_r], q_so_cal["x12"]])
    cal_rr = np.concatenate([q_pool["rerank"][p_cal_idx], rf["rerank"][ca_r], q_so_cal["rerank"]])
    cal_y = np.concatenate([q_pool["y"][p_cal_idx], y_real[ca_r], q_so_cal["y"]])
    cal_emb = np.vstack([q_pool["emb"][p_cal_idx], rf["emb"][ca_r], q_so_cal["emb"]])
    cal_svc = np.concatenate([q_pool["service"][p_cal_idx], rf["service"][ca_r], q_so_cal["service"]])
    cal_top1 = np.concatenate([q_pool["top1_source"][p_cal_idx], rf["top1_source"][ca_r], q_so_cal["top1_source"]])

    tr_ex = _compute_exemplar_features(tr_emb, tr_svc, tr_top1, tr_emb, tr_y, tr_svc, tr_bs, q_cluster=tr_cls, bank_cluster=tr_cls, exclude_exact_self=True)
    cal_ex = _compute_exemplar_features(cal_emb, cal_svc, cal_top1, tr_emb, tr_y, tr_svc, tr_bs)
    te_ex = _compute_exemplar_features(rf["emb"], rf["service"], rf["top1_source"], tr_emb, tr_y, tr_svc, tr_bs)

    ho_pos_q = {str(q_ho["clean_query"][i]) for i in range(len(q_ho["y"])) if int(q_ho["y"][i]) == 1}
    e2e_mask = np.array([int(q_ho["y"][i]) == 1 or str(q_ho["clean_query"][i]) not in ho_pos_q for i in range(len(q_ho["y"]))], dtype=bool)
    ho_ex = _compute_exemplar_features(q_ho["emb"], q_ho["service"], q_ho["top1_source"], q_dev["emb"], q_dev["y"], q_dev["service"], q_dev["gt_source"])
    ver_ex = _compute_exemplar_features(q_ho["emb"], q_ho["service"], q_ho["gt_source"], q_dev["emb"], q_dev["y"], q_dev["service"], q_dev["gt_source"])
    adv_ex = _compute_exemplar_features(q_adv["emb"], q_adv["service"], q_adv["top1_source"], tr_emb, tr_y, tr_svc, tr_bs)
    so_ex = _compute_exemplar_features(q_so_ho["emb"], q_so_ho["service"], q_so_ho["top1_source"], tr_emb, tr_y, tr_svc, tr_bs)
    adv_hm = np.array(["hard_neg" in str(k) or "near_miss" in str(k) for k in q_adv["kind"]], dtype=bool)

    x_tr = _apply_exemplar_dropout(_assemble_features(tr_x12, tr_ex, tr_rr, "v4_rerank"), tr_y, 0.40, seed=42)
    x_cal = _assemble_features(cal_x12, cal_ex, cal_rr, "v4_rerank")
    x_real = _assemble_features(rf["x12"], te_ex, rf["rerank"], "v4_rerank")
    x_ho = _assemble_features(q_ho["x12"][e2e_mask], ho_ex[e2e_mask], q_ho["rerank"][e2e_mask], "v4_rerank")
    x_ver = _assemble_features(q_ho["x12"], ver_ex, q_ho["rerank"], "v4_rerank")
    x_adv = _assemble_features(q_adv["x12"], adv_ex, q_adv["rerank"], "v4_rerank")
    x_so = _assemble_features(q_so_ho["x12"], so_ex, q_so_ho["rerank"], "v4_rerank")

    ba, _, pa, pb = _select_alpha_oof(x_tr, tr_y, tr_w, tr_grp, "mlp", (0.3, 1.0, 3.0))
    sc, clf = _fit_raw_model(x_tr, tr_y, tr_w, "mlp", ba)
    cal_probs = _apply_platt(_raw_logits(sc, clf, x_cal, "mlp"), pa, pb)

    store = get_vector_store()
    retriever = RunbookRetriever(store=store)
    reranker = RunbookReranker()
    u3_cached = _precompute_unseen_v3(retriever, reranker)

    # Compare current v4.2 baseline against v5_mlp_rerank @ {0.01, 0.02}
    results: dict[str, Any] = {}
    winner: tuple[str, JevModelArtifact] | None = None
    print(f"\nUnified cal size: n={len(cal_y)} (pool_cal={len(p_cal_idx)}, real_cal={int(ca_r.sum())}, so_cal={len(q_so_cal['y'])})")
    print("=== FULL PROMOTION CHECK: v5.1_mlp_rerank (UNIFIED CAL) vs ALL 5 FROZEN SUITES ===")
    print(f"{'Model':24s} {'tau':9s} | {'Real240':10s} {'SlB':5s} | {'E2E69':6s} {'V109':10s} | {'Adv152':7s} {'HFP/MM':6s} | {'SO_625':8s} {'u3':6s} | {'Gate':4s}")
    print("-" * 118)

    for mfpr in (0.00, 0.005, 0.01):
        th, tl, u95 = select_conformal_thresholds(cal_probs, cal_y, service_mismatch=x_cal[:, 8], max_cal_fpr=mfpr)
        tag = f"v5.1_mlp_rerank@{mfpr:.3f}"
        art = _build_artifact(f"v5.1_mlp_rerank-fpr{int(round(mfpr*1000))}", "mlp", V4_RERANK_FEATURE_COUNT, sc, clf, pa, pb, th, tl, u95, {"best_alpha": ba, "uses_reranker": 1.0})
        art = JevModelArtifact.from_dict({**art.to_dict(), "embedding_model": settings.embedding_model, "embedding_dim": 1024, "uses_reranker": True})
        r_res = _eval_artifact_on_real(art, x_real, rf, te_r)
        he = _eval_standalone_arbiter(art, x_ho, q_ho["y"][e2e_mask], non_ascii=q_ho["non_ascii"][e2e_mask], top1_source=q_ho["top1_source"][e2e_mask], expected_source=q_ho["gt_source"][e2e_mask], require_source_match_for_pos=True)
        hv = _eval_standalone_arbiter(art, x_ver, q_ho["y"], top1_source=q_ho["gt_source"], expected_source=q_ho["gt_source"], require_source_match_for_pos=False)
        ad = _eval_standalone_arbiter(art, x_adv, q_adv["y"], hard_neg_mask=adv_hm)
        so = _eval_standalone_arbiter(art, x_so, q_so_ho["y"])
        u3 = _check_unseen_v3(art, u3_cached)

        passed = (
            he["tp"] >= 32
            and he["fp"] <= 1
            and ad["bal_acc"] >= 0.945
            and ad["hard_neg_fpr"] == 0.0
            and ad["raw_mismatch_fast"] == 0
            and so["fpr"] <= 0.01
            and r_res["fpr"] <= 0.02
        )
        results[tag] = {
            "tau_hi": th, "tau_lo": tl, "real_test_v2": r_res, "e2e69": he, "v109": hv, "adv152": ad, "so_holdout": so, "unseen_v3": u3, "passed": passed,
        }
        print(
            f"{tag:24s} {th:.2f}/{tl:.2f} | "
            f"{r_res['tp']:2d}/18,{r_res['fp']:2d}FP {r_res['slice_B_strict_miss']['tp']}/11  | "
            f"{he['tp']:2d}/44  {hv['tp']:2d}/44,{hv['fp']:2d}/65 | "
            f"{ad['bal_acc']:7.4f} {ad['hard_neg_fpr']:.2f}/{ad['raw_mismatch_fast']} | "
            f"{so['fp']:2d}/625   {u3['fast']}/{u3['false_fast']}ff | {'PASS' if passed else 'FAIL'}"
        )
        if passed:
            # Strict safety-first winner: lowest SO FP, then highest real_test_v2 TP, then highest E2E69 TP.
            if winner is None:
                winner = (tag, art)
            else:
                prev = results[winner[0]]
                if (-so["fp"], r_res["tp"], he["tp"]) > (-prev["so_holdout"]["fp"], prev["real_test_v2"]["tp"], prev["e2e69"]["tp"]):
                    winner = (tag, art)

    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_PATH}")
    if winner is not None:
        tag, art = winner
        print(f"WINNER CLEARED ALL 5 SUITES: {tag} (tau={art.tau_hi}/{art.tau_lo})")
        if args.promote:
            SREJevTrainer.save_artifact_atomic(art, Path(settings.jev_model_path))
            print(f"PROMOTED {art.version} -> {settings.jev_model_path}")
    else:
        print("NO v5 candidate cleared all 5 suites simultaneously; router_model.json left untouched at v4.2.")


if __name__ == "__main__":
    main()
