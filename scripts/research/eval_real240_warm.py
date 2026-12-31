"""Chronological warm-memory evaluation on frozen Real240 (train+cal <= 2019 -> test 2019-2026).

Documents the train/serve skew discovered in SRE-Jev v5.1 when ExemplarMemory feeds
ex_pos / ex_neg / ex_margin directly into the MLP, and verifies the decoupled Option 1 fix:
  - cold (0, 0, 0) exemplar features fed into v5.1 MLP
  - separate ExemplarMemory kNN layer (sim >= 0.80, best_pos_source == top_source, service_mismatch == 0)

Requires cached ``data/external/real_v5/real_v5_features_100.npz`` (gitignored).
Saves ``benchmarks/results/real240_warm_eval.json``.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from src.core.config import settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.exemplar_memory import ExemplarMemory, ExemplarRecord
from src.jev.features import RetrievalSignals, _canonical_service

CACHE_PATH = Path("data/external/real_v5/real_v5_features_100.npz")
OUT_PATH = Path("benchmarks/results/real240_warm_eval.json")


def _norm(vec: np.ndarray) -> list[float] | None:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(arr))
    if n < 1e-8 or not np.all(np.isfinite(arr)):
        return None
    return (arr / n).tolist()


def _make_sig(row12: np.ndarray, rerank_sc: float, ex_pos: float, ex_neg: float) -> RetrievalSignals:
    return RetrievalSignals(
        top1_rrf=float(row12[0]),
        top2_rrf=float(row12[1]),
        rrf_margin=float(row12[2]),
        top1_dense_sim=float(row12[3]),
        bm25_hit=float(row12[4]),
        service_match=float(row12[5]),
        has_fatal_keyword=float(row12[6]),
        has_exception_token=float(row12[7]),
        service_mismatch=float(row12[8]),
        bm25_is_top1=float(row12[9]),
        telemetry_grounded=float(row12[10]),
        top1_top2_dense_margin=float(row12[11]),
        exemplar_pos_sim=float(ex_pos),
        exemplar_neg_sim=float(ex_neg),
        exemplar_margin=float(ex_pos - ex_neg),
        rerank_score=float(rerank_sc),
    )


def _eval_mode(
    *,
    name: str,
    x12: np.ndarray,
    rr: np.ndarray,
    emb: np.ndarray,
    top1: np.ndarray,
    gt: np.ndarray,
    verd: np.ndarray,
    split: np.ndarray,
    svc: np.ndarray,
    sh: np.ndarray,
    seed_pos: bool,
    seed_neg: bool,
    feed_exemplars_to_mlp: bool,
    use_live_knn: bool,
) -> dict[str, Any]:
    hist_exact_rbs = {
        Path(str(gt[i])).name
        for i in range(len(split))
        if split[i] in ("train", "cal") and verd[i] == "EXACT_MATCH"
    }
    test_idx = [i for i in range(len(split)) if split[i] == "test"]
    with tempfile.TemporaryDirectory() as td:
        mem = ExemplarMemory(
            path=Path(td) / "mem.json",
            embedding_model=settings.embedding_model,
            embedding_dim=int(emb.shape[1]),
            max_exemplars=2000,
        )
        recs: list[ExemplarRecord] = []
        if seed_pos or seed_neg:
            for i in range(len(split)):
                if split[i] not in ("train", "cal"):
                    continue
                is_exact = verd[i] == "EXACT_MATCH"
                if is_exact and seed_pos:
                    vec = _norm(emb[i])
                    if vec is not None:
                        recs.append(
                            ExemplarRecord(
                                id=f"h{i}",
                                service=_canonical_service(str(svc[i])),
                                runbook_source=Path(str(gt[i])).name,
                                label=1,
                                sanitized_signature="",
                                embedding=vec,
                                timestamp="",
                                source="hist_train_cal",
                            )
                        )
                elif (not is_exact) and seed_neg:
                    vec = _norm(emb[i])
                    if vec is not None:
                        recs.append(
                            ExemplarRecord(
                                id=f"h{i}",
                                service=_canonical_service(str(svc[i])),
                                runbook_source=Path(str(top1[i])).name,
                                label=0,
                                sanitized_signature="",
                                embedding=vec,
                                timestamp="",
                                source="hist_train_cal",
                            )
                        )
        mem._records = recs
        mem._rebuild_matrix()

        arb = SREJevArbiter(
            model_path=Path(settings.jev_model_path),
            exemplar_memory=mem if use_live_knn else None,
        )

        tp = fp = wrb = part_fp = unc_fp = ood_fp = 0
        slb_tp = slb_fp = seen_tp = seen_n = seen_slb_tp = seen_slb_n = 0
        knn_hits = mlp_hits = 0
        for i in test_idx:
            t1 = Path(str(top1[i])).name
            g = Path(str(gt[i])).name if verd[i] == "EXACT_MATCH" else ""
            ex_pos = ex_neg = 0.0
            if feed_exemplars_to_mlp and len(mem) > 0:
                em = mem.lookup(emb[i], detected_service=str(svc[i]))
                if em is not None:
                    if em.best_pos_source == t1:
                        ex_pos = em.best_pos_sim
                    ex_neg = em.best_neg_sim
            sig = _make_sig(x12[i], float(rr[i]), ex_pos, ex_neg)
            dec = arb.route(emb[i], sig, top_source=t1, detected_service=str(svc[i]))
            is_exact = verd[i] == "EXACT_MATCH"
            is_seen = is_exact and (g in hist_exact_rbs)
            if is_seen:
                seen_n += 1
                if not sh[i]:
                    seen_slb_n += 1
            if dec.route == "FAST_PATH":
                if dec.reason == "exemplar_memory_match":
                    knn_hits += 1
                else:
                    mlp_hits += 1
                if is_exact and t1 == g:
                    tp += 1
                    if not sh[i]:
                        slb_tp += 1
                    if is_seen:
                        seen_tp += 1
                        if not sh[i]:
                            seen_slb_tp += 1
                else:
                    fp += 1
                    if is_exact:
                        wrb += 1
                    elif verd[i] == "PARTIAL":
                        part_fp += 1
                    elif verd[i] == "UNCOVERED":
                        unc_fp += 1
                    else:
                        ood_fp += 1
                    if not sh[i]:
                        slb_fp += 1

        prec = round(tp / (tp + fp), 4) if (tp + fp) else 1.0
        return {
            "name": name,
            "mem_size": len(mem),
            "tp": tp,
            "n_exact": 18,
            "fp": fp,
            "n_non_exact": 222,
            "wrb_fp": wrb,
            "partial_fp": part_fp,
            "uncovered_fp": unc_fp,
            "ood_fp": ood_fp,
            "precision": prec,
            "slice_b_tp": slb_tp,
            "slice_b_n_exact": 11,
            "slice_b_fp": slb_fp,
            "seen_tp": seen_tp,
            "seen_n": seen_n,
            "seen_slb_tp": seen_slb_tp,
            "seen_slb_n": seen_slb_n,
            "knn_hits": knn_hits,
            "mlp_hits": mlp_hits,
        }


def _ood_sensitivity_probe(
    x12: np.ndarray,
    emb: np.ndarray,
    top1: np.ndarray,
    verd: np.ndarray,
    split: np.ndarray,
    svc: np.ndarray,
    rr: np.ndarray,
) -> list[dict[str, Any]]:
    idx_ood = next(i for i in range(len(split)) if split[i] == "test" and verd[i] == "OOD")
    arb = SREJevArbiter(model_path=Path(settings.jev_model_path), exemplar_memory=None)
    out = []
    for ex_p in (0.0, 0.4, 0.5, 0.6, 0.7, 0.8):
        sig = _make_sig(x12[idx_ood], float(rr[idx_ood]), ex_p, 0.0)
        dec = arb.route(emb[idx_ood], sig, top_source=Path(str(top1[idx_ood])).name, detected_service=str(svc[idx_ood]))
        out.append({"ex_pos": ex_p, "ex_neg": 0.0, "p": dec.confidence, "route": dec.route})
    return out


def main() -> None:
    if not CACHE_PATH.exists():
        raise FileNotFoundError(f"Missing cached feature matrix: {CACHE_PATH}")
    f = np.load(CACHE_PATH, allow_pickle=True)
    x12, rr, emb = f["x12"], f["rerank"], f["emb"]
    top1, gt, verd, split, svc, sh = f["top1_source"], f["gt_source"], f["verdict"], f["split"], f["service"], f["strict_hit"]
    art = JevModelArtifact.from_dict(json.loads(Path(settings.jev_model_path).read_text(encoding="utf-8")))

    modes = [
        _eval_mode(
            name="cold",
            x12=x12, rr=rr, emb=emb, top1=top1, gt=gt, verd=verd, split=split, svc=svc, sh=sh,
            seed_pos=False, seed_neg=False, feed_exemplars_to_mlp=False, use_live_knn=False,
        ),
        _eval_mode(
            name="coupled_old_pos_only_mlp",
            x12=x12, rr=rr, emb=emb, top1=top1, gt=gt, verd=verd, split=split, svc=svc, sh=sh,
            seed_pos=True, seed_neg=False, feed_exemplars_to_mlp=True, use_live_knn=False,
        ),
        _eval_mode(
            name="coupled_old_pos_neg_mlp",
            x12=x12, rr=rr, emb=emb, top1=top1, gt=gt, verd=verd, split=split, svc=svc, sh=sh,
            seed_pos=True, seed_neg=True, feed_exemplars_to_mlp=True, use_live_knn=False,
        ),
        _eval_mode(
            name="decoupled_v5_1_pos_only",
            x12=x12, rr=rr, emb=emb, top1=top1, gt=gt, verd=verd, split=split, svc=svc, sh=sh,
            seed_pos=True, seed_neg=False, feed_exemplars_to_mlp=False, use_live_knn=True,
        ),
        _eval_mode(
            name="decoupled_v5_1_pos_neg",
            x12=x12, rr=rr, emb=emb, top1=top1, gt=gt, verd=verd, split=split, svc=svc, sh=sh,
            seed_pos=True, seed_neg=True, feed_exemplars_to_mlp=False, use_live_knn=True,
        ),
    ]
    probe = _ood_sensitivity_probe(x12, emb, top1, verd, split, svc, rr)

    payload = {
        "model": art.version,
        "tau_hi": art.tau_hi,
        "tau_lo": art.tau_lo,
        "exemplar_sim_threshold": settings.jev_exemplar_sim_threshold,
        "exemplar_margin": settings.jev_exemplar_margin,
        "modes": modes,
        "ood_ex_pos_sensitivity_probe": probe,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"=== REAL240 CHRONOLOGICAL WARM EVAL ({art.version}, sim>={settings.jev_exemplar_sim_threshold}) ===")
    print(f"{'Mode':28s} {'mem':>4s} | {'TP/18':>5s} {'FP/222':>6s} {'Prec':>5s} | {'SlB TP':>6s} {'SlB FP':>6s} | {'kNN/MLP':>7s}")
    print("-" * 88)
    for m in modes:
        print(
            f"{m['name']:28s} {m['mem_size']:4d} | {m['tp']:2d}/18 {m['fp']:3d}/222 {m['precision']:5.2f} | "
            f"{m['slice_b_tp']:2d}/11  {m['slice_b_fp']:3d}/208 | {m['knn_hits']:3d}/{m['mlp_hits']:<3d}"
        )
    print("\nOOD sensitivity probe (ex_neg=0.0, coupled MLP):")
    for row in probe:
        print(f"  ex_pos={row['ex_pos']:.1f} -> p={row['p']:.4f} ({row['route']})")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
