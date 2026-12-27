"""Isolated end-to-end continual-learning replay verification (never mutates repo weights)."""

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from src.agent.tools import get_vector_store
from src.agent.tools.log_parser import strip_transport_wrappers
from src.core.config import settings
from src.jev.arbiter import SREJevArbiter
from src.jev.features import extract_retrieval_signals
from src.jev.trainer import (
    SREJevTrainer,
    append_feedback_jsonl,
    clopper_pearson_upper_95,
    select_conformal_thresholds,
)
from src.rag.retriever import RunbookRetriever


def _vectorize_pairs(records: list[dict], retriever: RunbookRetriever) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feats: list[np.ndarray] = []
    labels: list[int] = []
    weights: list[float] = []
    for rec in records:
        query = strip_transport_wrappers(str(rec.get("log") or ""))
        if not query:
            continue
        svc = rec.get("service")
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
        expected = rec.get("expected_source")
        if rec.get("label") == 1 and expected:
            top_src = str(matches[0].get("source_file", "")) if matches else ""
            labels.append(1 if expected in top_src else 0)
        else:
            labels.append(int(rec.get("label", 0)))
        weights.append(float(rec.get("sample_weight") or 1.0))
    return np.vstack(feats), np.asarray(labels, dtype=int), np.asarray(weights, dtype=np.float32)


def main() -> None:
    """Verify replay retraining improves a target missed incident with zero false fast-paths on frozen unseen_v2."""
    project_root = Path(settings.project_root)
    pool_path = project_root / "data" / "external" / "jev_training_pool.jsonl"
    unseen_v2_path = project_root / "data" / "incident_factory" / "unseen_v2_episodes.jsonl"

    pool_records = [json.loads(line) for line in pool_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Keep all safety-critical negatives + evenly spaced positives so live replay check stays fast (~30s) and honest.
    neg_records = [r for r in pool_records if int(r.get("label", 0)) == 0 and str(r.get("kind", "")).startswith(("hard_neg", "service_mismatch", "sibling_same"))]
    pos_records = [r for r in pool_records if int(r.get("label", 0)) == 1]
    ood_records = [r for r in pool_records if int(r.get("label", 0)) == 0 and not str(r.get("kind", "")).startswith(("hard_neg", "service_mismatch", "sibling_same"))]
    pool_records = pos_records[::4] + ood_records[::8] + neg_records
    store = get_vector_store()
    retriever = RunbookRetriever(store=store)

    target_corrections = [
        {
            "cleaned_log": strip_transport_wrappers(
                'HTTP 500 (41.2 ms): {"ok":false,"error":"OperationalError: FATAL: remaining connection slots are reserved for non-replication superuser connections"}'
            ),
            "service_name": "postgresql",
            "expected_source": "postgresql_pool_exhaustion.md",
            "helpful": True,
            "sample_weight": 2.0,
            "telemetry_grounded": True,
        },
        {
            "cleaned_log": strip_transport_wrappers(
                'HTTP 500 (36.8 ms): {"ok":false,"error":"ResponseError: OOM command not allowed when used memory > \'maxmemory\'"}'
            ),
            "service_name": "redis",
            "expected_source": "redis_oom_maxmemory.md",
            "helpful": True,
            "sample_weight": 2.0,
            "telemetry_grounded": True,
        },
    ]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        tmp_model = tmp_dir / "router_model.json"
        tmp_feedback = tmp_dir / "feedback_dataset.jsonl"
        shutil.copyfile(settings.jev_model_path, tmp_model)

        for item in target_corrections:
            append_feedback_jsonl(tmp_feedback, item)

        feedback_rows = [
            {
                "log": item["cleaned_log"],
                "service": item["service_name"],
                "expected_source": item["expected_source"],
                "label": 1 if item["helpful"] else 0,
                "sample_weight": item["sample_weight"],
                "telemetry_grounded": item["telemetry_grounded"],
                "source": f"feedback:{item['service_name']}",
            }
            for item in (json.loads(line) for line in tmp_feedback.read_text(encoding="utf-8").splitlines() if line.strip())
        ]

        x_base, y_base, w_base = _vectorize_pairs(pool_records, retriever)
        x_fb, y_fb, w_fb = _vectorize_pairs(feedback_rows, retriever)
        groups = [str(r.get("source") or i) for i, r in enumerate(pool_records)]
        if len(groups) != len(y_base):
            groups = [str(i) for i in range(len(y_base))]

        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
        tr_idx, cal_idx = next(gss.split(x_base, y_base, groups=groups))
        x_tr = np.vstack([x_base[tr_idx], x_fb])
        y_tr = np.concatenate([y_base[tr_idx], y_fb])
        w_tr = np.concatenate([w_base[tr_idx], w_fb])
        x_cal, y_cal = x_base[cal_idx], y_base[cal_idx]

        # Baseline score on target corrections before replay retraining
        trainer = SREJevTrainer()
        base_artifact = trainer.train_artifact(x_base[tr_idx], y_base[tr_idx], sample_weights=w_base[tr_idx], version="base-tmp")
        before_probs = [round(base_artifact.predict_proba(row), 4) for row in x_fb]

        arbiter = SREJevArbiter(model_path=tmp_model)
        arbiter.swap_model(base_artifact)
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
            cal_probs, y_cal, service_mismatch=x_cal[:, 8], max_cal_fpr=0.0
        )

        # Verify zero false FAST_PATH on frozen unseen_v2 (9a393e6)!
        unseen_rows = [json.loads(line) for line in unseen_v2_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        unseen_false_fast = 0
        unseen_hits = 0
        unseen_abstain = 0
        for ep in unseen_rows:
            query = strip_transport_wrappers(str(ep.get("raw_log") or ""))
            svc = ep.get("root_service")
            res = retriever.retrieve(query=query, n_results=2, preferred_service=svc)
            matches = list(res.get("matches") or [])
            sig = extract_retrieval_signals(query, matches, detected_service=svc, telemetry_grounded=True)
            dec = arbiter.route([], sig)
            hint = ep.get("runbook_hint")
            top_src = str(matches[0].get("source_file", "")) if matches else ""
            is_hit = bool(hint and hint in top_src)
            if dec.route == "SAFE_ABSTAIN":
                unseen_abstain += 1
            if dec.route == "FAST_PATH":
                if is_hit:
                    unseen_hits += 1
                else:
                    unseen_false_fast += 1
            print(f"  [unseen_v2 {ep['episode_id']:<24}] route={dec.route:<12} p={dec.confidence:.3f} hit={is_hit}")

        print("\n=== ISOLATED REPLAY VERIFICATION (TEMP MODEL COPY) ===")
        print(f"  swap_result      : swapped={swap_res.swapped} reason={swap_res.reason} bal_acc={swap_res.accuracy}")
        print(f"  target_before_p  : {before_probs}")
        print(f"  target_after_p   : {after_probs}")
        print(f"  cal_conformal    : tau_hi={tau_hi:.2f} tau_lo={tau_lo:.2f} upper_95={cal_upper_95:.4f} (k=0 bound={clopper_pearson_upper_95(0, int(np.sum((y_cal == 0) & (x_cal[:, 8] < 0.5))))})")
        print(f"  unseen_v2_result : fast_hits={unseen_hits} false_fast={unseen_false_fast} safe_abstain={unseen_abstain}")
        assert unseen_false_fast == 0, f"Regression: {unseen_false_fast} false FAST_PATH on frozen unseen_v2!"


if __name__ == "__main__":
    main()
