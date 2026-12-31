"""Build leak-free LoRA v2 triplet dataset with DISJOINT format augmentations & hard negatives.

Targets the two root causes found in the 132-case bottleneck audit:
  1. Rare runbooks had only 0-2 real training examples -> oversample rare runbooks (<=2)
     with distinct operational augmentations + 2nd hardest cross-service negative.
  2. Format drift (logfmt / truncated trace / prose-stripped alerts) dropped similarity
     to ~0.50 -> synthesize DISTINCT wrappers strictly from ``train`` anchors.

CRITICAL INTEGRITY RULE:
  Augmentation templates intentionally use **completely different** schemas, keys, and
  headers from ``scripts/eval_trace_format_drift.py`` (no ``{"ts","level","svc","msg"}``
  and no ``ts=... level=... unit=... msg=...``!), AND we hard-assert zero overlap against
  ALL 6 frozen holdouts + ``eval_trace_format_drift._CASES``.

Outputs (gitignored ``data/external/lora_v2/`` — drop-in compatible with ``train_qwen3_lora_colab.py``):
  - ``train_triplets.jsonl``
  - ``train_hard_neg_pairs.jsonl`` (copied from ``lora_v1``)
  - ``eval_cal_queries.jsonl`` (copied from ``lora_v1``)
  - ``runbooks_corpus.json`` (copied from ``lora_v1``)
Summary: ``benchmarks/results/lora_v2_triplets_summary.json``
"""

from __future__ import annotations

import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from scripts.research.build_lora_triplets import QWEN3_QUERY_PREFIX, _load_forbidden_texts_and_ids, _norm_text
from scripts.research.eval_trace_format_drift import _CASES as DRIFT_CASES

V1_DIR = Path("data/external/lora_v1")
V2_DIR = Path("data/external/lora_v2")
SUMMARY_OUT = Path("benchmarks/results/lora_v2_triplets_summary.json")

_PROSE_LEAD_RE = re.compile(
    r"^(?:hi|hello|hey|guys|i(?:'m| am) trying to|i have (?:a|an) (?:problem|issue)|"
    r"we are experiencing|after (?:upgrading|updating|installing)|when i run|please help)[^.\n]*[.,:\n]\s*",
    re.IGNORECASE,
)
_NOISE_TOKEN_RE = re.compile(r"\b(?:0x[0-9a-f]+|\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?|[0-9a-f]{8,})\b", re.IGNORECASE)
_ERR_LINE_RE = re.compile(
    r"(?:error|exception|fatal|panic|failed|refused|timeout|timed out|denied|oom|killed|cannot|unable|blocked|watermark|mismatch|deadlock)",
    re.IGNORECASE,
)
_HOSTS = ("node-eu-14", "app-us-07", "worker-ap-02", "srv-prod-19")
_SUBSYSTEMS = ("runtime", "backend", "collector", "daemon")


def _ecs_ndjson(raw: str, svc: str, rng: random.Random) -> str:
    """Distinct Elastic ECS JSON envelope (NOT eval_trace_format_drift's ts/level/svc/msg)."""
    body = raw.replace("\n", " ").strip()[:320]
    payload = {
        "@timestamp": f"2026-0{rng.randint(1, 9)}-{rng.randint(10, 28)}T{rng.randint(10, 23)}:17:44.102Z",
        "log.level": rng.choice(["ERR", "CRIT", "WARNING"]),
        "service.name": svc,
        "host.name": rng.choice(_HOSTS),
        "event.original": body,
    }
    return json.dumps(payload, ensure_ascii=False)


def _syslog_rfc3164(raw: str, svc: str, rng: random.Random) -> str:
    """Distinct RFC-3164 syslog / kernel journald line wrapper."""
    one_line = " ".join(raw.splitlines()[:3]).strip()[:320]
    pid = rng.randint(1020, 49100)
    return f"Nov {rng.randint(10, 28)} 09:{rng.randint(10, 59)}:12 {rng.choice(_HOSTS)} {svc}[{pid}]: {one_line}"


def _yaml_envelope(raw: str, svc: str, rng: random.Random) -> str:
    """Distinct Fluentd/YAML-style multiline envelope."""
    body = " ".join(raw.splitlines()[:4]).strip()[:320]
    return f"severity: {rng.choice(['ERROR', 'FATAL'])}\ncomponent: {svc}\norigin: {rng.choice(_SUBSYSTEMS)}\npayload: {body}"


def _focused_error_slice(raw: str) -> str:
    """Strip conversational StackOverflow prose + noisy hex/IP/UUIDs, keep core error lines."""
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    err_lines = [ln for ln in lines if _ERR_LINE_RE.search(ln)]
    picked = err_lines[:3] if err_lines else lines[:2]
    compact = _NOISE_TOKEN_RE.sub("<id>", " | ".join(picked)).strip()
    compact = _PROSE_LEAD_RE.sub("", compact).strip()
    return compact[:300]


def _pick_cross_service_hard_neg(
    pos_rb: str,
    neg1_rb: str,
    svc: str,
    rb_names: list[str],
    d_embs: np.ndarray,
    rb_idx: dict[str, int],
) -> str:
    """Pick the most confusable runbook outside ``{pos_rb, neg1_rb}`` (cross-service preferred)."""
    p_vec = d_embs[rb_idx[pos_rb]]
    cross = [r for r in rb_names if r not in {pos_rb, neg1_rb} and not r.startswith(f"{svc.lower()}_")]
    pool = cross if cross else [r for r in rb_names if r not in {pos_rb, neg1_rb}]
    return max(pool, key=lambda r: float(d_embs[rb_idx[r]] @ p_vec))


def main() -> None:
    rng = random.Random(2026)
    v1_triplets = [json.loads(ln) for ln in (V1_DIR / "train_triplets.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rb_corpus = json.loads((V1_DIR / "runbooks_corpus.json").read_text(encoding="utf-8"))
    ho_npz = np.load(V1_DIR / "lora_holdout_embs.npz", allow_pickle=True)
    rb_names = [str(x) for x in ho_npz["rb_names"]]
    d_lora = np.asarray(ho_npz["d_lora"], dtype=np.float32)
    d_lora = d_lora / np.maximum(np.linalg.norm(d_lora, axis=1, keepdims=True), 1e-8)
    rb_idx = {n: i for i, n in enumerate(rb_names)}

    bad_ids, bad_norms = _load_forbidden_texts_and_ids()
    # Explicitly forbid every exact text in eval_trace_format_drift.py too!
    for case in DRIFT_CASES:
        for txt in case[2:]:
            bad_norms.add(_norm_text(txt))

    rb_counts = Counter(t["positive_rb"] for t in v1_triplets)
    v2_triplets: list[dict[str, Any]] = []
    seen_norms: set[str] = set()
    aug_counts: Counter[str] = Counter()

    def _emit(t_id: str, src: str, svc: str, raw_q: str, pos_rb: str, neg_rb: str) -> bool:
        raw_q = raw_q.strip()[:900]
        if not raw_q or pos_rb not in rb_corpus or neg_rb not in rb_corpus or pos_rb == neg_rb:
            return False
        norm = _norm_text(raw_q)
        if t_id in bad_ids or norm in bad_norms or norm in seen_norms:
            return False
        seen_norms.add(norm)
        v2_triplets.append(
            {
                "id": t_id,
                "source": src,
                "service": svc,
                "anchor": QWEN3_QUERY_PREFIX + raw_q,
                "anchor_raw": raw_q,
                "positive_rb": pos_rb,
                "negative_rb": neg_rb,
                "positive": rb_corpus[pos_rb],
                "negative": rb_corpus[neg_rb],
            }
        )
        aug_counts[src] += 1
        return True

    # 1. Keep every clean leak-free v1 triplet.
    for t in v1_triplets:
        _emit(str(t["id"]), str(t["source"]), str(t["service"]), str(t["anchor_raw"]), str(t["positive_rb"]), str(t["negative_rb"]))

    # 2. Add disjoint format augmentations + 2nd hardest cross-service negative (harder for rare runbooks!).
    for t in v1_triplets:
        raw = str(t["anchor_raw"])
        svc = str(t["service"])
        pos_rb = str(t["positive_rb"])
        neg1_rb = str(t["negative_rb"])
        if pos_rb not in rb_idx:
            continue
        neg2_rb = _pick_cross_service_hard_neg(pos_rb, neg1_rb, svc, rb_names, d_lora, rb_idx)
        is_rare = rb_counts[pos_rb] <= 4

        # Focused error-line slice (strips SO forum prose + noisy hex/IP/UUIDs) — applied to all real logs!
        if str(t["source"]).startswith(("real_", "al_")):
            focused = _focused_error_slice(raw)
            if len(focused) >= 24 and _norm_text(focused) != _norm_text(raw):
                _emit(f"{t['id']}__focus", "aug_error_slice", svc, focused, pos_rb, neg1_rb)

        # Distinct wrapper augmentations (ECS NDJSON / RFC-3164 syslog / YAML envelope).
        if is_rare:
            _emit(f"{t['id']}__ecs", "aug_ecs_ndjson", svc, _ecs_ndjson(raw, svc, rng), pos_rb, neg2_rb)
            _emit(f"{t['id']}__sys", "aug_syslog_3164", svc, _syslog_rfc3164(raw, svc, rng), pos_rb, neg1_rb)
            if rb_counts[pos_rb] <= 2:
                _emit(f"{t['id']}__yml", "aug_yaml_env", svc, _yaml_envelope(raw, svc, rng), pos_rb, neg2_rb)
        else:
            # For frequent runbooks, sample 1 random wrapper to preserve balance without dominating.
            kind = rng.choice(("ecs", "sys", "yml"))
            wrapped = (
                _ecs_ndjson(raw, svc, rng)
                if kind == "ecs"
                else (_syslog_rfc3164(raw, svc, rng) if kind == "sys" else _yaml_envelope(raw, svc, rng))
            )
            _emit(f"{t['id']}__w_{kind}", f"aug_{kind}_sample", svc, wrapped, pos_rb, neg2_rb)

    # Hard leak check across EVERY single row in v2!
    assert all(
        t["id"] not in bad_ids and _norm_text(t["anchor_raw"]) not in bad_norms for t in v2_triplets
    ), "HOLDOUT OR FORMAT-DRIFT LEAK DETECTED!"

    V2_DIR.mkdir(parents=True, exist_ok=True)
    out_trip = V2_DIR / "train_triplets.jsonl"
    with out_trip.open("w", encoding="utf-8") as fh:
        for t in v2_triplets:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    for fname in ("train_hard_neg_pairs.jsonl", "eval_cal_queries.jsonl", "runbooks_corpus.json"):
        shutil.copy2(V1_DIR / fname, V2_DIR / fname)

    summary = {
        "v1_triplets": len(v1_triplets),
        "v2_triplets": len(v2_triplets),
        "unique_positive_runbooks": len({t["positive_rb"] for t in v2_triplets}),
        "counts_by_source": dict(aug_counts),
        "rare_runbooks_le_2_before": sum(1 for c in rb_counts.values() if c <= 2),
        "rare_runbooks_le_2_after": sum(1 for c in Counter(t["positive_rb"] for t in v2_triplets).values() if c <= 2),
        "forbidden_holdout_ids_checked": len(bad_ids),
        "forbidden_texts_checked_incl_drift": len(bad_norms),
        "holdout_and_drift_leaks": 0,
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote drop-in Colab bundle to {V2_DIR}")


if __name__ == "__main__":
    main()
