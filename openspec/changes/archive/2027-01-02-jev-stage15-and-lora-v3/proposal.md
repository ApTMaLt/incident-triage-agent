# Proposal

## Why

After `jev-closed-loop-fixes` and `jev-cpu-recall-upgrades` are archived, the remaining hard recall ceiling on cold/open-world incidents (`SO_608_clean`, `Real240`, `R6`) comes from three fundamental bi-encoder limits:
1. A bi-encoder computes `q_emb` and `d_emb` separately, leaving ~20–33% of covered incidents overlapping with the `neg_p95_cos = 0.644` negative tail in the gray zone (`0.30 <= p < tau_hi`) — where token-level cross-attention resolves `lock_timeout` vs `statement_timeout`, `502` vs `504`, and Q&A posts vs crash logs.
2. One verified human approval stores only a single point in `ExemplarMemory`, so valid RU/EN paraphrases or format shifts miss the safe `0.90` threshold without risking a lower global cutoff.
3. Indexing whole runbooks (including shared `## Remediation` bash commands) inflates false similarity across unrelated runbooks, and MNRL alone optimizes relative rank rather than pushing the 95–99th percentile OOD tail down.

## What Changes

- **Stage-1.5 single-pair gray-zone cross-encoder verifier (CPU, opt-in)**:
  - Add `src/jev/stage15_verifier.py` wrapping `RunbookReranker` (`fastembed` / ONNX INT8 multilingual cross-encoder, `batch=1`, truncated top-1 pair) invoked **only** when `JEV_STAGE15_ENABLED=true`, no hard safety guard fires, and `tau_lo <= p < tau_hi`.
  - Enforce hard timeout (`JEV_STAGE15_TIMEOUT_SECONDS`, default `0.8s`), calibrated pass/abstain thresholds (`JEV_STAGE15_FAST_THRESHOLD`, `JEV_STAGE15_ABSTAIN_THRESHOLD`), and fail-safe fallback to `FAST_ASSIST` / `SLOW_PATH` on load error or timeout.
  - Record Stage-1.5 invocations and scores in shadow/audit logs (`stage15_score`, `stage15_latency_ms`).
- **Guarded Teacher-LLM exemplar expansion (opt-in)**:
  - Add backward-compatible `origin` (`"human_verified"` vs `"teacher_expanded"`) and `ttl_days` handling to `ExemplarMemory` (additive SQLite `ALTER TABLE` migration with safe default `'human_verified'`).
  - Enforce strict anti-poisoning rules: `teacher_expanded` records are opt-in (`JEV_TEACHER_EXPANSION_ENABLED=false` default), capped per approval (`<= 4` positive paraphrases + `<= 3` sibling negatives), sanitized via `sanitize_log()` + `normalize_for_exemplar()`, expire on a shorter TTL (`JEV_TEACHER_EXPANSION_TTL_DAYS=30`), and **never** override a `human_verified` exemplar at lookup time.
  - Expose an explicit helper (`expand_exemplar_cluster()`) callable from a background task or offline script, keeping `POST /api/v1/feedback` non-blocking.
- **Symptom-only index builder & LoRA v3 GPU training spec**:
  - Add `scripts/build_symptom_index_docs.py` generating symptom-only search documents (Title + Error Signature + Symptoms + Root Cause, stripping `## Remediation`/bash blocks) while keeping full runbooks intact for response generation.
  - Add a concrete, reproducible training script/notebook spec (`scripts/train_lora_v3_ood_hinge.py` + `docs/LORA_V3_TRAINING_PLAN.md`) combining MNRL with explicit **OOD-tail hinge loss** (`m_neg=0.35`, hard-tail top-10% weighting) and positive margin loss (`m_pos=0.78`), targeting `neg_p95_cos` reduction and dual-gate promotion against `SO_608_clean` and Russian holdouts.

## Capabilities

### New Capabilities
- `stage15-gray-zone-verifier`: Optional single-pair (`batch=1`) INT8 cross-encoder verifier invoked strictly in the gray zone with SLA timeout, fail-safe fallback, and audit logging.
- `teacher-exemplar-expansion`: Opt-in, bounded, sanitized Teacher-LLM exemplar cluster + sibling negative moat expansion with `origin` precedence and shorter TTL so synthetic records cannot override or poison `human_verified` memory.
- `lora-v3-symptom-index-plan`: Symptom-only runbook indexing builder (stripping `## Remediation` bash blocks for retrieval) and reproducible OOD-tail hinge loss LoRA v3 training specification with dual-gate acceptance criteria.

### Modified Capabilities
<!-- None: preserves all existing jev-exemplar-lifecycle, jev-audit-and-retraining, exemplar-entity-normalization, jev-background-zscore-and-signals, and jev-risk-tiered-fast-assist requirements unchanged. -->

## Impact

- **Core / Verifier**: `src/jev/stage15_verifier.py` (new), `src/jev/exemplar_memory.py` (additive optional `origin` column), `src/jev/arbiter.py`, `src/agent/fast_path.py`, `src/core/config.py`, `.env.example`
- **Expansion**: `src/jev/exemplar_expander.py` (new), `src/api/routes/feedback.py` (optional non-blocking hook when enabled)
- **Offline / GPU R&D**: `scripts/build_symptom_index_docs.py` (new), `scripts/train_lora_v3_ood_hinge.py` (new, opt-in GPU deps), `docs/LORA_V3_TRAINING_PLAN.md` (new)
- **Tests**: Unit/integration tests using mocked `scorer_fn` and mocked LLM client — zero GPU or network download required for CI.
- **Safety / Rollback**: All new runtime features default to `false` (`JEV_STAGE15_ENABLED=false`, `JEV_TEACHER_EXPANSION_ENABLED=false`).
