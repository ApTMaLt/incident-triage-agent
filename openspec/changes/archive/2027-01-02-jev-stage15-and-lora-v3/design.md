# Design

## Context

See `proposal.md` for motivation and scope. On `v4.3.0` (after archiving `jev-closed-loop-fixes` and `jev-cpu-recall-upgrades`):
- `src/rag/reranker.py` already provides `RunbookReranker` wrapping `fastembed.rerank.cross_encoder.TextCrossEncoder` with lazy loading, injected `scorer_fn`, and clean error fallback.
- `src/jev/exemplar_memory.py` stores records in SQLite WAL (`.db`) or JSON with `embedding_model`/`embedding_dim` locks, `version` sync across workers, `ttl_days` filtering, and `list_records()` / `delete()`.
- `src/jev/arbiter.py` already enforces hard guards (`service_mismatch`, `has_unmatched_config_drift`, `cascade_upstream_detected`) before `ExemplarMemory` and parametric `FAST_PATH`, plus optional `FAST_ASSIST`.
- GPU training (Colab T4) is **not** run in CI or API runtime; `torch`/`peft`/`sentence-transformers` stay strictly outside core `requirements.txt`.

## Goals / Non-Goals

**Goals:**
- Resolve hard gray-zone pairs (`0.30 <= p < tau_hi`) with a single-pair (`batch=1`) CPU cross-encoder while keeping obvious `FAST_PATH` and `SAFE_ABSTAIN` requests at <0.05 s.
- Allow safe, bounded Teacher-LLM expansion around verified `human_verified` incidents without risking echo-chamber poisoning or overriding human labels.
- Decouple retrieval indexing text (Symptoms + Error Signatures + Root Cause) from response text (full Markdown runbook with `## Remediation`).
- Provide a reproducible, leak-free OOD-tail hinge loss LoRA v3 recipe targeting `neg_p95_cos` without breaking core CPU-only installs.

**Non-Goals:**
- Running Stage-1.5 on top-5 candidates or on every request (rejected in Stage 14 due to 2.6–4.7 s CPU latency).
- Auto-enabling Stage-1.5 or Teacher expansion in production before benchmark verification on `SO_608_clean`, `Real240`, and `in_stack_v1`.
- Adding `torch`/`transformers`/`peft` to core `requirements.txt`.

## Decisions

### 1. Stage-1.5 single-pair gray-zone verifier (`src/jev/stage15_verifier.py`)
- **Decision**: Wrap `RunbookReranker._get_scores(query, [top1_doc])` with:
  - Hard input budget: query truncated to 600 chars, top-1 runbook document (symptom-only excerpt preferred!) truncated to 900 chars (`<= ~384` tokens).
  - Executed via a bounded `ThreadPoolExecutor(max_workers=1)` with `timeout=settings.jev_stage15_timeout_seconds` (default `0.8s`).
  - Only invoked when ALL hold:
    - `jev_stage15_enabled=True`
    - no hard guard fired (`service_mismatch`, `has_unmatched_config_drift`, `cascade_upstream_detected`)
    - `stage15_min_p <= p < tau_hi` (default `stage15_min_p = 0.30`)
  - Verdict mapping:
    - `score >= jev_stage15_fast_threshold` -> promote to `FAST_PATH` (`reason="stage15_verified_match"`)
    - `score <= jev_stage15_abstain_threshold` -> `SAFE_ABSTAIN` (`reason="stage15_rejected"`)
    - otherwise -> keep `FAST_ASSIST` (if enabled) or `SLOW_PATH`
  - Timeout/exception -> log debug warning and return `None` (caller preserves original `FAST_ASSIST` / `SLOW_PATH` decision).
- **Rationale**: Reuses existing `RunbookReranker` abstraction, keeps tail latency bounded, and stays 100% testable offline via injected `scorer_fn`.

### 2. Additive `origin` precedence & Teacher-LLM expansion
- **Decision**:
  - In `src/jev/exemplar_memory.py`, add optional `origin: str = "human_verified"` on `ExemplarRecord` and idempotent SQLite migration (`ALTER TABLE exemplars ADD COLUMN origin TEXT NOT NULL DEFAULT 'human_verified'` guarded by `PRAGMA table_info(exemplars)`).
  - In `lookup()`, track best positive and negative similarities separately for `human_verified` vs `teacher_expanded` records. When a `human_verified` record meets the similarity threshold, `teacher_expanded` records cannot override its label/source.
  - Apply shorter TTL `jev_teacher_expansion_ttl_days` (default `30` days) to rows with `origin="teacher_expanded"` even when `jev_exemplar_ttl_days=0`.
  - In `src/jev/exemplar_expander.py`, define `expand_exemplar_cluster()` accepting an injected `llm_generate_fn` returning JSON `{positives: [...], sibling_negatives: [...]}`:
    - Cap strictly at `<= 4` positive paraphrases and `<= 3` sibling negatives.
    - Reject empty strings, duplicates, or items that contain obvious secrets after sanitization; pass every item through `sanitize_log()` and (when enabled) `normalize_for_exemplar()`.
    - Default `jev_teacher_expansion_enabled=False` and run asynchronously / explicitly so `POST /api/v1/feedback` never blocks on LLM calls.
- **Rationale**: Directly mitigates the `LoRA v2` synthetic-wrapper regression risk and prevents a single bad Teacher generation from overriding operator judgment.

### 3. Symptom-only indexing & OOD-tail hinge loss LoRA v3
- **Decision**:
  - `scripts/build_symptom_index_docs.py` extracts `# Title`, `- Error signature:`, `## Symptoms`, and `## Root Cause` sections (explicitly dropping `## Remediation` / fenced bash blocks unless a file lacks symptom sections, in which case it falls back cleanly with a warning flag). Writes output JSONL for indexing/embedding experiments without mutating source `data/runbooks/*.md`.
  - `scripts/train_lora_v3_ood_hinge.py` documents and implements the GPU training loop (`loss = lambda_mnrl * L_mnrl + lambda_ood * mean(hard_tail(max(0, cos(q_neg, d_top1) - 0.35)^2)) + lambda_pos * mean(max(0, 0.78 - cos(q_pos, d^+))^2)`), guarded by lazy `torch` imports so CPU-only environments can still import helper loss functions / run validation tests (`compute_ood_hinge_loss_np` in pure NumPy for CI verification!).
  - `docs/LORA_V3_TRAINING_PLAN.md` captures exact Colab T4 hyperparameters, chronological split rules, dual-gate promotion criteria (`neg_p95_cos` strictly below v1's `0.6437`, RU recall non-regression, `SO_608_clean` FPR <= 1% with `wrb == 0`), and ONNX FP16 export steps.

## Risks / Trade-offs

- [CPU latency spike on slow hosts when Stage-1.5 runs on a large gray-zone batch] -> Mitigation: Default `jev_stage15_enabled=False`, `batch=1`, 900-char doc cap, `0.8s` hard timeout falling back to `SLOW_PATH`/`FAST_ASSIST`, and benchmark latency before enabling.
- [Teacher-LLM negative moat accidentally blocks a valid variant of the same incident] -> Mitigation: Strict cap (`<= 3`), `origin="teacher_expanded"` with 30-day TTL, inability to override `human_verified`, and easy deletion in `/ui` Exemplar Memory panel.
- [Symptom-only index could drop useful diagnostic keywords hidden inside `## Remediation`] -> Mitigation: Keep `data/runbooks/*.md` untouched and validate symptom-only vs whole-runbook via side-by-side retrieval recall + `neg_p95_cos` before replacing production ChromaDB.

## Migration Plan

1. Deploy with `JEV_STAGE15_ENABLED=false` and `JEV_TEACHER_EXPANSION_ENABLED=false`.
2. Existing `exemplar_memory.db` files automatically gain `origin TEXT NOT NULL DEFAULT 'human_verified'` via idempotent `PRAGMA table_info` check.
3. Run offline Stage-1.5 benchmark on `SO_608_clean` / `Real240` and Colab T4 LoRA v3 run following `docs/LORA_V3_TRAINING_PLAN.md`.
4. Enable each flag independently only after passing dual-gate FPR <= 1% checks.
