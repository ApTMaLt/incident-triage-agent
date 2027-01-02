# Tasks

## 1. Stage-1.5 Single-Pair Gray-Zone Verifier

- [x] 1.1 Add Stage-1.5 config flags in `src/core/config.py` and `.env.example` (`jev_stage15_enabled: bool = False`, `jev_stage15_min_p: float = 0.30`, `jev_stage15_fast_threshold: float = 0.85`, `jev_stage15_abstain_threshold: float = 0.15`, `jev_stage15_timeout_seconds: float = 0.8`); verify defaults via unit tests.
- [x] 1.2 Create `src/jev/stage15_verifier.py` wrapping `RunbookReranker._get_scores()` with `batch=1`, truncated query/top-1 symptom doc budget, bounded thread-pool timeout, and fail-safe fallback returning `None` on error/timeout; verify with unit tests in `tests/test_stage15_verifier.py`.
- [x] 1.3 Wire `stage15_verifier` into `src/agent/fast_path.py` strictly for gray-zone candidates with zero hard-guard blocks, logging `stage15_score` and `stage15_latency_ms` in shadow/audit records; verify with unit tests covering promote, reject, skipped-outside-gray-zone, skipped-on-guard, and timeout fallback.

## 2. Origin Precedence & Guarded Teacher-LLM Expansion

- [x] 2.1 Add `origin: str = "human_verified"` to `ExemplarRecord` and idempotent SQLite `PRAGMA table_info` migration + `jev_teacher_expansion_enabled: bool = False` / `jev_teacher_expansion_ttl_days: int = 30` in `src/jev/exemplar_memory.py` and `src/core/config.py`; enforce `human_verified` precedence over `teacher_expanded` and shorter TTL for `teacher_expanded`; verify with SQLite + JSON tests in `tests/test_exemplar_expansion.py`.
- [x] 2.2 Create `src/jev/exemplar_expander.py` implementing `expand_exemplar_cluster()` (hard caps: `<= 4` positives, `<= 3` sibling negatives, `sanitize_log()`, optional `normalize_for_exemplar()`, zero blocking when invoked asynchronously from feedback); verify with mocked LLM tests covering caps, secret redaction, and malformed JSON handling.

## 3. Symptom-Only Indexing & LoRA v3 Training Plan

- [x] 3.1 Create `scripts/build_symptom_index_docs.py` extracting Title + Error Signature + Symptoms + Root Cause (excluding `## Remediation` bash blocks, leaving source `.md` untouched) to JSONL; verify with unit tests in `tests/test_symptom_index_and_lora_v3.py`.
- [x] 3.2 Create `scripts/train_lora_v3_ood_hinge.py` (with lazy `torch`/`peft` imports and pure-NumPy `compute_ood_hinge_loss_np()`) and `docs/LORA_V3_TRAINING_PLAN.md` specifying Colab T4 hyperparameters, `m_neg=0.35` hard-tail mining, `m_pos=0.78`, ONNX FP16 export, and dual-gate promotion criteria (`neg_p95_cos < 0.6437`, RU recall non-regression, `SO_608_clean` FPR <= 1%, `wrb == 0`); verify pure-NumPy loss unit tests without `torch`.

## 4. Verification

- [x] 4.1 Run `pytest` on all touched/new test modules, `ruff check` on all modified/created Python files, and `openspec validate jev-stage15-and-lora-v3 --strict`, confirming zero failures or warnings.

## Workflow follow-up

- Run `/openspec-apply-change jev-stage15-and-lora-v3` in `incident_triage_agent_v4` when ready to implement the CPU-safe runtime hooks, scripts, and tests.
- Run GPU training on Colab T4 following `docs/LORA_V3_TRAINING_PLAN.md`, then validate promoted weights with `scripts/retrain_jev_3084.py` before enabling flags in production.
