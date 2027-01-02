# lora-v3-symptom-index-plan Specification

## Purpose

Separates symptom-only runbook retrieval indexing from full-runbook response generation and defines a reproducible OOD-tail hinge loss LoRA v3 training workflow targeting `neg_p95_cos` reduction under dual-gate acceptance criteria.

## Requirements

### Requirement: Symptom-only runbook document extraction
`scripts/build_symptom_index_docs.py` SHALL extract Title, Error Signature, Symptoms, and Root Cause sections from Markdown runbooks into a separate JSONL index artifact while excluding `## Remediation` command blocks and leaving source `.md` files unmodified.

#### Scenario: Remediation bash commands are excluded from symptom-only index text
- **WHEN** `scripts/build_symptom_index_docs.py` processes a runbook containing `## Symptoms`, `## Root Cause`, and `## Remediation` bash blocks
- **THEN** the generated JSONL entry preserves symptom/signature/root-cause text, excludes the remediation commands, and leaves the source `.md` file untouched

### Requirement: OOD-tail hinge loss and dual-gate LoRA v3 training plan
The repository SHALL include `scripts/train_lora_v3_ood_hinge.py` (with lazy GPU imports and a pure-NumPy testable loss helper) and `docs/LORA_V3_TRAINING_PLAN.md` specifying MNRL plus OOD-tail hinge loss (`m_neg=0.35`, hard-tail mining) and positive margin loss (`m_pos=0.78`), with explicit acceptance gates against `SO_608_clean` and Russian holdouts.

#### Scenario: Pure-NumPy OOD-tail hinge loss penalizes negatives above margin and positives below margin
- **WHEN** `compute_ood_hinge_loss_np()` evaluates `neg_cos=[0.65, 0.20]` with `m_neg=0.35` and `pos_cos=[0.60, 0.85]` with `m_pos=0.78`
- **THEN** only the `0.65` negative contributes to the OOD penalty and only the `0.60` positive contributes to the positive margin penalty

#### Scenario: Core CPU-only imports succeed without torch installed
- **WHEN** `scripts/train_lora_v3_ood_hinge.py` is imported in an environment without `torch` or `peft`
- **THEN** importing the module and calling `compute_ood_hinge_loss_np()` succeed cleanly without `ModuleNotFoundError`
