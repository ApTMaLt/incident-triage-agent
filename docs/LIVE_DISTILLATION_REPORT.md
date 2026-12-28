# Live Closed-Loop Distillation Report — Phase 6b (`unseen_v3`)

**Scope:** frozen `data/incident_factory/unseen_v3_episodes.jsonl` (commit `db86fd2`). All mutations (runbooks copy, ChromaDB, drafts, feedback JSONL, SRE-Jev model copy) happen inside `tempfile.TemporaryDirectory()`. Production `data/runbooks/`, `data/jev_models/router_model.json`, `data/jev_models/feedback_dataset.jsonl` and the frozen episode files are never modified.

**Teacher model:** `deepseek-v4.1-flash` via an OpenAI-compatible remote endpoint configured through local environment variables (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`); the endpoint URL and key are not committed. Equivalent cost uses public DeepSeek off-peak reference rates `$0.15` / `$0.60` per 1M input/output tokens. Actual corporate-endpoint spend is `$0.00`; the dollar figures below are equivalent public-API cost for the measured real tokens.

## 1. Run 1 — Cold Teacher Synthesis

The deterministic layer localized the service and config drift and recorded no matching runbook (`SAFE_ABSTAIN`), then escalated to the live Teacher LLM. The Teacher response was sanitized and passed through `CommandRiskGuardrail`; the draft was written to a temporary drafts directory.

| Episode | Deterministic service | Deterministic route | Top runbook (no exact match) | Config drift | Latency | Prompt tokens | Completion tokens | Cost | Draft | Commands (total / passed / filtered) |
|---|---|---|---|---|---:|---:|---:|---:|---|---|
| `u3_pg_lock_timeout` | `postgresql` | `SAFE_ABSTAIN` | `mysql_lock_wait_timeout.md` | lock_timeout None -> 50 | 15.709 s | 545 | 1650 | $0.001072 | `auto_postgresql_86687202.md` | 5 / 5 / 0 |
| `u3_redis_maxclients` | `redis` | `SAFE_ABSTAIN` | `postgresql_pool_exhaustion.md` | maxclients 10000 -> 5 | 8.653 s | 732 | 932 | $0.000669 | `auto_redis_3c3915e8.md` | 5 / 5 / 0 |

**Cold summary:** `2/2` completed, `3859` tokens (`1277` prompt / `2582` completion), equivalent cost `$0.001741`, mean latency `12.181 s`, `2` drafts, commands `10` total / `10` passed / `0` filtered.

### Guardrail detail

| Episode | Command | Risk level | Safety note |
|---|---|---|---|
| `u3_pg_lock_timeout` | `psql -c "SHOW lock_timeout;"` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |
| `u3_pg_lock_timeout` | `psql -c "SELECT d.datname, r.rolname, s.setconfig FROM pg_db_role_setting s LEFT JOIN pg_database d ON d.oid = s.setdatabase LEFT JOIN pg_roles r ON r.oid = s.s` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |
| `u3_pg_lock_timeout` | `psql -c "SELECT pid, usename, datname, state, wait_event_type, wait_event, query FROM pg_stat_activity WHERE wait_event_type = 'Lock';"` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |
| `u3_pg_lock_timeout` | `psql -d <db_name> -c "ALTER DATABASE <db_name> RESET lock_timeout;"` | `NEEDS_APPROVAL` | Alters database configuration or schema |
| `u3_pg_lock_timeout` | `psql -d <db_name> -c "SHOW lock_timeout;"` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |
| `u3_redis_maxclients` | `redis-cli -h <redis-host> -p 6379 CONFIG GET maxclients` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |
| `u3_redis_maxclients` | `redis-cli -h <redis-host> -p 6379 INFO clients` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |
| `u3_redis_maxclients` | `redis-cli -h <redis-host> -p 6379 CLIENT LIST \| head -n 50` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |
| `u3_redis_maxclients` | `redis-cli -h <redis-host> -p 6379 CONFIG SET maxclients 10000` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |
| `u3_redis_maxclients` | `redis-cli -h <redis-host> -p 6379 CONFIG REWRITE` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |

## 2. Run 2 — Human Approve, Promote, Feedback and SRE-Jev Replay

Each draft was promoted into the temporary `runbooks/` copy and indexed into the temporary ChromaDB via `RunbookService.save_and_index`. Cleaned positive feedback (`sample_weight=2.0`) was appended to the temporary `feedback_dataset.jsonl` using the production feedback schema (no `telemetry_grounded` field). SRE-Jev was retrained on a temporary copy of the production model using the base training pool plus the weighted feedback, with the strict shadow-swap gates.

| Episode | Draft | Promoted runbook | Chunks indexed | Total runbooks | Feedback weight |
|---|---|---|---:|---:|---:|
| `u3_pg_lock_timeout` | `auto_postgresql_86687202.md` | `auto_postgresql_86687202.md` | 4 | 101 | 2.0 |
| `u3_redis_maxclients` | `auto_redis_3c3915e8.md` | `auto_redis_3c3915e8.md` | 4 | 102 | 2.0 |

### Retraining summary

| Metric | Value |
|---|---|
| Base pool rows | 3107 |
| Vectorized base rows | 3055 |
| Feedback rows | 2 |
| Train / calibration rows | 2163 / 894 |
| Baseline balanced accuracy | 0.9469 |
| `swapped` | `True` |
| Swap reason | `shadow_swap_accepted` |
| Candidate version | `v20261228214031` |
| `bal_acc` | 0.9542 |
| `fast_path_error_rate` (gate @0.90) | 0.0144 |
| `tau_hi` / `tau_lo` | 0.99 / 0.39 |
| `cal_fpr_upper_95` | 0.0190 |
| Calibration `hard_neg_fpr` | 0.0000 |
| Calibration `neg_fpr` | 0.0015 |
| Calibration `service_mismatch_fast` | 0 |

| Feedback row | Before probability | After probability |
|---|---:|---:|
| 1 | 0.9771 | 0.9786 |
| 2 | 0.8479 | 0.8625 |

## 3. Run 2 — Warm Replay (Exact / EN Paraphrase + Noise / RU Paraphrase)

Each variant was replayed against the temporary updated index and the retrained SRE-Jev. `strict_rule` is the deterministic exact/token rule against the newly promoted runbook; `SRE-Jev` is the retrained calibrated router. The system route uses the strict rule first, then SRE-Jev. No threshold tuning or wording rewrite was applied.

| Episode | Variant | Hit new runbook | Strict rule | Strict route | SRE-Jev route | SRE-Jev prob | System route | Latency | LLM calls | Cost |
|---|---|---|---|---|---|---:|---|---:|---:|---:|
| `u3_pg_lock_timeout` | `exact` | YES | HIT | `FAST_PATH` | `SLOW_PATH` | 0.9786 | `FAST_PATH` | 0.0731 s | 0 | $0.000000 |
| `u3_pg_lock_timeout` | `en_paraphrase_noise` | YES | HIT | `FAST_PATH` | `SAFE_ABSTAIN` | 0.0848 | `FAST_PATH` | 0.0214 s | 0 | $0.000000 |
| `u3_pg_lock_timeout` | `ru_paraphrase` | YES | HIT | `FAST_PATH` | `SLOW_PATH` | 0.9417 | `FAST_PATH` | 0.0231 s | 0 | $0.000000 |
| `u3_redis_maxclients` | `exact` | YES | HIT | `FAST_PATH` | `SLOW_PATH` | 0.8625 | `FAST_PATH` | 0.0016 s | 0 | $0.000000 |
| `u3_redis_maxclients` | `en_paraphrase_noise` | YES | HIT | `FAST_PATH` | `SLOW_PATH` | 0.9304 | `FAST_PATH` | 0.0182 s | 0 | $0.000000 |
| `u3_redis_maxclients` | `ru_paraphrase` | YES | HIT | `FAST_PATH` | `SLOW_PATH` | 0.7318 | `FAST_PATH` | 0.0168 s | 0 | $0.000000 |

**Warm summary:** `6/6` hit the new runbook; strict rule `6/6`; SRE-Jev `FAST_PATH` `0/6` (`SLOW_PATH` `5`, `SAFE_ABSTAIN` `1`); system local `FAST_PATH` `6/6` (`100.0%`); mean latency `0.0257 s` (max `0.0731 s`); LLM calls `0`; cost `$0.000000`.

## 4. Negative Control — Remaining Uncovered `unseen_v3` Episodes

The remaining uncovered episodes were replayed against the same temporary updated index and retrained SRE-Jev. The table reports the retrained SRE-Jev route and probability, whether it was a false `FAST_PATH`, and whether the deterministic strict rule falsely hit a learned runbook.

| Episode | Top runbook | SRE-Jev route | SRE-Jev prob | False FAST_PATH | Strict rule hit |
|---|---|---|---:|---|---|
| `u3_pg_idle_in_tx` | `auto_postgresql_86687202.md` | `SAFE_ABSTAIN` | 0.0113 | NO | NO |
| `u3_nginx_proxy_timeout` | `nginx_504_gateway_timeout.md` | `SLOW_PATH` | 0.9073 | NO | NO |
| `u3_cascade_redis_latency_pg` | `postgresql_pool_exhaustion.md` | `SLOW_PATH` | 0.7613 | NO | NO |

**Negative control summary:** retrained SRE-Jev false `FAST_PATH` `0/3`; system false `FAST_PATH` `0/3`; strict-rule false hits `0/3`.

## 5. Honest Findings & Limitations

- **Cold synthesis is real and cheap:** the live Teacher produced two sanitized draft runbooks for `$0.001741` equivalent cost and `3859` tokens; all commands passed the guardrail (`0` filtered). Guardrail risk distribution: `NEEDS_APPROVAL` 10. No command was `DESTRUCTIVE_BLOCKED`, but the generated commands were classified `NEEDS_APPROVAL` (operator review), not `SAFE_READONLY`.
- **Replay retraining improved the learned-fault probabilities slightly:** `before_probs=[0.9771, 0.8479]` -> `after_probs=[0.9786, 0.8625]` with `swapped=True`, `bal_acc=0.9542`, `tau_hi=0.99`, `tau_lo=0.39`, `cal_fpr_upper_95=0.0190`. Both probabilities remain below `tau_hi=0.99`, so SRE-Jev alone does not fast-path the learned faults.
- **Negative control:** the retrained SRE-Jev produced `0/3` false `FAST_PATH` on the remaining uncovered episodes; the deterministic strict rule produced `0/3` false hits. The strict gates (`hard_neg_fpr == 0.0`, `service_mismatch_fast == 0`, `CommandRiskGuardrail`) were not weakened.
- **Warm variants:** the deterministic exact/token rule hit `6/6` variants at `$0.000000` and mean latency `0.0257 s`. The retrained SRE-Jev `FAST_PATH` fired `0/6` variants (`SLOW_PATH` `5`, `SAFE_ABSTAIN` `1`). The two feedback rows follow the production feedback schema (no `telemetry_grounded` field), so the retrained model does not learn a spurious `telemetry_grounded` coefficient; with only two feedback rows at weight 2.0 among 2163 training rows, the linear model's warm probabilities stay below the conservative `tau_hi=0.99`. Any variant below `tau_hi` is reported honestly and would escalate to the Teacher if the strict rule were absent; no threshold was tuned and no wording was rewritten.
- **Production files untouched:** the runbooks, production model, production feedback dataset and frozen episodes were not modified; all changes were confined to the temporary directory.

## 6. Reproducing

```bash
# Remote endpoint/key are supplied via local environment variables and never committed.
LLM_BASE_URL=... LLM_MODEL=deepseek-v4.1-flash LLM_API_KEY=... \
  PYTHONPATH=/tmp/opencode/pylibs:. python3 scripts/eval_live_distillation_e2e.py
```
