# Live Closed-Loop Distillation Report — Phase 6b (`unseen_v3`)

**Scope:** frozen `data/incident_factory/unseen_v3_episodes.jsonl` (commit `db86fd2`). All mutations (runbooks copy, ChromaDB, drafts, feedback JSONL, SRE-Jev model copy) happen inside `tempfile.TemporaryDirectory()`. Production `data/runbooks/`, `data/jev_models/router_model.json`, `data/jev_models/feedback_dataset.jsonl` and the frozen episode files are never modified.

**Teacher model:** `glm-5.3-flash` via an OpenAI-compatible remote endpoint configured through local environment variables (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`); the endpoint URL and key are not committed. Equivalent cost uses public DeepSeek off-peak reference rates `$0.15` / `$0.60` per 1M input/output tokens. Actual corporate-endpoint spend is `$0.00`; the dollar figures below are equivalent public-API cost for the measured real tokens.

## 1. Run 1 — Cold Teacher Synthesis

The deterministic layer localized the service and config drift and recorded no matching runbook (`SAFE_ABSTAIN`), then escalated to the live Teacher LLM. The Teacher response was sanitized and passed through `CommandRiskGuardrail`; the draft was written to a temporary drafts directory.

| Episode | Deterministic service | Deterministic route | Top runbook (no exact match) | Config drift | Latency | Prompt tokens | Completion tokens | Cost | Draft | Commands (total / passed / filtered) |
|---|---|---|---|---|---:|---:|---:|---:|---|---|
| `u3_pg_lock_timeout` | `postgresql` | `SAFE_ABSTAIN` | `mysql_lock_wait_timeout.md` | lock_timeout None -> 50 | 19.549 s | 530 | 3165 | $0.001978 | `auto_postgresql_86687202.md` | 9 / 9 / 0 |
| `u3_redis_maxclients` | `redis` | `SAFE_ABSTAIN` | `postgresql_pool_exhaustion.md` | maxclients 10000 -> 5 | 5.488 s | 729 | 1008 | $0.000714 | `auto_redis_0c94048a.md` | 7 / 7 / 0 |

**Cold summary:** `2/2` completed, `5432` tokens (`1259` prompt / `4173` completion), equivalent cost `$0.002693`, mean latency `12.518 s`, `2` drafts, commands `16` total / `16` passed / `0` filtered.

### Guardrail detail

| Episode | Command | Risk level | Safety note |
|---|---|---|---|
| `u3_pg_lock_timeout` | `# --- read-only inspection ---` | `NEEDS_APPROVAL` | Unrecognized command requires operator review |
| `u3_pg_lock_timeout` | `psql -Atc "SHOW lock_timeout;"` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |
| `u3_pg_lock_timeout` | `psql -c "SELECT name, setting, unit, source, sourcefile, sourceline FROM pg_settings WHERE name='lock_timeout';"` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |
| `u3_pg_lock_timeout` | `psql -c "SELECT d.datname AS database, r.rolname AS role, s.setconfig FROM pg_db_role_setting s LEFT JOIN pg_database d ON d.oid=s.setdatabase LEFT JOIN pg_role` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |
| `u3_pg_lock_timeout` | `psql -c "SELECT pid, usename, state, wait_event_type, wait_event, now()-xact_start AS xact_age, left(query,80) AS query FROM pg_stat_activity WHERE state<>'idle` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |
| `u3_pg_lock_timeout` | `psql -c "SELECT locktype, relation::regclass AS rel, mode, granted, pid FROM pg_locks WHERE relation='items'::regclass;"` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |
| `u3_pg_lock_timeout` | `# --- low-risk fix (pick one; applies to new connections) ---` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |
| `u3_pg_lock_timeout` | `psql -c "ALTER DATABASE <app_db> RESET lock_timeout;"` | `NEEDS_APPROVAL` | Alters database configuration or schema |
| `u3_pg_lock_timeout` | `psql -c "ALTER DATABASE <app_db> SET lock_timeout = '5s';"` | `NEEDS_APPROVAL` | Alters database configuration or schema |
| `u3_redis_maxclients` | `redis-cli CONFIG GET maxclients` | `NEEDS_APPROVAL` | Unrecognized command requires operator review |
| `u3_redis_maxclients` | `redis-cli INFO clients \| grep -E 'connected_clients\|blocked_clients\|maxclients'` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |
| `u3_redis_maxclients` | `redis-cli CLIENT LIST \| head -20` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |
| `u3_redis_maxclients` | `grep -n '^maxclients' /etc/redis/redis.conf 2>/dev/null \|\| grep -rn 'maxclients' /etc/redis/ 2>/dev/null` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |
| `u3_redis_maxclients` | `redis-cli CONFIG SET maxclients 10000` | `NEEDS_APPROVAL` | Unrecognized command requires operator review |
| `u3_redis_maxclients` | `redis-cli CONFIG GET maxclients` | `NEEDS_APPROVAL` | Unrecognized command requires operator review |
| `u3_redis_maxclients` | `redis-cli CONFIG REWRITE   # persists current runtime config to redis.conf; review the file diff afterwards` | `NEEDS_APPROVAL` | Compound shell syntax requires operator review |

## 2. Run 2 — Human Approve, Promote, Feedback and SRE-Jev Replay

Each draft was promoted into the temporary `runbooks/` copy and indexed into the temporary ChromaDB via `RunbookService.save_and_index`. Cleaned positive feedback (`sample_weight=2.0`) was appended to the temporary `feedback_dataset.jsonl` using the production feedback schema (no `telemetry_grounded` field). SRE-Jev was retrained on a temporary copy of the production model using the base training pool plus the weighted feedback, with the strict shadow-swap gates.

| Episode | Draft | Promoted runbook | Chunks indexed | Total runbooks | Feedback weight |
|---|---|---|---:|---:|---:|
| `u3_pg_lock_timeout` | `auto_postgresql_86687202.md` | `auto_postgresql_86687202.md` | 5 | 101 | 2.0 |
| `u3_redis_maxclients` | `auto_redis_0c94048a.md` | `auto_redis_0c94048a.md` | 5 | 102 | 2.0 |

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
| Candidate version | `v20261229140838` |
| `bal_acc` | 0.9543 |
| `fast_path_error_rate` (gate @0.90) | 0.0143 |
| `tau_hi` / `tau_lo` | 0.99 / 0.40 |
| `cal_fpr_upper_95` | 0.0191 |
| Calibration `hard_neg_fpr` | 0.0000 |
| Calibration `neg_fpr` | 0.0015 |
| Calibration `service_mismatch_fast` | 0 |

| Feedback row | Before probability | After probability |
|---|---:|---:|
| 1 | 0.9781 | 0.9798 |
| 2 | 0.5705 | 0.6174 |

## 3. Run 2 — Warm Replay (Exact / EN Paraphrase + Noise / RU Paraphrase)

Each variant was replayed against the temporary updated index and the retrained SRE-Jev. `strict_rule` is the deterministic exact/token rule against the newly promoted runbook; `SRE-Jev` is the retrained calibrated router. The system route uses the strict rule first, then SRE-Jev. No threshold tuning or wording rewrite was applied.

| Episode | Variant | Hit new runbook | Strict rule | Strict route | SRE-Jev route | SRE-Jev prob | System route | Latency | LLM calls | Cost |
|---|---|---|---|---|---|---:|---|---:|---:|---:|
| `u3_pg_lock_timeout` | `exact` | YES | HIT | `FAST_PATH` | `SLOW_PATH` | 0.9798 | `FAST_PATH` | 0.0590 s | 0 | $0.000000 |
| `u3_pg_lock_timeout` | `en_paraphrase_noise` | YES | HIT | `FAST_PATH` | `SLOW_PATH` | 0.8545 | `FAST_PATH` | 0.0286 s | 0 | $0.000000 |
| `u3_pg_lock_timeout` | `ru_paraphrase` | YES | HIT | `FAST_PATH` | `SLOW_PATH` | 0.4621 | `FAST_PATH` | 0.0255 s | 0 | $0.000000 |
| `u3_redis_maxclients` | `exact` | YES | HIT | `FAST_PATH` | `SLOW_PATH` | 0.6174 | `FAST_PATH` | 0.0034 s | 0 | $0.000000 |
| `u3_redis_maxclients` | `en_paraphrase_noise` | YES | HIT | `FAST_PATH` | `SLOW_PATH` | 0.9139 | `FAST_PATH` | 0.0239 s | 0 | $0.000000 |
| `u3_redis_maxclients` | `ru_paraphrase` | YES | HIT | `FAST_PATH` | `SLOW_PATH` | 0.9792 | `FAST_PATH` | 0.0191 s | 0 | $0.000000 |

**Warm summary:** `6/6` hit the new runbook; strict rule `6/6`; SRE-Jev `FAST_PATH` `0/6` (`SLOW_PATH` `6`, `SAFE_ABSTAIN` `0`); system local `FAST_PATH` `6/6` (`100.0%`); mean latency `0.0266 s` (max `0.0590 s`); LLM calls `0`; cost `$0.000000`.

## 4. Negative Control — Remaining Uncovered `unseen_v3` Episodes

The remaining uncovered episodes were replayed against the same temporary updated index and retrained SRE-Jev. The table reports the retrained SRE-Jev route and probability, whether it was a false `FAST_PATH`, and whether the deterministic strict rule falsely hit a learned runbook.

| Episode | Top runbook | SRE-Jev route | SRE-Jev prob | False FAST_PATH | Strict rule hit |
|---|---|---|---:|---|---|
| `u3_pg_idle_in_tx` | `auto_postgresql_86687202.md` | `SAFE_ABSTAIN` | 0.0096 | NO | NO |
| `u3_nginx_proxy_timeout` | `nginx_504_gateway_timeout.md` | `SLOW_PATH` | 0.9126 | NO | NO |
| `u3_cascade_redis_latency_pg` | `postgresql_pool_exhaustion.md` | `SLOW_PATH` | 0.7790 | NO | NO |

**Negative control summary:** retrained SRE-Jev false `FAST_PATH` `0/3`; system false `FAST_PATH` `0/3`; strict-rule false hits `0/3`.

## 5. Honest Findings & Limitations

- **Cold synthesis is real and cheap:** the live Teacher produced two sanitized draft runbooks for `$0.002693` equivalent cost and `5432` tokens; all commands passed the guardrail (`0` filtered). Guardrail risk distribution: `NEEDS_APPROVAL` 16. No command was `DESTRUCTIVE_BLOCKED`, but the generated commands were classified `NEEDS_APPROVAL` (operator review), not `SAFE_READONLY`.
- **Replay retraining improved the learned-fault probabilities slightly:** `before_probs=[0.9781, 0.5705]` -> `after_probs=[0.9798, 0.6174]` with `swapped=True`, `bal_acc=0.9543`, `tau_hi=0.99`, `tau_lo=0.40`, `cal_fpr_upper_95=0.0191`. Both probabilities remain below `tau_hi=0.99`, so SRE-Jev alone does not fast-path the learned faults.
- **Negative control:** the retrained SRE-Jev produced `0/3` false `FAST_PATH` on the remaining uncovered episodes; the deterministic strict rule produced `0/3` false hits. The strict gates (`hard_neg_fpr == 0.0`, `service_mismatch_fast == 0`, `CommandRiskGuardrail`) were not weakened.
- **Warm variants:** the deterministic exact/token rule hit `6/6` variants at `$0.000000` and mean latency `0.0266 s`. The retrained SRE-Jev `FAST_PATH` fired `0/6` variants (`SLOW_PATH` `6`, `SAFE_ABSTAIN` `0`). The two feedback rows follow the production feedback schema (no `telemetry_grounded` field), so the retrained model does not learn a spurious `telemetry_grounded` coefficient; with only two feedback rows at weight 2.0 among 2163 training rows, the linear model's warm probabilities stay below the conservative `tau_hi=0.99`. Any variant below `tau_hi` is reported honestly and would escalate to the Teacher if the strict rule were absent; no threshold was tuned and no wording was rewritten.
- **Production files untouched:** the runbooks, production model, production feedback dataset and frozen episodes were not modified; all changes were confined to the temporary directory.

## 6. Reproducing

```bash
# Remote endpoint/key are supplied via local environment variables and never committed.
LLM_BASE_URL=... LLM_MODEL=glm-5.3-flash LLM_API_KEY=... \
  PYTHONPATH=/tmp/opencode/pylibs:. python3 scripts/eval_live_distillation_e2e.py
```
