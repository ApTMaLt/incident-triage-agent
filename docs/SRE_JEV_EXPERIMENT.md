# SRE-Jev Cascade Router Experiment

## Goal

Evaluate whether a lightweight CPU System-1 decision router (`SRE-Jev`) can route clear runbook matches to `FAST_PATH` (`<1s`, 0 MB VRAM) while rejecting out-of-domain (OOD) and near-miss queries (`SLOW_PATH`), measured strictly on the untouched held-out `data/benchmark_cases.json` (32 EN+RU cases).

## Training Dataset (`scripts/prepare_jev_dataset.py`)

Total collected (v2 with generic RU/typo runbook perturbations): **1,281** samples (all benchmark cases excluded from training):
- **Positives (`pos=218` after retriever alignment):** symptom/title/root-cause phrases derived from the 22 Markdown runbooks in `data/runbooks/` plus generic RU wrappers and single-transposition typo perturbations.
- **OOD System Logs (`loghub_ood=500`):** sampled from 10 real `logpai/loghub` `*_2k.log` datasets (`Linux`, `Apache`, `Zookeeper`, `OpenStack`, `HDFS`, `BGL`, `Hadoop`, `Proxifier`, `Mac`, `HPC`; `SSH` returned HTTP 404).
- **Near-Miss Stack Questions (`so_nearmiss=557`):** top-voted questions via StackExchange API across all 16 stack tags (`postgresql`, `apache-kafka`, `redis`, `nginx`, `docker`, `kubernetes`, `elasticsearch`, `clickhouse`, `mongodb`, `rabbitmq`, `keycloak`, `hashicorp-vault`, `consul`, `apache-zookeeper`, `airflow`, `etcd`), filtered against known runbook signatures.

## Held-Out Ablation Results (`scripts/run_jev_ablation.py`, `threshold=0.85`)

| Model | `fast_path_rate` | `fast_path_error_rate` | `accuracy` | `brier` | `Redis TTL` | `PG Slow SELECT` | `Printer / Borscht / HR` |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline (24-sample split, pre-Loghub/SO) | 1.000 (8/8) | **0.125** (rejected) | 0.875 | — | **0.992** | — | — |
| v1 Model B (1,215 samples, no RU/typo aug) | 0.562 (18/32) | 0.000 | 0.781 | 0.2044 | 0.000 | 0.106 | 0.000 / 0.000 / 0.000 |
| **v2 Model A:** 8 scalar RRF/BM25/dense (balanced LR + Platt) | 0.406 (13/32) | **0.000** | 0.812 | 0.1759 | 0.031 | 0.214 | 0.000 / 0.000 / 0.000 |
| **v2 Model B:** 392 full features (emb + 8 scalars, balanced LR + Platt) | **0.594 (19/32)** | **0.000** | **0.875** | **0.1247** | **0.000** | **0.239** | 0.000 / 0.000 / 0.000 |
| **v2 Model C:** 8 scalar features (`HistGradientBoosting`) | **0.625 (20/32)** | **0.000** | 0.781 | 0.2002 | 0.008 | 0.289 | 0.000 / 0.000 / 0.000 |

## Key Findings

1. **Real negatives eliminated false `FAST_PATH` routing:** Adding Loghub OOD + StackOverflow near-miss negatives dropped `fast_path_error_rate` from `0.125` (rejected by Atomic Shadow Swap) to **`0.000`** across all models.
2. **RU/typo augmentation sharply improved calibration and accuracy:** Model B improved `accuracy` from `0.781` to **`0.875`**, dropped `brier` error by 39% (`0.2044 → 0.1247`), and raised `fast_path_rate` to **`0.594`** (even at `threshold=0.90`) with zero false fast-paths.
3. **Selected Artifact:** v2 Model B (`v-exp-392-balanced`) passed all validation gates (`fast_path_error_rate = 0.000`, `safety_recall = 1.000`) and is persisted as safe JSON weights at `data/jev_models/router_model.json`.

## Knowledge Base Scaling (`22 → 100` Verified Runbooks)

| Runbooks | Chunks | Eval Positives | `Recall@1` | `Recall@3` | `MRR` | `SRE-Jev` `fast_path_error_rate` | `SRE-Jev` `brier` | Threshold |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 22 | 88 | 27 | 1.000 (27/27) | 1.000 | 1.000 | 0.000 (`0.594` rate) | 0.1247 | 0.85 |
| 47 | 212 | 27 | 1.000 (27/27) | 1.000 | 1.000 | 0.000 (`0.625` rate) | 0.1349 | 0.85 |
| 67 | 312 | 27 | — | — | — | 0.000 (`0.500` rate) | 0.1238 | 0.90 |
| **100** | **478** | **105** (110-case full bench, 100/100 runbooks) | **0.971 (102/105)** | **0.990 (104/105)** | **0.981** | **0.000 (`0.500` rate)** | **0.1326** | **0.90** |

**Insight:** Tripling/quadrupling the knowledge base (`22 → 100`) keeps all 18 hard sibling disambiguation queries at `RANK=1`, while both misses (`PostgreSQL RU`, `PostgreSQL typo`) sit at `RANK=2` (`Recall@3 = 1.000`) and are safely intercepted by `SRE-Jev` (`prob = 0.000 / 0.001` → `SLOW_PATH`). Raising `JEV_CONFIDENCE_THRESHOLD` from `0.85` to `0.90` preserves `fast_path_error_rate = 0.000`.

## Stage 2 — Expanded Cross-Lingual Calibration (`2,339` Samples, `110` Held-Out Cases, `threshold=0.90`)

Expanding generic RU wrapper and typo perturbations in `scripts/prepare_jev_dataset.py` (strictly derived from runbook titles/services, never reading `data/benchmark_cases.json`) produced **2,339** training samples (`pos=1,282`, `loghub_ood=500`, `so_nearmiss=557`; vectorized `2,339×392` with `pos=1,261`, `neg=1,078`):

| Model | `accuracy` | `fast_path_rate` | `fast_path_error_rate` | `brier` |
|---|---:|---:|---:|---:|
| **Model A:** 8 scalar RRF/BM25/dense/service (balanced LR + Platt) | **0.936** | 0.618 (68/110) | **0.000** | **0.0724** |
| **Model B:** 392 full features (emb + 8 scalars, balanced LR + Platt) | 0.882 | 0.655 (72/110) | **0.000** | 0.1038 |
| **Model C:** 8 scalar features (`HistGradientBoosting`) | 0.909 | **0.700 (77/110)** | **0.000** | **0.0714** |

Selected artifact **`v-exp-8-scalar-balanced` (Model A, `feature_dim=8`)** passed all validation gates and replaced `data/jev_models/router_model.json` (`v1.2.0`), achieving **`accuracy = 0.936`**, **`brier = 0.0724`** (vs `0.882` / `0.1038` for the 392-dim Model B), **`fast_path_rate = 0.618 (68/110)`**, **`fast_path_error_rate = 0.000`**, and pushing `Near-miss PostgreSQL Slow SELECT` down from `0.773` to `0.160`. `SREJevArbiter` dispatches on `model.feature_dim` (`8` vs `392`) for full backward compatibility.

## Stage 3 — Leak-Free Out-of-Fold Platt Calibration (`StratifiedKFold(5)`)

Replacing in-sample Platt scaling with out-of-fold `cross_val_predict(..., method="decision_function")` removed calibration leakage and removed the decoupled regex `safety_recall` from the ML retraining gate:

| Model (OOF Platt, `threshold=0.90`) | `accuracy` | `fast_path_rate` | `fast_path_error_rate` | `brier` |
|---|---:|---:|---:|---:|
| **Model A:** 8 scalar features (balanced LR + OOF Platt) | **0.936** | **0.618 (68/110)** | **0.000** | **0.0728** |
| Model B: 392 full features (emb + 8 scalars, OOF Platt) | 0.900 | 0.573 (63/110) | **0.000** | 0.0833 |

Active artifact: **`v-exp-8-scalar-oof`** (`feature_dim=8`, saved to `data/jev_models/router_model.json`). Notice Model B's `fast_path_rate` dropped from `0.655` (in-sample) to `0.573` (OOF), confirming the 392-dim model had mild in-sample calibration optimism.

## Partial Live E2E Probe (`scripts/eval_e2e.py`, local Ollama)

First 4 completed benchmark cases (stopped after 240s wall-clock cap during case #5 on local Ollama):

| Case | Route | Result | Latency |
|---|---|---|---:|
| #1 PostgreSQL Connection Pool Exhaustion (EN) | `FAST_JEV` | HIT (`postgresql_pool_exhaustion.md`) | **1.6 s** |
| #2 Kafka Consumer Group Rebalance Timeout (EN) | `SLOW_REACT_PM` (`prob=0.899`) | MISS (`jvm_gc_overhead_limit_exceeded.md`) | 130.5 s |
| #3 JVM OutOfMemoryError Java Heap Space (EN) | `FAST_JEV` | HIT (`jvm_oom_heap_space.md`) | **0.1 s** |
| #4 Nginx Upstream Connection Refused (EN) | `FAST_JEV` | HIT (`nginx_502_bad_gateway.md`) | **1.6 s** |

**Takeaway:** `FAST_JEV` cuts latency by ~**80–1300×** (`0.1–1.6 s` vs `130.5 s` on `SLOW_PATH`), while the full 110-case live LLM run remains a separate offline benchmark due to local Ollama throughput.

### `SLOW_PATH` Fix Verification (`scripts/eval_e2e.py --ids 2`)

Reusing `_try_fast_path`'s pre-fetched raw-log candidate on `SLOW_PATH`, tightening `prompts/system_prompt.txt`, and guarding against non-service-matching LLM follow-up queries overwriting a service-matched initial candidate produced:

| Case #2 (`Kafka Consumer Group Rebalance Timeout`) | Route | Result | Latency |
|---|---|---|---:|
| Before (`ab7b9f9`) | `SLOW_REACT_PM` | MISS (`jvm_gc_overhead_limit_exceeded.md`) | 130.5 s |
| **After** | `SLOW_REACT_PM` | **HIT (`kafka_rebalance_timeout.md [Раздел: Symptoms] [+ Remediation]`)** | **36.5 s** (**3.6× faster**) |

### Stratified `core20` Live E2E Run (`scripts/eval_e2e.py --subset core20`, local Ollama)

16 of 20 cases completed before case #17 hit the `120.0 s` HTTP read timeout on local Ollama:

| Route | Cases | Hit / Abstain | Mean Latency |
|---|---:|---|---:|
| **`FAST_JEV`** | **9** positives | **9/9 HIT (`1.000`)** | **0.56 s** (`0.0–1.6 s`) |
| **`SLOW_REACT_PM`** | **6** positives + **1** OOD | **5/6 HIT (`0.833`)**, **1/1 OOD abstain (`1.000`)** | **86.5 s** (`42.4–120.3 s`) |
| **Overall completed positives** | **15** | **`14/15` HIT (`0.933`)** | — |

Per-case breakdown:

| ID | Case | Route | `rel` | Matched Runbook | Latency |
|---:|---|---|---|---:|---:|
| 1 | PostgreSQL Connection Pool Exhaustion (EN) | `FAST_JEV` | `True` | `postgresql_pool_exhaustion.md` (HIT) | 1.3 s |
| 8 | Consul Raft Leader Election Failed (EN) | `SLOW_REACT_PM` | `True` | `consul_raft_leader_election_failed.md` (HIT) | 42.4 s |
| 15 | MongoDB Connection Spike (EN) | `FAST_JEV` | `True` | `mongodb_connection_spike.md` (HIT) | 0.6 s |
| 22 | ZooKeeper Session Expired (EN) | `FAST_JEV` | `True` | `zookeeper_session_expired.md` (HIT) | 0.5 s |
| 34 | PostgreSQL Deadlock Detected (Sibling) | `FAST_JEV` | `True` | `postgresql_deadlock_detected.md` (HIT) | 0.0 s |
| 41 | Docker Port Already Allocated (Sibling) | `SLOW_REACT_PM` | `True` | `docker_port_already_allocated.md` (HIT) | 45.0 s |
| 48 | SSH Remote Host Key Changed | `SLOW_REACT_PM` | `True` | `ssh_remote_host_key_changed.md` (HIT) | 120.3 s |
| 55 | Kubernetes Cross-Namespace DNS Failure | `FAST_JEV` | `True` | `dns_kubernetes_cross_namespace_fqdn.md` (HIT) | 0.0 s |
| 62 | Elasticsearch Yellow / Unassigned Shards | `FAST_JEV` | `True` | `elasticsearch_unassigned_shards.md` (HIT) | 1.0 s |
| 69 | Kafka Broker May Not Be Available | `SLOW_REACT_PM` | `True` | `kafka_broker_not_available.md` (HIT) | 106.9 s |
| 76 | kubectl Connection Refused localhost:8080 | `FAST_JEV` | `True` | `kubernetes_kubectl_localhost_8080_refused.md` (HIT) | 0.0 s |
| 83 | MongoDB E11000 Duplicate Key Error | `FAST_JEV` | `True` | `mongodb_e11000_duplicate_key_null.md` (HIT) | 0.5 s |
| 90 | Nginx 403 Forbidden Directory Index | `FAST_JEV` | `True` | `nginx_403_directory_index_forbidden.md` (HIT) | 1.6 s |
| 97 | PostgreSQL Connection Refused / Stale PID | `SLOW_REACT_PM` | `True` | `elasticsearch_connection_refused_9200.md` (MISS) | 109.4 s |
| 104 | RabbitMQ PRECONDITION_FAILED Queue Arg | `SLOW_REACT_PM` | `True` | `rabbitmq_precondition_failed_inequivalent_arg.md` (HIT) | 78.0 s |
| 28 | Out-of-domain Office Printer (EN) | `SLOW_REACT_PM` | `False` | Abstained cleanly | 103.7 s |

**Takeaway:** `FAST_JEV` delivered **9/9 hits at `0.56 s` mean latency (~154× faster than `SLOW_REACT_PM` at `86.5 s`)**, and the only completed miss (#97) was a `connection refused` sibling collision (`postgresql` vs `elasticsearch_connection_refused_9200.md`) on `SLOW_REACT_PM`. Case #17 hit Ollama's `120.0 s` read timeout (4 remaining negative/near-miss cases were not reached).

## Stage 4 — Standardized Pipeline, 100-Runbook Filter & Adversarial Evaluation (`v2-scaled-8-hardneg`)

Addressing the post-v1.3.0 statistical and modeling audit (including follow-up leak & labeling cleanup):
1. **Dynamic contamination filter across all 100 runbooks** (`scripts/prepare_jev_dataset.py`): replacing the stale 22-runbook keyword list dropped **98/557** mislabeled StackOverflow questions (`459` clean near-miss kept).
2. **Hard adversarial negatives on known services:** **71** distinct `FATAL`/`CRITICAL`/`ERROR` failure modes (weighted via `sample_weight=3.0` — no row duplication across CV folds; overlapping `clickhouse 242` removed, 3 RU eval paraphrases replaced), plus **85/15** Loghub split (`1,068` train / `24` unseen eval), yielding **`2,631` unique training rows** (`pos=1,013`, `neg=1,618` after retriever alignment).
3. **Balanced held-out adversarial eval (`data/jev_adversarial_eval.json`):** **`132` JSON rows** (`50` unseen runbook symptom positives, `58` held-out EN/RU hard negatives & near-miss queries, `24` unseen Loghub OOD rows). After retriever alignment, **1** positive missed top-1 and flipped to `label=0`, giving **`49` pos / `83` neg** (`37.1%` positive).
4. **Leak-free `StandardScaler` + `LogisticRegression` pipeline with `GroupKFold(5)` Platt:** fitting z-score standardization and OOF Platt calibration inside `GroupKFold(5)` grouped by base runbook filename eliminated L2 crushing of RRF signals (`top1_rrf` coef `+0.046 → +0.659`, `rrf_margin` `+0.125 → +0.354`, `has_exc` `+1.110 → +0.0004`).

### 5-Fold `GroupKFold` Regularization Sweep (Scaled 8-scalar LR)

| `C` | `bal_acc` | `pr_auc` | `brier` | `hard_neg_fpr` | `fast_rate` |
|---:|---:|---:|---:|---:|---:|
| **0.1 (selected)** | **0.971** | **0.994** | 0.0231 | **0.017** | 0.346 |
| 0.5 | 0.970 | 0.994 | 0.0220 | 0.021 | 0.357 |
| 1.0 | 0.971 | 0.994 | 0.0218 | 0.021 | 0.359 |
| 2.0 | 0.971 | 0.994 | 0.0216 | 0.021 | 0.360 |

### Held-Out Model Comparison (`threshold=0.90`, `GroupKFold` Platt)

| Model | Eval Set | `acc` | `bal_acc` | `pr_auc` | `brier` | `ece` | `fast_rate` | `fp_prec` | `neg_fpr` | `hard_neg_fpr` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Dummy always-1` | adversarial (132) | 0.371 | 0.500 | 0.371 | 0.6288 | 0.6288 | 1.000 | 0.371 | **1.000** | **1.000** |
| `Dummy always-1` | legacy bench (110) | **0.927** | 0.500 | 0.927 | 0.0727 | 0.0727 | 1.000 | 0.927 | **1.000** | **1.000** |
| Baseline Unscaled 8-scalar LR | adversarial (132) | 0.962 | 0.957 | 0.994 | 0.0281 | 0.0519 | 0.250 | 1.000 | 0.000 | 0.000 |
| **Model A: Scaled 8-scalar LR (`v2-scaled-8-hardneg`)** | **adversarial (132)** | **0.977** | **0.969** | **0.997** | **0.0231** | **0.0496** | **0.265** | **1.000** | **0.000** | **0.000** |
| **Model A: Scaled 8-scalar LR (`v2-scaled-8-hardneg`)** | **legacy bench (110)** | **0.936** | **0.966** | **0.998** | **0.0677** | 0.1215 | **0.654** | **1.000** | **0.000** | **0.000** |
| Model B: Scaled 392-dim LR | adversarial (132) | 0.901 | 0.897 | 0.967 | 0.0624 | 0.0583 | 0.242 | 1.000 | 0.000 | 0.000 |
| Model C: 8-scalar HGB (`sample_weight` + GroupKFold Platt) | adversarial (132) | 0.962 | 0.953 | 0.991 | 0.0309 | 0.0499 | 0.235 | 1.000 | 0.000 | 0.000 |

### Threshold Sweep (`v2-scaled-8-hardneg` on Adversarial Eval)

| Threshold | `fast_rate` | `fp_prec` | `neg_fpr` | `hard_neg_fpr` |
|---:|---:|---:|---:|---:|
| 0.50 | 0.348 | 1.000 | 0.000 | 0.000 |
| 0.65 | 0.311 | 1.000 | 0.000 | 0.000 |
| 0.75 | 0.303 | 1.000 | 0.000 | 0.000 |
| 0.80 | 0.295 | 1.000 | 0.000 | 0.000 |
| 0.85 | 0.295 | 1.000 | 0.000 | 0.000 |
| **0.90 (default)** | **0.265** | **1.000** | **0.000** | **0.000** |
| 0.95 | 0.182 | 1.000 | 0.000 | 0.000 |

### Standardized Coefficients (`data/jev_models/router_model.json`)

| Feature | Standardized Coef | Train Mean | Train Scale |
|---|---:|---:|---:|
| `top1_rrf` | **`+0.6588`** | 0.0286 | 0.0064 |
| `top2_rrf` | `+0.2633` | 0.0229 | 0.0071 |
| `rrf_margin` | **`+0.3544`** | 0.0057 | 0.0067 |
| `top1_dense_sim` | `+2.9895` | 0.6324 | 0.1939 |
| `bm25_hit` | `+0.2127` | 0.7872 | 0.4093 |
| `service_match` | `+1.3881` | 0.5295 | 0.4991 |
| `has_fatal_keyword` | `+0.5264` | 0.1182 | 0.3229 |
| `has_exception_token` | **`+0.0004`** | 0.0304 | 0.1717 |

> **Honest limitation:** `pos_unseen_symptom` rows still originate from our 100-runbook corpus, `hard_neg` rows were curated against the known catalog, and `threshold=0.90` was kept after earlier iterations observed `benchmark_cases.json`. Moreover, observing `0/83` false positives only bounds the true `neg_fpr` to **≤ 3.6% (95% CI, Rule of Three: `3/83`)** — not true zero. Real production traffic with operator-labeled incidents remains the true long-term validation source.

## Stage 5 — Service-Dropout Ablation (`v2.1-scaled-8-dropout`, fixed `threshold=0.90`)

To reduce over-reliance on `service_match` without lowering `JEV_CONFIDENCE_THRESHOLD=0.90`, we added a dedicated held-out **`pos_no_service_hint`** slice (**20** realistic EN logs with `service=None` and no service token in text, `aligned_pos=19/20`; total adversarial eval now **152** rows: `68` pos / `84` neg) and tested controlled `service-dropout` on `scripts/prepare_jev_dataset.py` under a strict **triple `0.000` FPR gate** (`adv_neg_fpr == 0.0`, `adv_hard_neg_fpr == 0.0`, `bench_neg_fpr == 0.0`):

| Model (`thr=0.90` fixed) | Dropout Rows | `service_match` Coef | `top1_rrf` Coef | `pos_no_svc` `fast` | `pos_no_svc` `mean_prob` | `adv neg_fpr` | `adv hard_neg_fpr` | `bench neg_fpr` | Saved? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v2-scaled-8-hardneg` (before) | `0` | `+1.3881` | `+0.6588` | `0/20 (0.000)` | `0.216` | `0.000` | `0.000` | `0.000` | Baseline |
| **`v2.1-scaled-8-dropout`** | **`34`** | **`+0.6238`** | **`+0.8995`** | **`1/20 (0.050)`** | **`0.561`** *(×2.6)* | **`0.000`** | **`0.000`** | **`0.000`** | **Yes** |
| Aggressive EN+RU dropout | `179` | `+0.4584` | `+0.9621` | `5/20 (0.250)` | `0.642` | `0.012` (1 FP) | `0.000` | `0.125` (1 FP) | **Rejected by gate** |

**Key takeaway:** Conservative `service-dropout` (`idx >= 2 and idx % 4 == 0`, EN symptom lines only) keeps **strict `0.000` FPR across all 3 gates** while shifting weight from `service_match` (`+1.3881 → +0.6238`) onto `top1_rrf` (`+0.6588 → +0.8995`) and raising `pos_no_service_hint` `mean_prob` **×2.6** (`0.216 → 0.561`). Pushing dropout harder (`179` rows) broke the gate because the binary `service_match` feature currently collapses two different states: `service_unknown` (`detected_service is None`) and `service_mismatch` (`detected_service != runbook_service`). Splitting those into two features is the clean structural follow-up.

*(Note: `v2.1-scaled-8-dropout` saved to `data/jev_models/router_model.json`: `adv acc=0.928`, `bal_acc=0.920`, `pr_auc=0.979`, `brier=0.0626`, `ece=0.0791`, `fp_prec=1.000`, `neg_fpr=0.000`, `hard_neg_fpr=0.000`; `legacy bench acc=0.927`, `pr_auc=0.997`, `fast=0.645 (71/110)`, `neg_fpr=0.000`.)*

## Stage 6 — Root-Cause Fixes, 3-Zone Safety Net & `SRE-Jev v3` Ablation

Live diagnostics across Stage 1 dev + frozen `unseen_v2` (`9a393e6`) revealed why `v2.1` originally scored `0/30` live `FAST_PATH` and inverted `redis_dependency_down → nginx_502` (`0.691`) above true `redis_oom_maxmemory` (`0.145–0.232`):
1. **`relevance_distance=None` on BM25-only hits** (`src/rag/retriever.py`): `top1_dense_sim` defaulted to `0.0`, crushing true `pg_pool_exhaustion` hits to **`prob=0.000`**. **Fix:** compute real cosine similarity for top BM25-only fused hits.
2. **Collapsed `service_match` state** (`src/jev/features.py`, `src/jev/arbiter.py`): `service_match=0` mixed `service_unknown` and `service_mismatch`. **Fix:** 11 orthogonal scalar features (`service_mismatch`, `bm25_is_top1`, `telemetry_grounded`) + hard 3-zone safety net (`FAST_PATH`, `SLOW_PATH`, `SAFE_ABSTAIN` blocking any `service_mismatch == 1`).
3. **Noisy transport wrappers** (`src/agent/tools/log_parser.py`): HTTP/JSON/HTML/access-log boilerplate diluted embeddings (`redis_oom` `dense=0.59–0.61`). **Fix:** generic `strip_transport_wrappers()` (no factory-specific strings) + wrapper augmentation & explicit `service_mismatch` negatives in `prepare_jev_dataset.py`.

### Effect of Root-Cause Fixes on Live Factory (`stage1_dev` + frozen `unseen_v2` `9a393e6`, `n=22`)

| Episode | Ground Truth | Before Fixes (`v2.1` raw) | **After Fixes (`v2.1` + backfill + wrapper strip + `SAFE_ABSTAIN`)** |
|---|---|---:|---:|
| `pg_pool_exhaustion` | `HIT` | `0.000` (`dense=0.00`) | **`0.805`** (`dense=0.63`) |
| `pg_pool_exhaustion_shared` (`u2`) | `HIT` | `0.000` (`dense=0.00`) | **`0.713`** (`dense=0.62`) |
| `redis_oom_maxmemory` | `HIT` | `0.232` (`dense=0.61`) | **`0.717`** (`dense=0.71`) |
| `redis_oom_maxmemory` (`u2`) | `HIT` | `0.145` (`dense=0.59`) | **`0.613`** (`dense=0.69`) |
| `nginx_413_payload_too_large` | `HIT` | `0.862` | **`0.890`** |
| `nginx_413_payload_too_large` (`u2`) | `HIT` | `0.878` | **`0.905` → `FAST_PATH` (`0.05s`, 0 GPU!)** |
| `redis_dependency_down` | `MISS→HIT` | `0.691` (wrong `nginx_502`) | `0.001` (right `redis` runbook) |
| `pg_dependency_down` / `redis_auth` / `billing_pause` | `MISS` | unblocked | **`SAFE_ABSTAIN` (`service_mismatch_blocked`)** |
| `pg_lock` / `pg_reset` / `pg_schema` / `pg_readonly` / `healthy` | `MISS` | — | **`0.000 – 0.010`** |

**Summary (`eval_jev_live_factory.py`):** ranking inversion **eliminated** (true hits `0.613–0.905` vs non-hits `0.000–0.014`), **`FAST_PATH`: `1/22` (`0` false fast-paths!)**, **`SAFE_ABSTAIN` safety net caught `9/22` wrong-service matches**.

### `v3-scaled-11-conformal` Candidate Ablation (strict gate kept honest!)

Trained on `2,921` rows with runbook-grouped 80/20 train/calibration split (`n_cal=499`, `eligible_neg=123`):
- **Conformal calibration:** `tau_hi=0.99`, `tau_lo=0.72`, **95% Clopper-Pearson FPR upper bound = `0.0356`**.
- **Adversarial eval (`152` rows):** `acc=0.947`, **`bal_acc=0.945`** *(vs `0.920`)*, **`brier=0.0404`** *(−35% vs `0.0626`)*, **`ece=0.0447`** *(−43% vs `0.0791`)*, **`hard_neg_fpr=0.000`**, **`raw_mismatch_fast=0`**, `adv_95_upper=0.0522`.
- **Key standardized weights:** `service_mismatch = -1.3433`, `bm25_is_top1 = +0.9378`, `bm25_hit = +0.6201`, `has_fatal = +0.4074`, `top1_dense_sim = +3.0783`.
- **Why `router_model.json` was NOT overwritten:** `1/84` `adv_neg_fpr = 0.012` from one sibling collision (`[no_svc] kubernetes_crashloop_no_logs.md` vs `kubernetes_debug_previous_logs.md`, `prob=0.992`). Keeping the strict `0.000` swap gate untouched preserved `v2.1` as the active artifact while recording the exact `v3` metrics.

## Stage 7 — Structural Sibling Negatives & `v3-scaled-11-conformal` Promotion

Adding **186 structural same-service / different-root-cause sibling negative pairs** (`label=0`, `sample_weight=2.0`, both `service=<svc>` and `service=None`, zero held-out eval strings) to `scripts/prepare_jev_dataset.py` (`3,107` total rows, `3,055` vectorized) resolved the sibling collision **without weakening any safety gate** and also eliminated all `sklearn` `C` deprecation warnings (`alpha=1.0 / regularization_c`).

### Promoted Active Artifact (`data/jev_models/router_model.json` = `v3-scaled-11-conformal`)

| Metric | `v2.1-scaled-8-dropout` | **`v3-scaled-11-conformal` (promoted)** | Delta |
|---|---:|---:|---:|
| Adversarial `accuracy` | `0.928` | **`0.947`** | `+0.019` |
| Adversarial `balanced_accuracy` | `0.920` | **`0.947`** | `+0.027` |
| Adversarial `pr_auc` | `0.979` | **`0.984`** | `+0.005` |
| Adversarial **`brier`** | `0.0626` | **`0.0364`** | **`−42%`** |
| Adversarial **`ece`** | `0.0791` | **`0.0202`** | **`−74%`** |
| Adversarial `neg_fpr` / `hard_neg_fpr` | `0.000` / `0.000` | **`0.000` / `0.000`** | **0 FP** |
| Adversarial `raw_mismatch_fast` | — | **`0`** | blocked |
| Exact Clopper-Pearson 95% FPR upper (eval) | `≤0.036` | **`0.0354`** *(cal: `tau_hi=0.99`, `tau_lo=0.59`, `cal_upper_95=0.0508`)* | explicit bound |

**Key standardized coefficients:** `top1_dense_sim=+3.0993`, `bm25_is_top1=+1.1701`, `service_mismatch=-1.0908`, `bm25_hit=+0.5476`, `has_fatal=+0.4203`, `service_match=+0.1190` *(no longer dominates!)*.

### Live Validation of Promoted `v3`
- **Live Docker chaos factory (`stage1_dev` + frozen `unseen_v2` `9a393e6`, `n=22`):**
  - Clean separation: true hits **`0.870–0.988`** (`nginx_413` `0.986 / 0.988`, `pg_pool` `0.911 / 0.881`, `redis_oom` `0.905 / 0.870`) vs non-hits **`0.000–0.032`**.
  - **`SAFE_ABSTAIN` safety net:** jumped **`9/22 → 16/22`**.
  - **`FALSE_FAST`: `0`**, **`FAST_PATH`: `0/22`** *(honest trade-off: conformal `tau_hi=0.99` sat `0.002` above `nginx_413`'s `0.988` due to 2 noisy calibration negatives at `0.991–0.992`).*
- **Curated canonical symptoms (`docs/EXTERNAL_EVAL_REPORT.md`, `n=20`, zero new runbooks; not an independent external benchmark):**
  - Covered curated `Recall@1`: **`8/8 (1.000)`**, `FAST_PATH`: **`1/8`** (`etcd_quota` `p=0.992`).
  - Uncovered public postmortems/external faults (`n=12`): **`SAFE_ABSTAIN = 10/12 (0.833)`**, **`FALSE_FAST = 0/12 (0.000)`**.

### Isolated Continual-Learning Replay Verification (`scripts/verify_jev_replay.py`)

Verified on a temporary model copy (`tmp_path`, zero mutation to `data/jev_models/router_model.json` or `feedback_dataset.jsonl`) injecting 2 sanitized operator corrections (`pg_pool`, `redis_oom`, `sample_weight=2.0`) alongside sampled base pool + all `hard_neg` / `service_mismatch` / `sibling_neg`:
- **Shadow swap:** `swapped=True` (`reason=shadow_swap_accepted`, `bal_acc=0.9535`, `tau_hi=0.87`, `tau_lo=0.47`, `k=0` Clopper-Pearson `upper_95=0.0512`).
- **Target probability lift:** `pg_pool: 0.5528 → 0.9940`, `redis_oom: 0.8019 → 0.9982`.
- **Frozen `unseen_v2` (`9a393e6`):** **`fast_hits=3/3`**, **`false_fast=0/3`**, **`safe_abstain=2`** (including blocking `u2_billing_paused` even at raw `p=0.990` via `service_mismatch_blocked`!).

## Stage 8 — `SRE-Jev v4`: Non-Parametric Exemplar Memory (`scripts/eval_exemplar_memory.py`)

Phase 6b showed why global `LogisticRegression` (`2,163` rows) cannot do 1-shot learning from `2` feedback rows (`0.18%` weight → `0/6` `SRE-Jev FAST_PATH`). Stage 8 adds a thread-safe, pure-JSON cosine kNN layer (`src/jev/exemplar_memory.py`, zero `pickle`, `<1 ms` lookup, atomic `os.replace`) **after** the hard `service_mismatch` safety check and **before** the global `v3` LR model.

Threshold calibrated **strictly on 215 disjoint base-runbook sibling pairs** (never on `unseen_v3`): `sib_mean=0.4653`, `sib_p95=0.6982`, `sib_p99=0.7592`, `sib_max=0.8785` → `calibrated_sim_threshold=0.70` (production default kept conservative at `0.80`). Exemplar registration took **`73.8 ms`** (vs `107.2 s` LR retraining!).

| Slice | `n` | `strict_rule` | `v3_LR` | **`v4` (Exemplar + LR)** | Metric |
|---|---:|---:|---:|---:|---|
| `machine_exact` (`unseen_v3` repeats) | `2` | **`2/2`** | `0/2` | **`2/2` (`sim=1.00`)** | correct `FAST_PATH` |
| `human_en_ru` (no signature tokens) | `4` | `2/4` | `0/4` | **`0/4` (`sim=0.41–0.50`)** | correct `FAST_PATH` |
| `neg_control` (siblings + uncovered) | `4` | **`1/4` (FP!)** | **`0/4`** | **`0/4`** | **false `FAST_PATH`** |

**Honest engineering takeaways (see `docs/PRODUCTION_APPLICABILITY.md`):**
1. **What `v4` solved:** instant **1-shot `FAST_PATH`** (`0/2 → 2/2` in `74 ms`, zero retraining wait) **AND eliminated `strict_rule`'s sibling false positive** (`pg_stmt_timeout_sibling`: `strict_rule = HIT [FP]` vs `v4 = SAFE_ABSTAIN`).
2. **Honest embedding limit:** on vague human EN/RU tickets without technical tokens, `paraphrase-multilingual-MiniLM-L12-v2` scored **wrong same-service machine logs HIGHER (`sim=0.58–0.69`) than true human paraphrases (`sim=0.41–0.50`)**. No threshold on this 118M-param encoder separates them — meaning **vague human tickets genuinely belong on `SAFE_ABSTAIN` → Teacher LLM (or a stronger multilingual encoder like `bge-m3`)**, NOT a lowered threshold.

### Stage 8b — Apples-to-Apples `bge-m3` (1024-dim, Ollama) Check (`scripts/eval_exemplar_bge_m3.py`)

Exact same 215 disjoint sibling pairs (`sib_mean=0.5637`, `sib_p95=0.7057`, `sib_p99=0.7659`, `sib_max=0.8514` → `calibrated_sim_threshold=0.71`), same 2 Phase 6b drafts, same 10 test cases:

| Encoder | `human_en_ru` `Top-1` | `machine_exact` `FAST_PATH` | `human_en_ru` `FAST_PATH` | `neg_control` `false FAST_PATH` | `strict_rule` `false HIT` |
|---|---:|---:|---:|---:|---:|
| `MiniLM-L12` (`384-dim`, thr=`0.70`) | `2/4 (50%)` | **`2/2`** | `0/4` (`0.41–0.50`) | **`0/4`** (`0.58–0.69`) | `1/4` |
| **`bge-m3`** (`1024-dim`, thr=`0.71`) | **`4/4 (100%)`** | **`2/2`** | `0/4` (`0.49–0.68`) | **`1/4`** (`0.722` cascade!) | **`2/4`** |

**Verdict (proven across TWO encoders):** `bge-m3` dramatically improves **multilingual retrieval `Top-1` (`2/4 → 4/4`)**, lifting true human ticket similarities by `+0.08…+0.18` (~65 ms/query via Ollama). **However, even `bge-m3` cannot safely auto-route vague human tickets via raw cosine threshold alone**, because noisy same-service container logs sharing boilerplate still score `0.68–0.72` (above short human paraphrases `0.49–0.68`), causing `1/4` false `FAST_PATH` at `p95`. Keeping a conservative threshold + `config_drift` + `SAFE_ABSTAIN` → Teacher LLM remains strictly necessary.

### Stage 8c — `Qwen/Qwen3-Embedding-0.6B-Q` (1024-dim, FastEmbed ONNX CPU, zero Ollama)

Same 215 disjoint sibling pairs (`sib_mean=0.6705`, `sib_p95=0.8137`, `sib_p99=0.8788`, `sib_max=0.9017` → `calibrated_sim_threshold=0.81`), same 2 Phase 6b drafts, same 10 test cases (`scripts/eval_exemplar_qwen3.py`):

| Encoder | Backend | Size | Query Latency | `human_en_ru` `Top-1` | `machine_exact` `FAST_PATH` | `neg_control` `false FAST` | EN Ticket vs PG Siblings |
|---|---|---:|---:|---:|---:|---:|---|
| `MiniLM-L12` (`384-dim`) | FastEmbed CPU | **`0.22 GB`** | **`~30–180 ms`** | `2/4 (50%)` | **`2/2`** | **`0/4`** | Inverted (`0.45–0.50` vs `0.58–0.69`) |
| `mpnet-base-v2` (`768-dim`) | FastEmbed CPU | `1.00 GB` | **`~21–124 ms`** | `2/4 (50%)` | **`2/2`** | **`0/4`** | Mixed (`0.53–0.735` vs `0.57–0.62`; wrong `Top-1` on `redis_mc_en`) |
| `bge-m3` (`1024-dim`) | Ollama | `1.16 GB` | **`~65 ms`** | **`4/4 (100%)`** | **`2/2`** | `1/4` (`0.722`) | Overlapping (`0.58–0.68` vs `0.68–0.72`) |
| **`Qwen3-Embedding-0.6B-Q`** (`1024-dim`) | FastEmbed CPU | `1.12 GB` | `~1,150–1,850 ms` *(load `71 s`, index `206 s`)* | **`4/4 (100%)`** | **`2/2`** | **`0/4`** | **Positive (`0.703–0.804` vs `0.632–0.644`)** |

**Key trade-off:** `mpnet-base-v2` (`sib_mean=0.5137`, `p95=0.6908`, `index=38.2 s`) is fast but strictly dominated by `MiniLM-L12` on `Top-1` (`2/4` vs `2/4`, 4.5× heavier). `Qwen3-Embedding-0.6B-Q` achieves the **best quality without Ollama** (`Top-1 = 4/4`, `false FAST = 0/4`, and `redis_mc_en_ticket` reached `0.804` — only `0.006` below `p95=0.81`), **at the cost of ~10× slower CPU inference (`1.1–1.8 s`/query, `71 s` cold load, `206 s` to index 102 runbooks)**. RU tickets without technical identifiers (`0.550–0.569`) still fell below `u3_cascade_redis_latency_pg` (`0.723`).

## Stage 1 — Live Cross-Encoder Reranker Benchmark (`scripts/eval_reranker.py`)

Measured on the 105 positive cases of `data/benchmark_cases.json` against 100 runbooks (478 chunks), comparing hybrid RRF baseline vs RRF + CPU ONNX `TextCrossEncoder` (`Xenova/ms-marco-MiniLM-L-6-v2`):

| Pipeline | `Recall@1` | `Recall@3` | `MRR` | Mean CPU Latency |
|---|---:|---:|---:|---:|
| **RRF baseline (`RERANKER_ENABLED=false`)** | **0.971 (102/105)** | **0.990 (104/105)** | **0.981** | **19.8 ms** |
| RRF + CrossEncoder (`RERANKER_ENABLED=true`) | 0.971 (102/105) | 0.971 (102/105) | 0.971 | 2,618.1 ms |

**Decision:** Keep `RERANKER_ENABLED=false` by default. On CPU, the English-centric `ms-marco-MiniLM-L-6-v2` cross-encoder adds ~132× latency while slightly lowering `Recall@3` and `MRR` on the bilingual EN+RU corpus.

## Phase 6 — Cost-Cascade Evaluation on Frozen `unseen_v3` (`n=8`)

Measured with the active `v3-scaled-11-conformal` artifact on `benchmarks/results/unseen_v3_episodes.jsonl` (`db86fd2`):

- **`FAST_PATH`: `0/8`** (conformal `tau_hi=0.99`; no false fast-paths).
- **`SAFE_ABSTAIN`: `4/8`**; **`SLOW_PATH`: `4/8`**.
- Because `FAST_PATH` did not fire on `unseen_v3`, the Phase 6 Cost-Cascade report (`docs/COST_CASCADE_REPORT.md`) attributes **no savings to `SRE-Jev`**; local savings come from covered runbook matching and deterministic config-drift/cascade rules, reported separately. `SRE-Jev` was disabled during the remote Teacher token measurements so every episode reached the Teacher LLM.

## Stage 9 — `SRE-Jev v4-semantic`: Fresh Learned Models, Standalone Evaluation (`scripts/eval_jev_v4_semantic.py`)

To test whether a genuinely trained semantic model (`LR` or pure-`numpy` JSON `MLP`, zero `pickle`) can open `FAST_PATH` **standalone (`exemplar_memory=None`, zero manual kNN bypass)** on hard EN/RU paraphrases where `strict_rule = 0/44` and `v3 LR = 0/44`:

- **Anti-leakage setup:** excluded all `30` `DEV` and `29` `HOLDOUT` overlapping texts from `real_incidents_se.jsonl` before splitting clean real SO data chronologically (`so_cal = 214` inside `cal`, `so_holdout = 644` frozen gate, `625` negs). Computed `exemplar_*_sim` strictly out-of-fold (leave-one-cluster-out in `train`; `cal` queries `train`; `hard_holdout` warm queries `DEV` only).
- **Symmetric exemplar-dropout (`40%` on both `pos` and `neg`):** an initial positive-only dropout run leaked `(0, 0, 0) → y=1` and flipped `exemplar_pos_sim` to `-0.60`; symmetric dropout fixed all signs cleanly (`dense=+2.85`, `dense_margin=+0.42`, `ex_pos=+0.40`, `ex_neg=-0.24`, `ex_margin=+0.58`).
- **No `early_stopping=True` in `MLPClassifier`:** `alpha` tuned via `GroupKFold(5)` (`16`-unit ReLU, `max_iter=300`) + out-of-fold Platt scaling over raw logits.
- **Disambiguated holdout metrics:** `hard_paraphrase_holdout.jsonl` (`n=109`) contains `44 pos` + `40` same-text wrong-runbook twins + `25` disjoint real SO negatives. We report both **`E2E69`** (`44 pos + 25` SO negs; wrong retrieved runbook on a positive counts as **FP**) and **`V109`** (candidate verification matching `eval_two_stage_classifier.py`).

### Standalone Results (`benchmarks/results/jev_v4_semantic_eval.json`, `max_cal_fpr = 0.01`)

| Model | `tau_hi/lo` | `E2E69` (`EN/RU`, `FP`) | `E2E69` `PR-AUC` | `V109` (`TP/44, FP/65`) | `V109` `PR-AUC` (`EN/RU`) | `C69` (cold) | `Adv152` `bal_acc` (`HFP/MM`) | `SO_holdout` (`n=625`) |
|---|---|---|---:|---|---|---:|---|---|
| `baseline_v3` (`11` LR) | `0.99/0.59` | `1/44` (`1/0`, `0`) | `0.7895` | — | — | — | `0.9469` (`0.000/0`) | `0/625` (`0.00%`) |
| `v4_no_exemplar_lr` (`12` LR) | `0.91/0.56` | `3/44` (`3/0`, `2`) | `0.7867` | `3/44, 5/65` | `0.4482` (`0.415/0.500`) | `3/44` | `0.9517` (`0.000/0`) | `4/625` (`0.64%`) |
| `v4_lr` (`15` LR) | `0.93/0.43` | `4/44` (`4/0`, `0`) | `0.8831` | `4/44, 3/65` | `0.5532` (`0.535/0.660`) | `2/44` | `0.9650` (`0.000/0`) | `2/625` (`0.32%`) |
| **`v4_mlp` (`15` MLP)** | `0.95/0.31` | **`7/44` (`5/2`, `0`)** | **`0.9320`** | **`7/44, 1/65`** | **`0.6974` (`0.654/0.810`)** | `1/44` | `0.9505` (`0.000/0`) | **`2/625` (`0.32%`, `u95=0.0096`)** |
| `v4_lr_rerank` (`16` LR) | `0.88/0.47` | `5/44` (`5/0`, `1`) | `0.8797` | `5/44, 5/65` | `0.5600` (`0.541/0.679`) | `3/44` | **`0.9795`** (`0.000/0`) | `3/625` (`0.48%`) |
| **`v4_mlp_rerank` (`16` MLP)** | `0.94/0.48` | `6/44` (`5/1`, `0`) | **`0.9342`** | `6/44, 4/65` | `0.6858` (`0.617/0.911`) | `2/44` | **`0.9735`** (`0.000/0`) | **`0/625` (`0.00%`, `u95=0.0048`)** |

*(At `max_cal_fpr = 0.02`: `v4_mlp` hits **`8/44` (`EN 5 / RU 3`, `0` FP, `SO = 4/625`)**; `v4_mlp_rerank` hits **`9/44` (`EN 6 / RU 3`, `0` FP, `SO = 1/625 = 0.16%`)**.)*

### Honest Promotion Gate Verdict

- **Every safety gate passed** on `v4_mlp @ 0.01` and `v4_mlp_rerank @ 0.01–0.02` (`0` E2E FP, `0` wrong-runbook FP, `Adv152 >= 0.945`, `hard_neg_fpr = 0.000`, `raw_mismatch_fast = 0`, `SO FPR <= 0.01`).
- **Recall gate (`>= 15/44`) was NOT cleared** (best: **`9/44`** standalone = `30%` of the `30/44` retriever top-1 ceiling). Root cause: synthetic `train` positives average `exemplar_pos_sim = 0.858` vs real hard-paraphrase `holdout` positives `0.582`.
- **Decision:** keep `data/jev_models/router_model.json` untouched at `v3-scaled-11-conformal`. Next high-leverage step is real hard-paraphrase positive training data (closing the `0.858 → 0.582` domain gap) rather than lowering thresholds.

## Stage 10 — `SRE-Jev v4.1`: Disjoint DEV Expansion, Non-ASCII Dense Fallback & Promotion (`v4.1_mlp_rerank-fpr2`)

Addressing the two root causes identified in Stage 9 (`RU` retrieval ceiling `10/21`, domain gap `0.858` vs `0.582`):
1. **Language-aware dense fallback (`src/rag/retriever.py`, `0 ms`, zero new models):** natural-language non-ASCII tickets lacking Latin technical error codes/exceptions (`_prefers_dense_ranking()`) sort `rerank_pool` by dense cosine distance within `preferred_service` instead of English BM25 RRF. Result: **`benchmark_cases.json` = `103/105` (0 regressions)**; frozen `hard_paraphrase_holdout` **`RU` T1 jumped `10/21 → 14/21` (`+40%`), overall ceiling `30/44 → 34/44`**. *(For comparison, English cross-encoder top-5 reranking destroyed `RU` `10/21 → 4/21`.)*
2. **Disjoint expanded DEV paraphrase suite (`scripts/build_expanded_dev_paraphrases.py` → `benchmarks/results/hard_paraphrase_dev_expanded.jsonl`):** `224` rows (`199` pos / `25` SO neg, **`68` unique runbooks**), strictly verified `0` overlap against `hard_paraphrase_holdout`, `Adv152`, `real_incidents_se`, and `benchmark_cases` (only `1/154` added positives hit `strict_rule`).

### Promoted Active Artifact (`data/jev_models/router_model.json` = `v4.1_mlp_rerank-fpr2`, `w_dev = 1.0`, `tau = 0.95/0.09`)

| Model (`w_dev=1.0`, standalone, zero kNN bypass) | `max_cal_fpr` | `tau_hi/lo` | `E2E_exp` (`EN/RU`, `FP`) | `E2E_o` (`dev_orig`) | `V109` (`TP/44, FP/65`) | `Adv152` `bal_acc` (`HFP/MM`) | `SO_holdout` (`n=625`) | Gate |
|---|---:|---|---|---|---|---|---|---|
| `baseline_v3` (`11` LR) | base | `0.99/0.59` | `1/44` (`1/0`, `0`) | — | — | `0.9469` (`0.000/0`) | `0/625` (`0.00%`) | CTRL |
| `v4.1_mlp` (`15` MLP, no rerank) | `0.02` | `0.94/0.37` | `12/44` (`7/5`, `1`) | `12/44` | `12/44, 3/65` | `0.9577` (`0.000/0`) | `1/625` (`0.16%`) | FAIL (`<15`) |
| **`v4.1_mlp_rerank` (`16` MLP, PROMOTED)** | **`0.02`** | **`0.95/0.09`** | **`18/44` (`9/9`, `1` / `0` wrb)** | **`14/44`** | **`21/44, 5/65`** | **`0.9662` (`0.000/0`)** | **`2/625` (`0.32%`)** | **PASS** |

*(Also passed at `w_dev=2.0`: `fpr=0.01 → 15/44, V109 16/44 0/65 FP, Adv 0.9529, SO 1/625`; `fpr=0.02 → 20/44 (EN 10 / RU 10), E2E_o 18/44, SO 2/625`. We promoted unit-weight **`w_dev=1.0`** for maximum cleanliness and `Adv152 = 0.9662`. Audit note: 5 of the top-8 `SO_holdout` `label=0` logits — e.g. `redis Error 111`, `docker.sock permission denied`, `php7.0-fpm.sock` — are genuine runbook-covered positives mislabeled by the automatic SO labeler; untouched labels were kept for scoring.)*

### Live Wiring & 4-Mode E2E Cost-Cascade (`scripts/eval_v4_1_cost_cascade.py`)

`AgentOrchestrator._try_fast_path()` now fetches `n_results=5` for `v4+` artifacts, passes `exemplar_pos_sim` (strictly when `best_pos_source == top_source`) and `exemplar_neg_sim` as **MLP features**, and auto-computes top-1 `rerank_score` when `JevModelArtifact.requires_reranker` is `True`:

- **`hard_paraphrase_holdout` (`E2E69`, `n=69`, Teacher ref `deepseek-v4.1-flash` `$0.001270/query`, `14.00 s`):**
  - `deterministic_strict_rule`: `0/44`, `0.0%` deflection, `$0.087632`, `14.00 s`
  - `v3_lr_router`: `1/44`, `1.4%` deflection, `$0.086362`, `13.80 s`
  - **`v4_1_mlp_rerank_router`**: **`18/44` (`1` FP), `27.5%` deflection / savings, `$0.063501`, `10.16 s`**
- **Cold-start `unseen_v3` (`n=8`):** `v3 FAST=0`, **`v4.1 FAST=0` (`0` false `FAST_PATH`)**.

## Stage 11 — `SRE-Jev v4.2`: `Qwen/Qwen3-Embedding-0.6B-Q` (`1024d`, FastEmbed ONNX, Zero Ollama)

### 4-Encoder Apples-to-Apples Shootout (`scripts/eval_embeddings_v4_1.py` → `benchmarks/results/embedding_shootout_v4_1.json`)

| Encoder | Backend | Dim | `ms/q` | `T1 All` (`EN/RU`) | `Unscoped T1` | `MRR` | `E2E PR-AUC` | `E2E @ 0 FP` | `V109 @ 0 FP` |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `MiniLM-L12-v2` | FastEmbed CPU | `384` | `37.9` | `37/44` (`21/16`) | `31/44` | `0.903` | `0.951` | `23/44` | `12/44` |
| `mpnet-base-v2` | FastEmbed CPU | `768` | `124.9` | `32/44` (`17/15`) | `27/44` | `0.812` | `0.919` | `13/44` | `16/44` |
| `bge-m3` | Ollama | `1024` | `114.5` | `37/44` (`20/17`) | `33/44` | `0.905` | `0.961` | `19/44` | `20/44` |
| **`Qwen3-Emb-0.6B-Q`** | **FastEmbed CPU** | **`1024`** | **`871.9`** | **`41/44` (`22/19`)** | **`41/44`** | **`0.962`** | **`0.985`** | **`35/44`** | **`33/44`** |

### Full `v4.2` Retrain & Promotion (`scripts/eval_jev_v4_2_qwen3.py` → `benchmarks/results/jev_v4_2_qwen3_eval.json`)

ChromaDB rebuilt on `Qwen/Qwen3-Embedding-0.6B-Q` (`100` runbooks, `484` chunks; `Instruct:` query prefix on queries only, raw documents). Chunked retrieval ceiling on frozen `hard_paraphrase_holdout`: **`40/44` (`EN 21/23`, `RU 19/21`)** *(vs `30/44` `v4` and `34/44` `v4.1`)*.

| Model (`w_dev=1.0`, standalone, zero kNN bypass) | `fpr` | `tau_hi/lo` | `E2E69` (`EN/RU`, `FP`) | `V109` (`TP/44, FP/65`) | `Adv152` `bal_acc` (`HFP/MM`) | `SO_holdout` (`n=625`) | Gate |
|---|---:|---|---|---|---|---|---|
| `v4.2_no_ex_lr` (`12` LR) | `0.01` | `0.91/0.69` | `6/44` (`5/1`, `1`) | `6/44, 6/65` | `0.9482` (`0/0`) | `11/625` | FAIL |
| `v4.2_lr` (`15` LR) | `0.01` | `0.95/0.29` | `8/44` (`6/2`, `1`) | `8/44, 5/65` | `0.9220` (`0/0`) | `4/625` | FAIL |
| `v4.2_mlp` (`15` MLP, no rerank) | `0.01` | `0.99/0.41` | `16/44` (`9/7`, **`0`**) | **`16/44, 0/65`** | `0.9232` (`0/0`) | **`0/625`** | FAIL (`Adv`) |
| `v4.2_mlp` (`15` MLP, no rerank) | `0.02` | `0.97/0.41` | `27/44` (`14/13`, `1`) | `28/44, 4/65` | `0.9232` (`0/0`) | `6/625` | FAIL |
| `v4.2_mlp_rerank` (`16` MLP) | `0.01` | `0.99/0.37` | `17/44` (`9/8`, `1`) | **`17/44, 0/65`** | **`0.9459` (`0/0`)** | **`1/625` (`0.16%`)** | **PASS** |
| **`v4.2_mlp_rerank` (`16` MLP, PROMOTED)** | **`0.02`** | **`0.96/0.37`** | **`32/44` (`16/16`, `1` / `0` wrb)** | **`33/44, 7/65`** | **`0.9459` (`0/0`)** | **`2/625` (`0.32%`)** | **PASS** |

- **5-mode Cost-Cascade (`E2E69`, `n=69`, `benchmarks/results/v4_2_cost_cascade_eval.json`):** `strict_rule` `0.0%` (`$0.087632`, `14.00 s`) → `v3 LR` `1.4%` (`$0.086362`, `13.80 s`) → `v4.1 MiniLM` `27.5%` (`$0.063501`, `10.16 s`) → **`v4.2 Qwen3` `47.8%` deflection / savings (`$0.045721`, `7.79 s`)**.
- **Cold-start `unseen_v3` (`n=8`):** **`FAST_PATH = 3/8`** (`u3_redis_wrongtype` `p=0.989`, `u3_nginx_504` `p=0.962`, `u3_nginx_proxy_timeout → nginx_504_gateway_timeout.md` `p=0.964` — semantically matching runbook, conservatively flagged `false_fast=1` because `runbook_hint=None`); uncovered `u3_pg_lock_timeout` (`0.140`), `u3_redis_maxclients` (`0.003`), `u3_cascade_redis_latency_pg` (`0.261`) safely blocked as `SAFE_ABSTAIN`.

## Stage 12 — `SRE-Jev v5`: Real-World Chronological Benchmark (`1,200` Posts, `24` Services, `2019–2026` Test) & `100 → 250` Scale Test

Eliminating synthetic-paraphrase bias via a real public dataset (`scripts/mine_real_incidents_v2.py`, `scripts/judge_real_v5_corp.py` with `deepseek-v4.1-flash`, `0` errors / `0` 429s / `0` secrets):
- **Sources:** `1,164` StackExchange (`dba`, `serverfault`, `devops`, `stackoverflow`, `unix`) + `36` ops-filtered closed GitHub Issues across **`24` services**.
- **Strict chronological split:** `train = 720` (`<= 2017-10-08`), `cal = 240` (`>= 2017-10-11`), frozen future **`real_test_v2 = 240`** (`2019-08-02 .. 2026-05-11`).
- **4 anti-leakage guardrails:** (1) all `150` drafted new runbooks came **strictly from `split == 'train'`** (`0` cal/test leaks verified by manifest assert); (2) LLM judge received **`union(top-5 Qwen3 + top-3 BM25)`** (6–8 unique candidates); (3) 97% StackExchange ops density; (4) blind `n=50` manual audit file exported (`blind_audit_50_test.jsonl`, judge verdicts hidden — pending human labeling for Cohen's κ).

### 4-Slice Evaluation on Frozen `real_test_v2` (`100` runbooks, `scripts/eval_jev_v5_real.py` → `benchmarks/results/jev_v5_real_eval.json`)

| Model (standalone, zero kNN bypass) | `tau_hi/lo` | `TP / 18` | `FP` | `Precision` | `FPR` | `PR-AUC` | Slice A (`strict HIT`, `n=21`) | Slice B (`strict MISS`, `n=219`) | `UNCOVERED` (`94`) | `OOD` (`108`) | `E2E69` | `Adv152` |
|---|---|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|
| **`strict_rule`** | exact | `6/18` | **`15`** | **`0.29`** | **`0.068`** | — | `6/7`, **`15` FP** | `0/11`, `0` FP | **`5/94`** | **`6/108`** | — | — |
| `v4.2_qwen3` *(zero-shot)* | `0.96/0.37` | `3/18` | **`0`** | **`1.00`** | **`0.000`** | `0.655` | `3/7`, **`0` FP** | `0/11`, `0` FP | **`0/94`** | **`0/108`** | `32/44` | `0.946` |
| **`v5_no_ex_lr @ 0.01`** | `0.88/0.41` | **`7/18`** | **`2`** | **`0.78`** | **`0.009`** | **`0.720`** | **`6/7`, `0` FP** | `1/11`, `2` FP | **`0/94`** | `1/108` | `5/44` | `0.967` |
| **`v5_mlp_rerank @ 0.02`** | `0.74/0.44` | **`9/18`** | **`3`** | **`0.75`** | **`0.013`** | `0.638` | **`6/7`, `0` FP** | **`3/11`, `3` FP** | **`0/94`** | `2/108` | **`38/44`** | **`0.983`** |

**Key findings on real `2019–2026` incidents:**
1. **`strict_rule` fails `71%` of the time it fires** (`6` exact right vs **`15` false hits** across `UNCOVERED`/`OOD`/`PARTIAL`/wrong-runbook). **`v5` eliminated all `15/15` false hits with zero loss in recall (`6/7, 0 FP` on Slice A!).**
2. **On Slice B (`strict_rule == MISS`, `219/240 = 91.3%`):** `v5_mlp_rerank @ 0.02` rescued **`3/11`** real exact matches with **`0/94` `UNCOVERED` FP**, while simultaneously lifting `E2E69` **`32/44 → 38/44`** and `Adv152` **`0.946 → 0.983`**.
3. **Honest ablation insight:** on **novel future questions without matching exemplars**, `v5_no_ex_lr` achieved the highest ranking (`PR-AUC = 0.720`, `7/18, 2 FP, FPR=0.009`); on **recurring/paraphrased queries**, `v5_mlp_rerank` dominated (`38/44`).

### `100 → 250` Runbook Scale Test (`+150` `train-only` drafts, `scripts/eval_jev_v5_scale_250.py` → `benchmarks/results/jev_v5_scale_250_eval.json`)

| System (`real_test_v2`, `n=240`) | `100` runbooks | `250` runbooks (`+150` train-only drafts) |
|---|---|---|
| `strict_rule` | `TP=6/18, FP=15, Prec=0.29, FPR=0.068` (`UNC=5/94, OOD=6/108`) | `TP=6/18, FP=15, Prec=0.29, FPR=0.068` (unchanged: `21 → 21` raw hits) |
| `v5_no_ex_lr @ 0.02` | `TP=7/18, FP=2, Prec=0.78, FPR=0.009` (`PR=0.720`) | `TP=5/18, FP=2, Prec=0.71, FPR=0.009` (`PR=0.538`, `UNC=0/94, OOD=1/108`) |
| `v5_mlp_rerank @ 0.02` | `TP=9/18, FP=3, Prec=0.75, FPR=0.013` (`PR=0.638`, `SlB=3/11`) | `TP=7/18, FP=4, Prec=0.64, FPR=0.018` (`PR=0.553`, `SlB=1/11, UNC=0/94, OOD=2/108`) |

### Promoted Active Artifact (`data/jev_models/router_model.json` = `v5.1_mlp_rerank-fpr5`, `w_pool=w_dev=w_real=1.0`, unified `cal n=899`)

Replacing `w_real=3.0` + `real_cal`-only thresholding (which dropped `tau_hi` to `0.74` and raised `SO_625` to `10/625`) with **unit weights (`w=1.0`)** and **unified leak-free calibration (`pool_cal=445 + real_cal=240 + so_cal=214`, `max_cal_fpr=0.005`)** cleared all promotion gates (`scripts/check_v5_promotion.py` → `benchmarks/results/jev_v5_promotion_check.json`).

**Honest breakdown (no overselling):**
- **Clean wins without added FP:** `Adv152` (`0.9459 → 0.9692`), `E2E69` (`32/44 → 34/44`, `1` FP unchanged), `SO_holdout` (`2/625 → 1/625`, `u95=0.0071`).
- **Threshold trade-off (`tau_hi 0.96 → 0.94`), NOT free wins:** `V109` (`+2 TP / +2 FP`: `33/44, 7/65 → 35/44, 9/65`) and `real_test_v2` (`+1 TP / +1 FP` within `n_pos=18` noise, while keeping `UNCOVERED=0/94` and `OOD=0/108`).
- **Anti-overfitting stop rule:** because `w_real ∈ {3.0, 1.0, 0.5}` and `max_cal_fpr` were inspected against these 5 suites, we reverted to natural unit weight `w=1.0` and **hard-stop further tuning on these 5 benchmarks** to keep them valid holdouts.

| Metric | `v4.2_mlp_rerank-fpr2` *(prev)* | **`v5.1_mlp_rerank-fpr5` (PROMOTED)** | Delta |
|---|---:|---:|---|
| `tau_hi / tau_lo` | `0.96 / 0.37` | **`0.94 / 0.48`** | slightly lower `tau_hi`, higher `tau_lo` |
| `E2E69` (`EN / RU`, `FP`) | `32/44` (`16 / 16`, `1`) | **`34/44` (`17 / 17`, `1`)** | **`+2 TP`, `0` extra FP** |
| `V109` (`TP/44, FP/65`) | `33/44, 7/65` | `35/44, 9/65` | `+2 TP / +2 FP` *(trade-off)* |
| **`Adv152` `bal_acc` (`HFP/MM`)** | `0.9459` (`0/0`) | **`0.9692` (`0/0`)** | **`+0.0233`, `0` extra FP** |
| **`SO_holdout` (`n=625`)** | `2/625` (`0.32%`) | **`1/625` (`0.16%`, `u95=0.0071`)** | **`-1` FP** |
| `real_test_v2` (`n=240`, `2019–2026`) | `3/18, 0 FP` | `4/18, 1 FP` (`UNCOVERED=0/94`, **`OOD=0/108`**) | `+1 TP / +1 FP` *(trade-off; `n_pos=18`)* |
| Cold-start `unseen_v3` (`n=8`) | `3/8` (`1` hint=`None`) | `3/8` (`1` hint=`None`) | unchanged |

*(Blind manual audit sheet `data/external/real_v5/blind_audit_50.html` and `scripts/compute_judge_kappa.py` are ready for human Cohen's κ verification.)*

## Stage 13 — Postmortem: `train/serve skew` on `exemplar_*` Features & Architectural Decoupling

### Discovery (`scripts/eval_real240_warm.py` → `benchmarks/results/real240_warm_eval.json`)

After an initial synthetic format-drift benchmark (`scripts/eval_trace_format_drift.py`) showed the coupled `v5.1` MLP hitting **`25/30`** on `logfmt_systemd + broken_trace + ru_summary` with `0` wrong-runbook FP (while `cold` scored `1/30` and `strict_rule` scored `2/30`), we audited the **same** production `v5.1` path on chronological **real** incidents (`train+cal <= 2019` → frozen `Real240`, `2019–2026`, `n=240`).

That audit caught a **severe `train/serve skew` bug** in feeding `exemplar_pos_sim / exemplar_neg_sim / exemplar_margin` into the parametric MLP:

- **Root cause:** during training, the pool always contained negative exemplars (`ex_neg ≈ 0.5–0.7`), so the MLP learned a shortcut on `ex_margin = ex_pos - ex_neg`. In production, operators primarily confirm resolved incidents (`label=1`) without collecting exhaustive `label=0` negatives for every possible `OOD` post (`ex_neg = 0.0`).
- **Direct sensitivity probe on a single `OOD` post from `Real240` (`ex_neg = 0.0`):**

| `ex_pos` | `ex_neg` | `v5.1` MLP `p` | Route |
|---:|---:|---:|---|
| `0.0` | `0.0` | `0.0142` | `SAFE_ABSTAIN` |
| `0.4` | `0.0` | `0.7895` | `SLOW_PATH` |
| **`0.5`** | **`0.0`** | **`0.9419`** | **`FAST_PATH` (false positive!)** |
| `0.6` | `0.0` | `0.9859` | `FAST_PATH` |
| `0.7` | `0.0` | `0.9967` | `FAST_PATH` |
| `0.8` | `0.0` | `0.9992` | `FAST_PATH` |

- Dumping all `863` unrelated historical `non-EXACT` posts as global negatives (`pos+neg = 960`) did not fix it either: real `EXACT_MATCH` posts had median `ex_neg = 0.785` (nearly equal to `ex_pos = 0.835`), crushing recall to **`0/18`**.

### Fix (Option 1): Strict Decoupling in `AgentOrchestrator._try_fast_path()`

- **Parametric MLP (`v5.1`):** always receives **cold `(0.0, 0.0, 0.0)`** exemplar features — eliminating the `ex_neg=0.0` shortcut class completely and acting purely as a calibrated safety gate on new/unseen incidents. (As a bonus, pure scalar models skip redundant query embeddings when `ExemplarMemory` is empty.)
- **Non-parametric `ExemplarMemory` (kNN):** operates as a **separate, explicit Stage-1 layer** inside `SREJevArbiter._check_exemplar_memory()` requiring `sim >= 0.80`, `best_pos_source == top_source`, `service_mismatch == 0`, and margin guard when competing negatives exist.
- Regression-locked by `test_orchestrator_try_fast_path_decouples_exemplar_from_mlp` and `test_decoupled_v5_1_blocks_weak_pos_only_ood_shortcut` in `tests/test_jev_v4_semantic.py`.

### Before vs After — Chronological `Real240` (`train+cal` → `test`, `n=240`)

| Mode | Memory | `TP/18` | `FP/222` | Precision | `SlB TP/11` | `SlB FP/208` | `kNN / MLP` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cold` (baseline) | `0` | `3/18` | `2/222` | `0.60` | `0/11` | `2/208` | `0 / 5` |
| `coupled_old_pos_only_mlp` *(buggy)* | `97` | `6/18` | **`52/222`** | **`0.10`** | `2/11` | **`50/208`** | `0 / 58` |
| `coupled_old_pos_neg_mlp` *(buggy)* | `960` | `0/18` | `0/222` | `1.00` | `0/11` | `0/208` | `0 / 0` |
| **`decoupled_v5_1_pos_only` (FIXED)** | **`97`** | **`6/18`** | **`3/222`** | **`0.67`** | **`2/11`** | **`3/208`** | **`5 / 4`** |
| **`decoupled_v5_1_pos_neg` (FIXED)** | **`960`** | **`3/18`** | **`0/222`** | **`1.00`** | `0/11` | `0/208` | `1 / 2` |

**Result:** decoupling **preserved all `6/18` TP** while cutting false positives by **94%** (`52/222 → 3/222`, Precision `0.10 → 0.67`) in `pos_only` mode, and restored **`0/18 → 3/18` (`0/222` FP)** in `pos+neg` mode.

### Before vs After — Synthetic `format-drift` (`n=10` canonical cases × `6` variants)

| Slice | `strict_rule` | `v5.1 cold` | `old coupled MLP` *(buggy shortcut)* | **`decoupled v5.1 LIVE` (`kNN≥0.80 + cold MLP`)** | `kNN / MLP` |
|---|---:|---:|---:|---:|---:|
| `clean_original` | `8/10` | `5/10` | `10/10` | **`10/10`** | `10 / 0` |
| `json_wrapped` | `6/10` | `0/10` | `10/10` | **`9/10`** | `9 / 0` |
| `logfmt_systemd` | `0/10` | `0/10` | `8/10` *(ex_pos=0.58–0.72)* | **`0/10`** | `0 / 0` |
| `broken_trace` | `1/10` | `0/10` | `9/10` *(ex_pos=0.63–0.77)* | **`0/10`** | `0 / 0` |
| `ru_summary` | `1/10` | `1/10` | `8/10` *(ex_pos=0.59–0.75)* | **`1/10`** | `0 / 1` |
| `sibling_negative` *(wrong-rb FP)* | `0/10` | `0/10`† | `0/10`† | **`0/10`†** | — |

† Two formal hits on `sibling_negative` routed covered sibling errors to their **own** correct runbooks (`redis_wrongtype_operation.md`, `nginx_413_request_entity_too_large.md`).

**Honest takeaway:** the earlier `25/30` on `logfmt + broken + ru` came from the exact same `ex_pos ∈ [0.58, 0.77], ex_neg = 0.0` shortcut zone where real `OOD`/`UNCOVERED` posts on `Real240` sit (median `ex_pos = 0.676`). After decoupling, `format-drift` honestly reports **`10/10` on `clean`**, **`9/10` on `json_wrapped` (vs `strict_rule 6/10`)**, and **`1/30` on hard drift** — trading inflated synthetic recall for safety on real `OOD` traffic (`52/222 → 3/222` FP).

## Stage 14 — `real_inscope_v6` (`786` Real Posts, `70` Test Positives) & `SRE-Jev v7` (`1024d` Pair-Interaction, **NO `MiniLM`**)

### Why a New Benchmark (`real_inscope_v6`)?

Random StackExchange tag mining (`Real240`) only hit `18/240 (7.5%)` `EXACT_MATCH` (`±15%` noise per case). `scripts/mine_real_inscope_v6.py` mined **`786` unique real accepted-answer posts** across **`85/100` runbooks** (`503` SO, `128` ServerFault, `95` DBA, `60` Unix; `0` overlap with `1,643` prior IDs / `2,589` texts; strict chronological `train=471 [<=2018-07-09]`, `cal=157`, **`test=158 [2020-07-22..2026-04-26]`**), judged via `deepseek-v4.1-flash` (`ERROR=0, PARSE_ERROR=0, 0 secrets`):
- **`test` (`n=158`):** **`70` `EXACT_MATCH` (`44.3%`)**, `19 PARTIAL`, `19 UNCOVERED`, `50 OOD` (`Slice B strict_rule MISS = 33 EXACT_MATCH`).
- **`strict_rule` baseline on `real_inscope_v6_test`:** **`35/70 TP, 26/88 FP` (`Prec=0.57, FPR=29.5%`, `0/33 Slice B`)**.

### Negative Results Logged Honestly
1. **`rerank_margin` (`top1 - top2`):** hurt standalone (`Real240 PR-AUC`: `0.209 / 0.152` vs `0.570 / 0.567` for `top1`) and hurt multivariate models (`LR: -0.0090`, `HistGB: -0.0132`). Permanently dropped.
2. **Reranker A/B shootout (`scripts/eval_rerankers_v6.py`):** `Xenova/ms-marco-MiniLM-L-6-v2` destroyed `RU T1` on `top-5` reorder (`19/21 → 9/21`); `jinaai/jina-reranker-v2-base-multilingual` lifted `RU T1` to **`21/21 (100%)`** and `Real240 Slice B T1` to **`8/11 (+2)`**, at `1.11 GB` / `2.6–4.7 s/q` CPU.
3. **13-scalar ceiling (`scripts/train_eval_jev_v6.py`):** after removing `exemplar_*` features, `LR` (`0.716`), `MLP` (`0.721`), `HistGB` (`0.672`), and `v5.1_prod_cold` (`0.729`) all plateaued at **`PR-AUC ≈ 0.70–0.73`**. We also caught & fixed a `23 p.p.` `bm25_top1` extraction skew in `prepare_v6_candidates.py` by rebuilding `real_v6` `x12` through the exact production `RunbookRetriever._fuse_rankings`.

### Breakthrough: `SRE-Jev v7` — Direct `1024d` Semantic Pair-Interaction (`0 ms` `MiniLM`, `0` `exemplar_*` Skew)

Instead of compressing `1,024` Qwen3 dimensions into `13` blind scalars, `v7` feeds **`[q_emb, q_emb * d_emb, |q_emb - d_emb|, x12]` (`3,084d`)** directly into a pure-`numpy` JSON 1-layer ReLU-MLP (32 units). At inference this adds **`~0.2 ms` CPU and `0 MB` extra model weights** (reusing the existing query embedding and ChromaDB chunk vector) — and **drops `MiniLM` completely** (`requires_reranker = False`).

### Strict Leak-Free `cal`-Split Shootout (`scripts/train_promote_jev_v7.py` → `benchmarks/results/jev_v7_cal_shootout.json`)

| Model (`train=4,004`, `cal=1,099`, `0` peeking) | `tau` | `R6 TP/70` | `R6 FP/88` | `Prec` | `SlB` (`/33`) | `R6 PR` | `Real240` (`PR`) | `SO_625` (`PR`) | `E2E69 TP/44` (`PR`) | `Adv PR` | `MiniLM` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `strict_rule` | exact | `35/70` | **`26/88`** | `0.57` | `0/33` | — | `6/18, 15F` | — | `0/44` | — | — |
| `v5.1_prod_cold` *(prev)* | `0.94` | `12/70` | `3/88` | `0.80` | `5/33` | `0.736` | `3/18, 2F` (`0.698`) | `2/625` (`0.37`) | `4/44` (`0.912`) | `0.995` | YES |
| **`v7_full_q_no_rr_mlp32@0.000` (PROMOTED)** | **`0.91`** | **`17/70`** | **`1/88`** | **`0.94`** | **`8/33`** | **`0.783`** | **`3/18, 1F`** (`0.630`) | **`6/625`** (`0.31`) | **`20/44` (`0.971`)** | `0.992` | **NO (`0 ms`)** |
| `v7_full_q_no_rr_lr@0.000` | `0.96` | `11/70` | **`1/88`** | `0.92` | `5/33` | **`0.817`** | `1/18, 0F` (`0.613`) | `3/625` (`0.30`) | **`24/44` (`0.978`)** | `0.989` | NO (`0 ms`) |
| `v7_full_q_rr_mlp32@0.002` | `0.86` | `18/70` | `2/88` | `0.90` | `6/33` | `0.800` | `4/18, 1F` (`0.715`) | `6/625` (`0.35`) | `23/44` (`0.971`) | `0.994` | YES |

**Why `v7_full_q_no_rr_mlp32@0.000` was promoted to `data/jev_models/router_model.json` (`1.75 MB` pure JSON):**
- **Simultaneously improved TP AND FP** over `v5.1_prod_cold` on `real_inscope_v6_test` (`12/70, 3 FP → 17/70, 1 FP`, **`Prec 0.94`**, **`26×` fewer FP than `strict_rule`**), `Real240` (`3/18, 2 FP → 3/18, 1 FP`), and **`E2E69` (`4/44 → 20/44`, `5.0×`!!)** — strictly at `max_cal_fpr = 0.000` (`SO_625 = 6/625 = 0.96% <= 1%`), with **zero `MiniLM` latency** and **zero `exemplar_*` skew**.
- **Honest trade-off noted:** `SO_625` rose from `2/625 (0.32%)` to `6/625 (0.96%)` and `Real240 PR-AUC` dipped `0.698 → 0.630` (generic `13` scalars still slightly edge out `1024d` embeddings on brand-new unseen services).

### Live `v7` + Decoupled `ExemplarMemory` (`sim >= 0.80`) Verification

| Dataset | Mode | `TP` | `FP` | `Precision` | `Slice B` | `kNN / MLP` |
|---|---|---:|---:|---:|---:|---:|
| `real_inscope_v6_test` (`n=158`) | `cold` | `16/70` | **`1/88`** | **`0.94`** | `7/33` | `0 / 17` |
| `real_inscope_v6_test` (`n=158`) | **`+kNN pos_only`** | **`29/70`** | `9/88` | `0.76` | **`16/33` (`48.5%`)** | `29 / 9` |
| `real_inscope_v6_test` (`n=158`) | `+kNN pos+neg` | `24/70` | `7/88` | `0.77` | `12/33` | `23 / 8` |
| `Real240` (`n=240`) | `cold` | `3/18` | **`1/222`** | **`0.75`** | `0/11` | `0 / 4` |
| `Real240` (`n=240`) | **`+kNN pos_only`** | **`5/18`** | **`2/222`** | `0.71` | `2/11` | `5 / 2` |
| `Real240` (`n=240`) | **`+kNN pos+neg`** | `3/18` | **`0/222`** | **`1.00`** | `0/11` | `1 / 2` |

## Stage 15 — `SRE-Jev v7.1`: SVD Compression vs Collapsed 2-Logit Meta-LR (`107.2 KB`, `0 ms` `MiniLM`)

Testing SVD/PCA compression (`64d`/`128d` fit strictly on `train`) and a 2-logit `meta-LR` (`logit(s12_lr) + logit(full_q_no_rr_lr)` fit strictly on `cal`) (`scripts/eval_jev_v7_1_svd_ensemble.py` → `benchmarks/results/jev_v7_1_svd_ensemble_eval.json`, `18.6 s`, zero holdout peeking):

| Model | `tau` | `R6 TP/70` | `R6 FP` | `SlB` | `R6 PR` | `Real240` (`PR`) | `SO_625` (`PR`) | `E2E69` (`PR`) | `Adv PR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v7` *(prev `mlp32`, `1.75 MB`)* | `0.91` | `17/70` | `1` | `8` | `0.783` | `3/18, 1F` (`0.630`) | `6/625` (`0.31`) | `20/44` (`0.971`) | `0.992` |
| `svd64_no_rr_lr@0.000` | `0.96` | `5/70` | `0` | `2` | `0.783` | `0/18, 0F` (`0.595`) | `0/625` (`0.35`) | `10/44` (`0.977`) | `0.987` |
| `svd128_no_rr_lr@0.000` | `0.92` | `15/70` | `2` | `7` | `0.808` | `2/18, 0F` (`0.616`) | `4/625` (`0.30`) | `22/44` (`0.973`) | `0.987` |
| **`v7.1_meta_s12_fq_no_rr@0.000` (PROMOTED)** | **`0.93`** | **`15/70`** | **`1`** | **`7`** | **`0.800`** | **`4/18, 0F` (`0.682`)** | **`3/625` (`0.32`)** | **`17/44` (`0.973`)** | **`0.996`** |

- **Exact algebraic collapse:** since both `s12_lr` and `full_q_no_rr_lr` are linear, the 2-logit `meta-LR` collapsed into **one single `3,084`-weight linear JSON artifact (`107.2 KB`, `16.3×` smaller than `v7` MLP, `max_diff = 1.02e-05`)** with **zero code changes** in `src/`.
- **Improvements over `v7`:** `SO_625` cut in half (`6/625 → 3/625`), `Real240` improved on all three metrics (`3/18, 1F, PR=0.630 → 4/18, 0F, PR=0.682`), `R6 PR` lifted (`0.783 → 0.800`), `Adv PR` lifted (`0.992 → 0.996`).

## Stage 16 — `SRE-Jev v8` Active Learning (`+300` Borderline Cases `<= 2019-07-21`) & Diminishing Returns

Targeted the top-15 uncertainty runbooks of `v7.1` (`0.35 <= p <= 0.95` on `train`), mined `637` fresh StackExchange posts (`<= 2019-07-21`, `0` overlap with all 6 holdouts), scored with `v7.1`, selected `300` borderline cases (`median p = 0.5808`), and judged via `deepseek-v4.1-flash` (`ERROR=0, PARSE_ERROR=0, 0 secrets`, **`184 EXACT_MATCH [182 top-1 OK], 43 PARTIAL, 31 UNCOVERED, 42 OOD`**).

| Model (`scripts/eval_jev_v8_active_learning.py`) | `tau` | `R6 TP/70` | `R6 FP` | `R6 PR` | `Real240` (`PR`) | `SO_625` (`PR`) | `E2E69` (`PR`) | `Adv PR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v7.1_prod` (kept in prod, `107 KB`)** | **`0.93`** | **`15/70`** | **`1`** | `0.800` | **`4/18, 0F`** (`0.682`) | **`3/625`** (`0.32`) | `17/44` (`0.972`) | `0.996` |
| `v8_al_w1_meta@0.000` | `0.89` | `16/70` | `4` | `0.798` | `4/18, 1F` (**`0.698`**) | `6/625` (**`0.35`**) | `21/44` (`0.971`) | **`0.998`** |
| `v8_al_w2_meta@0.000` | `0.91` | `15/70` | `3` | `0.793` | `4/18, 0F` (**`0.698`**) | `6/625` (**`0.35`**) | `17/44` (`0.970`) | `0.997` |
| `v8_al_mlp32@0.000` | `0.92` | `15/70` | `2` | **`0.805`** | `2/18, 0F` (`0.667`) | `5/625` (`0.33`) | **`25/44` (`0.978`)** | `0.991` |

- **What improved:** ranking (`PR-AUC`) improved across out-of-distribution suites (`Real240: +0.016`, `SO_625: +0.030`, `Adv152: +0.002`; `MLP32 E2E69: 17 → 25/44`).
- **Why `v7.1_prod` was KEPT (no blind promotion):** the AL batch's `61%` positive concentration shifted `tau_hi` downward (`0.93 → 0.89`), increasing FP on `R6` (`1 → 4/88`) and `SO_625` (`3 → 6/625`).
- **Strategic takeaway:** across `5,403` train+cal rows, all router heads on the **frozen** `Qwen3-Embedding-0.6B` encoder now converge onto the same plateau (`R6 PR ≈ 0.80`, `Real240 PR ≈ 0.70`, `SO_625 PR ≈ 0.35`, `E2E69 PR ≈ 0.97–0.98`, `Adv PR ≈ 0.998`). Further meaningful lift requires **Idea #4: Contrastive LoRA fine-tuning of the encoder itself** (`MultipleNegativesRankingLoss` on `(log, true_runbook, hard_sibling_runbook)` triplets).

## Stage 17 — Contrastive LoRA Fine-Tuning of `Qwen3-Embedding-0.6B` (`18 MB` Adapter, `12 min` T4)

Trained LoRA (`r=16, alpha=32`, `q_proj/k_proj/v_proj/o_proj`, `4.59M / 600.4M = 0.76%` trainable params, `fp16` AMP + `fp32` master weights, `3` epochs, `lr=1.5e-4`, `MultipleNegativesRankingLoss`) strictly on **`631` leak-free triplets** (`real_v5_train: 84`, `real_v6_train: 164`, `al_v8: 184`, `dev_exp_en: 102`, `dev_exp_ru: 97`; **`0` overlap** with `617` forbidden holdout IDs / `723` texts).

### Untouched Frozen Holdout Comparison (`scripts/eval_lora_holdouts_colab.py` → `benchmarks/results/lora_holdout_comparison.json`, `54.7 s` T4)

| Suite / Metric (whole-runbook `1,600`-char docs) | Base `Qwen3-0.6B` | **LoRA `Qwen3-0.6B` (`18 MB`)** | Delta |
|---|---:|---:|---:|
| **`cal` (`71+ / 326-`) `Recall@1` / `MRR` / `gap`** | `0.930` / `0.962` / `0.174` | **`0.944` / `0.968` / `0.251`** | **`+0.014` / `+0.005` / `+44%`** |
| `cal` `Recall@3` | `1.000` (`71/71`) | `0.986` (`70/71`) | `-0.014` (`-1`) |
| **`Real240` `separation_gap` (`pos - neg`)** | `0.1835` (`0.710 - 0.527`) | **`0.2764`** (`0.677 - 0.401`) | **`+50.6%` wider** |
| `Real240` `T1` / `SlB_T1` / `top-1 PR-AUC` | `16/18` / `9/11` / `0.741` | `16/18` / `9/11` / `0.727` | held (`PR: -0.014`) |
| **`real_v6` `separation_gap` (`pos - neg`)** | `0.1225` (`0.718 - 0.596`) | **`0.1921`** (`0.707 - 0.515`) | **`+56.8%` wider** |
| **`real_v6` `top-1 PR-AUC`** *(pure cosine!)* | `0.7408` | **`0.7801`** | **`+0.0393`** |
| **`V109` `T1` (`ALL` / `EN` / `RU`)** | `40/44` (`21/23`, `19/21`) | **`42/44`** (`21/23`, **`21/21`!**) | **`+2` TP (`RU 100%`!)** |
| **`V109` `separation_gap`** | `0.0433` | **`0.0667`** | **`+54.0%` wider** |
| `E2E69` `top-1 PR-AUC` | `0.8994` | **`0.9049`** | `+0.0055` |
| **`SO_625` `neg_mean_cos` / `neg_p95_cos`** | `0.4991` / `0.6498` | **`0.3921`** / **`0.6437`** | **`-0.1070`** / `-0.0061` |
| **`format-drift` `sibling` cosine (`min / med / max`)** | `0.298 / 0.392 / 0.479` | **`-0.094 / 0.077 / 0.173`** | **`-0.306` max** |
| `format-drift` 1-shot `@0.35` (`json/log/brk/ru/sib`) | `10/10/10/10/6` | **`10/10/10/9/0`** | **`39/40`, `0` sibling FP** |

**Key findings (honest & actionable):**
1. **`+44%` to `+57%` wider `pos - neg` separation gap** across `cal`, `Real240`, `real_v6`, and `V109`, while hitting **`RU T1 = 21/21 (100%)`** and **`V109 T1 = 42/44`** with **zero reranker (`0 ms`)** — matching `jina-reranker-v2-multilingual`'s `RU 21/21` without its `1.11 GB` / `2.6 s` CPU overhead!
2. **Sibling collapse on `format-drift`:** max same-service sibling cosine dropped `0.479 → 0.173` (`3×` lower), making mutated repeats (`logfmt`, `broken`, `ru`) cleanly separable from sibling failures.
3. **Whole-runbook bonus finding:** evaluating whole-runbook `1,600`-char docs lifted even the **base** `Qwen3-0.6B` `Real240 T1` from `13/18` (chunked ChromaDB) to **`16/18`** (`Slice B: 6/11 → 9/11`!) and `real_v6` from `63/70` to **`65/70`**.
4. **Honest caveats:** pure-cosine `top-1 PR-AUC` dipped slightly on `real240` (`0.741 → 0.727`) and `v109` (`0.506 → 0.495`) despite wider gaps, and `cal` `Recall@3` moved `71/71 → 70/71`.

## Stage 18 — `SRE-Jev v9` (`LoRA` + Whole-Runbook `1,600`-char Docs, `ONNX FP16` Parity `0.999994`, Opt-In `v4.0.0`)

Exported the merged `LoRA` adapter as a single-file **`model_fp16.onnx` (`1,137.4 MB`, `scripts/export_lora_onnx_colab.py`)** and verified bit-exact parity vs PyTorch FP16 (`n=40`): **`mean = 0.999994 | p05 = 0.999991 | min = 0.999990`**.

Trained and evaluated `SRE-Jev v9` (`scripts/eval_promote_jev_v9_lora.py` → `benchmarks/results/jev_v9_lora_eval.json`) strictly on `train = 1,715` (`627+`) / `cal = 611` (`78+`, `r5_cal + r6_cal + so_cal`) over `100` whole-runbook `1,600`-char docs (`0 ms` MiniLM, `0` exemplar skew). Whole-runbook `LoRA` RRF top-1 ceilings: **`Real240 = 16/18` (`SlB: 9/11`)**, **`real_v6_test = 65/70` (`SlB: 29/33`)**, **`V109 = 42/44` (`RU 21/21`)**.

### Frozen Holdout Comparison (`v9` vs `v7.1_prod`)

| Model (`meta_s12+fq`, 0 ms MiniLM) | `tau` | `R6` (`TP/70, FP, SlB, PR`) | `Real240` (`TP/18, FP, SlB, PR`) | `SO_625` (`FP, PR`) | `E2E69` (`TP/44, PR`) | `Adv152` (`TP/66, FP`) |
|---|---:|---|---|---|---|---|
| `v7.1_prod` *(default git, base Qwen3 chunks)* | `0.93` | `15/70, 1F` (`SlB=7`, `0.800`) | `4/18, 0F` (`SlB=0`, `0.682`) | `3/625` (`0.48%`, `0.315`) | `17/44` (`0.973`) | **`46/66, 0F`** |
| `v9_lora_meta_s12+fq@0.005` | `0.80` | `17/70, 1F` (`SlB=6`, **`0.816`**) | `2/18, 0F` (`SlB=1`, **`0.885`**) | `3/625` (`0.48%`, **`0.423`**) | `20/44` (`0.949`) | `30/66, 0F` |
| **`v9_lora_meta_s12+fq@0.010`** *(opt-in artifact)* | **`0.74`** | **`23/70, 1F` (`SlB=8`, `0.816`)** | **`5/18, 0F` (`SlB=2`, `0.885`)** | **`4/625` (`0.64%`, `0.423`)** | **`21/44` (`0.949`)** | `38/66, 0F` |
| `v9_no_al_meta_s12+fq@0.010` *(ablation w/o `al_v8`)* | `0.73` | `21/70, 2F` (`SlB=8`, `0.798`) | `4/18, 0F` (`SlB=1`, `0.832`) | `4/625` (`0.64%`, `0.400`) | **`23/44`** (`0.951`) | `37/66, 0F` |
| `v9_lora_mlp32@0.005` | `0.83` | `11/70, 1F` (`SlB=4`, `0.816`) | `1/18, 0F` (`SlB=1`, `0.780`) | `1/625` (`0.16%`, `0.385`) | `18/44` (`0.952`) | `28/66, 0F` |

**Key findings & honest caveats:**
1. **`Real240 PR-AUC`: `0.682 → 0.885` (`+0.203`)** — top-10 highest-scoring incidents out of `240` real `2019–2026` posts are **`10/10` exact matches (`0` FP)**.
2. **`R6`: `15/70 → 23/70` (`+8 TP`, `0` extra FP, Precision `95.8%`, `SlB=8`)**.
3. **Active Learning (`al_v8`) paid off once LoRA fixed the encoder:** adding `al_v8` lifted `R6 PR` (`0.798 → 0.816`, `+2 TP, -1 FP`), `Real240 PR` (`0.832 → 0.885`, `+1 TP, SlB 1 → 2`), and `SO_625 PR` (`0.400 → 0.423`).
4. **Honest trade-offs:** `Adv152` stays `0` FP but lower TP (`46 → 38/66`); `E2E69` has `1` unjudged `SO_holdout` post scored `label=0` (`"How to reset Postgres' primary key sequence..."` → `postgresql_sequence_out_of_sync.md` at `p=0.940`, frozen labels untouched); `SO_625 = 4/625 (0.64%, u95 = 0.0142)` stays safely under `<= 1%`.

### `ExemplarMemory` `cal`-Calibrated Threshold Check (`SO_625 neg_p95_cos = 0.6437`)

Strict unedited labels across `cal` (`n=533` neg) and `SO_625` (`n=625` neg) confirm the threshold must **not** be lowered below `0.80`: `sim >= 0.80` gives `cal 1.88% / SO_625 2.22%`, `sim >= 0.88` gives `cal 1.31% / SO_625 1.11%`, and **`sim >= 0.90`** is the first threshold strictly clearing `<= 1%` on both (**`cal = 8TP/5FP (0.94%)`**, **`SO_625 = 3TP/2FP (0.32%)`**). *(Audit note: the top-8 `SO_625` matches at `>=0.80` are unjudged exact/close matches to `r5/r6/al_v8` runbooks such as `docker.sock permission denied`, `redis connection refused`, and `FATAL: role "postgres" does not exist`; frozen labels were kept untouched.)*

### Safe Opt-In Packaging (`v4.0.0`)

- **`data/jev_models/router_model.json`** remains **`v7.1_prod` (`107.2 KB`, base FastEmbed `Qwen/Qwen3-Embedding-0.6B-Q`)** so fresh git clones, CI, and Docker work out of the box without a `1.19 GB` ONNX binary.
- **`data/jev_models/router_model_v9_lora.json`** (`~107 KB`, collapsed `3,084`-weight linear JSON, `v9_lora_meta_s12_fq_no_rr@0.010`, `tau_hi=0.74`) ships alongside it with a **dual fail-safe lock**: `embedding_model = "Qwen/Qwen3-Embedding-0.6B-LoRA-v1"` **and** `requires_onnx = true`. `SREJevArbiter` refuses to score `v9` on base `Qwen3` or whenever `EMBEDDING_ONNX_PATH` is unset (`reason="embedding_model_mismatch"`).
- Enable locally via `.env`: `EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B-LoRA-v1`, `EMBEDDING_ONNX_PATH=./data/external/lora_v1/model_fp16.onnx` (with sibling `tokenizer.json`), `EMBEDDING_WHOLE_RUNBOOK=true`, `JEV_MODEL_PATH=./data/jev_models/router_model_v9_lora.json`, `JEV_EXEMPLAR_SIM_THRESHOLD=0.90`, then `python scripts/index_runbooks.py --clean --whole`.

## Stage 19 — Архитектурный вывод о правилах и честная таблица «по обученным ранбукам»

### Какие правила оставлять, а какие — нет

1. **Жёсткие текстовые правила выбора ранбука (`strict_rule` по regex/token) как *самостоятельный роутер* больше не нужны.** На реальных будущих постах они уступают `SRE-Jev` по надёжности (`Real240`: `28.6%` vs **`100%` Precision**; `R6`: `60.0–60.7%` vs **`95.8%` Precision**) и слепы к перефразам (`0/44` на `E2E69`). Их место — **быть входными признаками внутри `SRE-Jev`** (`bm25_hit`, `bm25_is_top1`, `service_match`, `has_fatal_keyword`, `has_exception_token`), чтобы калиброванный роутер сам взвешивал совпадение ключевых слов и семантику пары `[q, q*d, |q-d|, x12]`.
2. **Детерминированные *safety-* и *telemetry-*правила остаются навсегда** (здесь нужна гарантия, а не вероятность):
   - **`CommandRiskGuardrail`** (`SAFE_READONLY` / `NEEDS_APPROVAL` / `DESTRUCTIVE_BLOCKED`);
   - **`service_mismatch == 1 → SAFE_ABSTAIN`** (ранбук одного сервиса никогда не уйдёт в `FAST_PATH` для другого);
   - **`LogSanitizer`** (маскировка токенов/паролей/JWT до хранения и LLM);
   - **Телеметрия и `config_drift`** (`RED/USE`, `cascade_earliest_onset`, `pg_settings` diff — чтение фактов, не классификация текста).
3. **Внедрение в реальную эксплуатацию:** начинать с HITL-цикла (`FAST_PATH` только при `p >= tau_hi` + `FPR <= 1%`, остальное → LLM → кнопки `👍`/`👎`). Первые `300–500` реальных инцидентов одного стека и формата логов дают несравнимо больший прирост recall для `LoRA v2`, чем разношёрстный открытый StackOverflow.

### Честная таблица: «из всех трейсов» vs «только по обученным с реальным ранбуком» (`SRE-Jev v9 + LoRA @ 0.010`, `tau=0.74`, `wrong_rb_fp = 0` везде)

В `train` (`r5_train + r6_train + al_v8 + dev_exp` / `train_triplets.jsonl`) положительные примеры покрывают **`91` из `100` ранбуков** (`69` из них — с реальными SO-постами, остальные — только синтетические перефразы `dev_exp`).

| Набор (всего трейсов) | Есть реальный ранбук (`all_exact`) | Обучались на этом ранбуке (`seen_in_train`) | Из них реальные SO-примеры (`seen_real`) | Потолок ретривера (`top-1 ok`) | `strict_rule` (`TP`, `FP`, `Prec`) | **`v9 + LoRA`** (`по всем` / `по обученным` / `по seen_real`) | `v9` `FP` (`wrong_rb`) |
|---|---:|---:|---:|---:|---|---|---|
| **`Real240`** (`n=240`, `2019–2026`) | `18/240` (`7.5%`) | `17/18` (`1` zero-shot!) | `7/18` *(5 — по 1–2 шт.!)* | `16/18` (`15/17` seen, `6/7` real) | `7/18`, **`14` FP** (`33.3%`)* | **`5/18` (`27.8%`)** / `4/17` (`23.5%`) / `0/7` *(+`1/1` zero-shot!)* | **`0` (`0`)** |
| **`real_v6_test`** (`n=158`, `2020–2026`) | `70/158` (`44.3%`) | **`70/70`** (`100%`) | `48/70` | **`65/70`** (`92.9%`) | `36/70`, **`24` FP** (`60.0%`) | **`23/70` (`35.4%` от `top-1`)** / `23/70` (`32.9%`) / **`16/48` (`33.3%`)** | **`1` (`0`)** (`95.8%` Prec) |
| **`E2E69`** (`n=69`, EN+RU перефразы) | `44/69` (`63.8%`) | **`44/44`** (`100%`) | `34/44` | **`42/44`** (`95.5%`, **`RU 21/21`**) | **`0/44`**, `0` FP (`0%`) | **`21/44` (`50.0%` от `top-1`)** / `21/44` (`47.7%`) / **`17/34` (`50.0%`)** | `1`† (**`0`**) |

*\*Примечание к `Real240 strict_rule`: на `top-1` от `LoRA + whole-runbook` вышло `7 TP / 14 FP` (`33.3%` Prec); на собственном чанкованном `top-1` из Stage 12 (`jev_v5_real_eval.json`) было `6 TP / 15 FP` (`28.6%` Prec).*
*†Примечание к `E2E69`: единственный «FP» (`p=0.940`) — неразмеченный пост из `SO_holdout` (`"How to reset Postgres' primary key sequence..."` → `postgresql_sequence_out_of_sync.md`), замороженные метки не тронуты; ошибок выбора чужого ранбука **`wrong_rb_fp = 0`** на всех трёх наборах.*

**Сводно по всем `132` кейсам с реальным ранбуком (`Real240 + real_v6_test + E2E69`):**
- **`strict_rule` (правила):** **`43/132` (`32.6%`)** и **`38` ошибок** (`46.9%` ответов — ложные!).
- **`SRE-Jev v9 + LoRA`:** **`49/132` (`37.1%`)** и всего **`2` ошибки** (**в 19× меньше ошибок**, Precision **`96.1%`**, **`wrong_rb_fp = 0`**!).

### Точный разбор бутылочного горлышка (`83` пропущенных кейса из `132`)

| Категория | Кейсов | Доля от `132` | Смысл |
|---|---:|---:|---|
| `CAUGHT_TP` (`p >= 0.74`, `ag=True`) | `49` | `37.1%` | Пойманы в `FAST_PATH` (`2` FP, `0` чужих ранбуков) |
| **`low_conf` (`p < 0.50`)** | **`44`** | **`33.3%`** | **Главное горлышко:** редкие ранбуки (`0–2` примера в `train`), короткие/шумные посты, нет форматных аугментаций в `LoRA` |
| **`below_tau_hi` (`0.50 <= p < 0.74`)** | **`27`** | **`20.5%`** | Цена безопасности `SO_625 <= 1%` — модель уже узнала эти кейсы, но гейт осторожничает |
| `retriever_miss` (`t1 != gold`) | `9` | `6.8%` | Потеряны ещё до `SRE-Jev` |
| `service_mismatch_blocked` | `3` | `2.3%` | Сработал жёсткий замок несовпадения сервиса (напр. алиасы) |
| `agreement_gate_blocked` | `0` | `0.0%` | Не потерял ни одного кейса |

**Кривая компромисса `tau_hi` (почему выбрали `0.74`, а не `0.50–0.60`):**

| `tau_hi` | `TP / 132` (`%`) | `FP` (`R240 / R6 / E2E`) | `SO_625` (`FPR`) |
|---:|---|---|---|
| **`0.74`** *(выбран)* | **`49/132` (`37.1%`)** | `0 / 1 / 1` (сумма **`2`**) | **`4/625` (`0.64%`)** ✅ |
| `0.70` | `53/132` (`40.2%`) | `0 / 2 / 1` (`3`) | `6/625` (`0.96%`) |
| `0.60` | `66/132` (`50.0%`) | `0 / 2 / 1` (`3`) | `12/625` (`1.92%`) ❌ |
| `0.50` | `75/132` (`56.8%`) | `0 / 7 / 1` (`8`) | `16/625` (`2.56%`) ❌ |
| `0.40` | `89/132` (`67.4%`) | `1 / 15 / 1` (`17`) | `21/625` (`3.36%`) ❌ |

**Честный вывод из разбивки:**
1. На `Real240` **`92.5%` постов (`222/240`) вообще не имели ранбука в базе**, а из `18` покрытых только **`7`** имели реальные SO-примеры в `train` (5 из них — по 1–2 примера!). Поэтому судить о recall по «`5/240`» некорректно, а честные цифры на по-настоящему обученных ранбуках — **`33–35%` recall при `95.8%` Precision на реальных постах `real_v6_test`** и **`50%` recall (`0` wrong-runbook FP) на жёстких EN+RU перефразах `E2E69`**, где правила дают **`0%`**.
2. В `0/7` на `seen_real` внутри `Real240` честно видно, что при 1–2 реальных примерах на редкий ранбук (плюс `k3s localhost:8080` `p=0.503` и `systemd unit not found` `p=0.495` ниже `tau=0.74`) роутер осторожничает и отправляет кейс в `SLOW_PATH` к LLM. Именно это и закрывается потоком реальных тикетов компании.

## Stage 20 — Независимая переразметка `SO` (`858`), дуэль `LoRA v1` vs `LoRA v2` и `SRE-Jev v10` (`v4.1.0`)

### 1. Независимая переразметка `so_cal + so_holdout` (`deepseek-v4.1-flash`, `0` ручных правок)

Аудит `4/4` «FP» у `v9` на `SO_625` выявил, что **все 4** были реальными совпадениями (`docker.sock permission denied`, `docker-compose: redis connection refused between containers` и др.). Переразметили все **`858`** строк беспристрастным `union(top-5 LoRA Qwen3 + top-3 BM25)` (`scripts/prepare_so_rejudge.py` + `scripts/judge_real_inscope_v6_corp.py` → `benchmarks/results/so_rejudge_summary.json`, `ERROR=0, PARSE_ERROR=0, 0` секретов):
- **`so_cal` (`n=214`):** `legacy_exact = 0` → **`clean_exact = 16`** (`16` верных матчей ранее отравляли `cal` как `label=0`!).
- **`so_holdout` (`n=644`):** `legacy_exact = 19` → **`clean_exact = 36`** (`27` спасено из `0 → EXACT_MATCH`, `10` понижено из `1 → non-exact`, **`608` чистых негативов**).
- **`SO` `PR-AUC` у существующего `v9` (без переобучения!):** **`0.423 → 0.709` (`+0.286`)**.
- Слепой ручной аудит: `data/external/so_clean/blind_audit_50_so.jsonl` (`n=50`, вердикты скрыты, для Cohen's κ).

### 2. Честная дуэль `LoRA v1` (`631` чистых) vs `LoRA v2` (`1,870` с обёртками) (`scripts/eval_jev_v10_showdown.py` → `benchmarks/results/jev_v10_showdown.json`)

В `LoRA v2` добавили `1,239` **отличных от `eval_trace_format_drift.py`** аугментаций (`ECS NDJSON`, `RFC-3164 syslog`, `YAML envelope`, `error-line slice`, **`0` утечек** против `617` IDs / `780` текстов, `rare_runbooks <= 2: 31 → 0`). **Результат — честная победа `LoRA v1` на реальных тикетах:**

| `PR-AUC` (выше = лучше) | **`LoRA v1`** (`631` чистых) | `LoRA v2` (`1,870` с обёртками) | Победитель |
|---|---:|---:|---|
| **`Real240`** (`2019–2026`) | **`0.876`** | `0.761` (`-0.115`) | **`v1`** |
| **`real_v6_test`** (`2020–2026`) | **`0.823`** | `0.801` | **`v1`** |
| **`SO_608_clean`** | **`0.695`** | `0.692` | **`v1`** |
| **`Adv152`** | **`0.993`** | `0.984` | **`v1`** |
| `E2E69` (EN+RU перефразы) | `0.949` | **`0.961`** | `v2` |

*Урок:* когда `2/3` батчей составляют синтетические обёртки (`ECS/syslog/YAML`), градиент уходит в игнорирование обёрток и размывает тонкое разделение реальных инцидентов (`Real240 PR -0.115`, `format-drift json mean_sim: 0.809 → 0.754`). **`LoRA v2` НЕ промоутим**; остаётся **`LoRA v1` (`model_fp16.onnx`, `parity 0.999994`)**.

### 3. Промотирован **`v10_lora_v1_clean_cal@0.020`** (`data/jev_models/router_model_v9_lora.json`, `tau=0.69`, `SO_625_legacy` рядом с `SO_608_clean`)

| Модель | `tau` | `132` с ранбуком | `Real240` | `real_v6_test` | `E2E69` | `Adv152` | **`SO_625_legacy`** | **`SO_608_clean`** (`TP`, `wrb`) |
|---|---:|---|---|---|---|---|---|---|
| `strict_rule` *(правила)* | — | `43/132` (`32.6%`) | `7/18, 14F` | `36/70, 24F` | `0/44` | — | — | — |
| `v9` *(`v1`, `cal_legacy`)* | `0.74` | `49/132` (`37.1%`) | `5/18, 0F` | `23/70, 1F` | `21/44` | `38/66, 0F` | `4/625` (`0.64%`) | **`0/608` (`0.00%`)** (`TP=9, wrb=0`) |
| **`v10_v1_clean@0.020`** *(opt-in `v4.1.0`)* | **`0.69`** | **`60/132` (`45.5%`)** | **`5/18, 0F`** | **`26/70, 1F` (`96.3%`)** | **`29/44` (`65.9%`)** | **`52/66, 0F`** | `11/625` (`1.76%`) | **`2/608` (`0.33%`)** (`TP=15, wrb=0`) |
| `v10_v2_clean@0.020` *(отклонён)* | `0.62` | `66/132` (`50.0%`) | `6/18, 2F` | `26/70, 5F` | `34/44` | `51/66, 0F` | `11/625` (`1.76%`) | `4/608` (`0.66%`) (`TP=15, wrb=0`) |

- **Против правил (`strict_rule`):** **`60/132` (`45.5%`) против `43/132` (`32.6%`)** — на **`+17` пойманных кейсов больше**, при **`2` ошибках против `38`** (плюс `1` неразмеченный `SO_holdout` в `E2E69`, **`0` чужих ранбуков** на всех 4 наборах!).
- **`ExemplarMemory` (`LoRA v1`, чистые метки):** `sim >= 0.85 → SO_608_clean = 6/608 (0.99%)`, **`sim >= 0.88 → 3/608 (0.49%)`**, **`sim >= 0.90 → 0/608 (0.00%, TP=5)`** (дефолт в `.env.example` оставлен `0.90`).
- Дефолт в git **`data/jev_models/router_model.json` (`v7.1_prod`)** по-прежнему не тронут — чистый клон, CI и Docker работают без `1.19 GB` ONNX. Веса `LoRA v1` (`model_fp16.onnx`, `qwen3_sre_lora_merged.tar.gz`, `tokenizer.json`) размещены в [GitHub Release `v4.0.0`](https://github.com/ApTMaLt/incident-triage-agent/releases/tag/v4.0.0) (используются без изменений и в `v4.1.0`).

## Stage 21 — Независимый слепой кросс-модельный аудит судьи (`Gemini` vs `deepseek-v4.1-flash`, `n=100`)

> **Важно (правило честности):** это **независимый слепой кросс-модельный аудит** другого семейства LLM (`Gemini` vs `deepseek-v4.1-flash`, без доступа к вердиктам судьи до записи меток), а **не** ручная разметка человеком. Числа пересчитаны локально (`benchmarks/results/judge_cross_model_audit_n100.json`).

| Набор | `n` | 4-class agree | 4-class Cohen's κ | Binary (`EXACT` vs rest) | Binary κ | `DeepSeek` `EXACT` `Prec / Rec` | Совпадение ID ранбука |
|---|---:|---:|---:|---:|---:|---|---|
| `real_v5` (`Real240`) | `50` | `82.0%` | `0.714` | `96.0%` (`48/50`) | `0.648`\* | `0.500` (`2/4`) / `1.000` (`2/2`) | **`2/2` (`100%`)** |
| `real_v6` (`real_inscope_v6_test`) | `50` | `82.0%` | `0.684` | `92.0%` (`46/50`) | **`0.831`** | **`1.000` (`29/29`)** / `0.879` (`29/33`) | **`29/29` (`100%`)** |
| **Итого (`real_v5 + real_v6`)** | **`100`** | **`82.0%`** | **`0.750`** *(Substantial)* | **`94.0%` (`94/100`)** | **`0.866`** *(Almost Perfect)* | **`0.939` (`31/33`) / `0.886` (`31/35`)** | **`31/31` (`100%`)** |

*\*На `real_v5` бинарный κ = `0.648` при согласии `96%` — классический парадокс низкой распространённости (`EXACT_MATCH` всего `2–4` из `50`).*

**6 бинарных расхождений на 100 кейсов (подходят для быстрой ручной проверки человеком):**
- `real_v5`: `se_devops_14692` (`DeepSeek=EXACT`, `Gemini=OOD`), `se_stackoverflow_62629294` (`DeepSeek=EXACT`, `Gemini=PARTIAL`).
- `real_v6`: `se_stackoverflow_63367988`, `se_stackoverflow_66098769`, `se_stackoverflow_67328942`, `se_stackoverflow_75758115` — везде `Gemini=EXACT`, а `DeepSeek` консервативнее (`PARTIAL`/`OOD`).
  *(Разбор глазами: на **всех 4** расхождениях в `real_v6` именно `deepseek-v4.1-flash` оказался точнее — CNI plugin ≠ kubelet, Go client how-to ≠ ops incident, missing `synonyms.txt` ≠ shard rebalance, EBS CSI dynamic provisioner ≠ static PV binding; в `real_v5` `se_devops_14692` — концептуальный вопрос, где точнее `Gemini`, а `62629294` — пограничный.)*

## Stage 22 — Живой in-stack Docker-бенчмарк (`in_stack_v1`, `336/336`) и postmortem `rrf_score` skew в `v10 → v10.1`

### 1. Найденный и исправленный баг train/serve skew в opt-in `v10`

Стендовая проверка на `in_stack_v1` вскрыла скрытый баг в архивном `eval_jev_v10_showdown.py`:
- **`dense_res`** передавал `id = "nginx_504.md"`, а **`BM25`** — чанковые ID из ChromaDB (`"nginx_504.md::chunk_0"`).
- Из-за этого `_fuse_rankings()` **не склеивал** dense и BM25: `rrf_top1` застрял на **`0.016392` (`scale = 1.54e-05`, в 390× уже нормы)**, тогда как живой `RunbookRetriever` даёт **`sum_rrf ≈ 0.03278`**. В проде это раздувало z-score и давало **`p = 1.000`** на всё (спасал только замок `service_mismatch`).
- **`router_model.json` (`v7.1_prod`, default в git)** баг **не задел** (`mean = 0.029316`, `scale = 0.005871`).
- Переобучили **`v10.1` (`v10_lora_v1_clean_cal_hybrid_rrf@0.020`, `data/jev_models/router_model_v9_lora.json`, `113.6 KB`, `tau = 0.73 / 0.09`, `max_diff = 2.93e-08`)** на настоящем гибридном `sum_rrf` (`mean = 0.032320`, `std = 0.001422`):
  - **`Real240`:** `5/18, 0 FP` (`PR = 0.833`)
  - **`real_v6_test`:** `22/70, 1 FP` (`PR = 0.827`)
  - **`E2E69`:** `23/44` (`PR = 0.931`)
  - **`Adv152`:** `47/66, 0 FP` (`PR = 0.994`)
  - **`SO_608_clean`:** **`2/608 (0.33%, wrb=0)`** *(рядом **`SO_625_legacy`: `6/625 = 0.96%`**, снижено с `11/625 = 1.76%`!)*
- В `tests/test_jev_v4_semantic.py` добавлен постоянный тест-сторож `test_shipped_pair_models_have_hybrid_rrf_scale()` (`0.018 <= rrf_mean <= 0.034`, `rrf_scale >= 0.0005`).

### 2. Живой `in_stack_v1` бенчмарк (`incident_factory`, `24` сценария × `14` вариантов = `336/336`)

- **Сбор:** `scripts/run_instack_benchmark.py` → `data/external/in_stack_v1/in_stack_v1_episodes.jsonl` (`manifested = 336/336`, `rollback_ok = 336/336`, `11m57s`, живые HTTP-пробы, логи контейнеров, Prometheus-дельты, `config_drift` на `redis_misconf`, `ood_pg_lock_timeout`, `ood_pg_idle_in_tx`).
- **Жёсткий сплит без утечек:** `TRAIN = 144` (`/orders`, `raw`), `CAL = 48` (другие параметры), **`TEST = 144`** (`102` покрытых + `42` OOD без ранбука; `/billing`, другие роли/ключи/лимиты + сдвиг формата `raw / json / logfmt / truncated`).

**Результаты `scripts/eval_instack_benchmark.py` (with `preferred_service` promotion — как в `RunbookRetriever`, `top-1 = 92/102 = 90.2%`):**

| Режим | Recall (`102`) | Precision | `OOD Abstain` (`42`) | `WRB FP` | `tau` |
|---|---:|---:|---:|---:|---:|
| `strict_rule` | `47/102` (`46.1%`) | `100.0%` | `42/42` (`100.0%`) | `0` | — |
| `v10.1_cold` *(0 примеров со стека)* | `39/102` (`38.2%`) | **`100.0%`** | **`42/42` (`100.0%`)** | **`0`** | `0.73` |
| **`v10.1 + 1-shot (>= 0.90)`** | **`62/102` (`60.8%`)** | **`100.0%`** | **`42/42` (`100.0%`)** | **`0`** | `0.73` |
| **`v10.1 + 1-shot (>= 0.85)`** | **`74/102` (`72.5%`)** | **`100.0%`** | **`42/42` (`100.0%`)** | **`0`** | `0.73` |
| `v10.1 + 1-shot (>= 0.80)` | `85/102` (`83.3%`) | `97.7%` | `40/42` (`95.2%`) | `0` | `0.73` |
| `instack_retrain` *(text / + telemetry)* | `89/102` (`87.2%`) | `93.7%` | `42/42` (`100.0%`) | `6` | `0.35` |

- *(Без `preferred_service` promotion, `top-1 = 82/102`: `strict_rule 46/102`, `v10.1_cold 32/102`, `+1-shot 0.90 → 55/102`, `0.85 → 67/102`, `0.80 → 78/102`, `instack_retrain 81/102` при `98.8%` Prec и `1` `wrb`.)*
- **Калибровка `v10.1` на `in_stack` `TEST`:** медиана `cov p50 = 0.661` vs `ood p50 = 0.017` (**39× зазор**).
- **Главный вывод:** на одном реальном стеке `SRE-Jev + LoRA v1` уже с **1 `👍` на тип сбоя** (`>= 0.85`) даёт **`72.5%` Recall при `100.0%` Precision, `0` OOD FP и `0` чужих ранбуков** (против `46.1%` у правил), а при дообучении на 6 примерах упирается в потолок ретривера (`89/92` найденных `top-1`). *(Внимание: `tau=0.35` на малом `cal=48` дал `6` `wrb` ошибок между соседними PG/Redis-ранбуками — поэтому на проде держим жёсткий порог `tau_hi` и глобальный замок `SO_608_clean`.)*

## Stage 23 — `Symptom-Only` абляция, честная дуэль на Colab T4 (`Jina LoRA v2` vs `LoRA v3`) и `SRE-Jev v10.2`

### 1. Бесплатные отрицательные и положительные находки (CPU, без переобучения GPU)

- **Отклонён `JEV_EXEMPLAR_NORMALIZE_ENTITIES=true` (`<TS>/<IP>/<PATH>/<ID>/<NUM>`):** на `in_stack_v1` (`oracle + promo`, `1-shot >= 0.90`) плейсхолдеры выталкивают `Qwen3-Embedding-0.6B-LoRA-v1` из распределения и роняют Recall с `62/102 (60.8%)` до **`54/102 (52.9%, -7.9 pp)`** (`auto`: `-3.9 pp`). Дефолт зафиксирован на `false`; структурную нормализацию делает `IncidentFingerprint` + `VerificationProbeGate`.
- **Отклонён zero-shot `jina-reranker-v2-base-multilingual` (1.11 GB / 248 ms):** в серой зоне на `real_v6` дал `12.5–19.3%` sibling-FP (`t=0.50–0.60`), а поверх `v10_logit + z_col` получил вес `-0.020`.
- **Победитель без GPU — гибрид `Symptom-Only dense + Full-text BM25` (`fallbacks=0`, 100/100 ранбуков):** удаление `## Remediation` и bash-команд только из dense-индекса (при сохранении полного текста для BM25) расширило зазор `rv6 pos_med − SO_608_clean neg_p95` с `+0.1251` до **`+0.1584 (+0.0333, +26.6%)`** без потери `T1` (`r240=15/18`, `rv6=63/70`, `RU=15/21`).

### 2. Честная GPU-дуэль на `Tesla T4` (`train=1,491 <= 2018`, `cal=611`, `holdout=1,211`, `0` утечек)

Скрипты: `scripts/colab_t4_prepare_bundle.py`, `scripts/colab_t4_train_jina_s15_lora.py`, `scripts/colab_t4_train_lora_v3.py`. Все строки — `WRB = 0` на `Real240`, `real_v6` и `SO_608_clean`:

| Кандидат | Режим / порог | `r240` | `rv6` | Итого `/88` | `SO_608_clean` | Решение |
|---|---|---|---:|---:|---|---|
| **CPU базис `v10.2` (`LoRA v1`, 0 ms)** | `FAST_PATH` `tau=0.73` (`cal_fpr=0.02`) | `3/18` FP=`0/222` | **`28/70`** FP=`1/88` | **`31/88` (35.2%)** | **`1/608 (0.16%)`** | **Промоутирован** |
| **CPU базис `v10.2` + `z_col` (0 ms)** | `FAST_ASSIST` `g2>=0.65` | `7/18` FP=`1/222` | **`39/70`** FP=`8/88` | **`46/88` (52.3%)** | **`1/608 (0.16%)`** | **Промоутирован** |
| **Кандидат A `LoRA v3`** (`s12_v3`, 16 min T4) | `cal_fpr=0.02` `tau=0.64` | `3/18` FP=`0/222` | `27/70` FP=`3/88` | `30/88` (34.1%) | `0/608 (0.00%)` | **Отклонён** |
| Zero-Shot `jina-reranker-v2` (standalone) | `t=0.50` | `10/18` FP=`26/222` W=`1` | `59/70` FP=`33/88` W=`1` | — | `36/608 (5.92%)` | Отклонён |
| **Кандидат B v2 `Jina LoRA full36`** (8 min T4) | `t=0.30` (standalone) | `8/18` **FP=`0/222`** | **`51/70`** FP=`12/88` | **`59/88` (67.0%)** | **`6/608 (0.99%)`** | **Opt-in `FAST_ASSIST`** |
| **Кандидат B v2 `Jina LoRA full36`** | `t=0.50` (standalone) | `6/18` **FP=`0/222`** | **`47/70`** FP=`10/88` | **`53/88` (60.2%)** | **`2/608 (0.33%)`** | **Opt-in `FAST_ASSIST`** |
| **Кандидат B v2 `Jina LoRA full36`** | `t=0.65` (standalone) | `5/18` **FP=`0/222`** | **`42/70`** FP=`7/88` | **`47/88` (53.4%)** | **`1/608 (0.16%)`** | **Opt-in `FAST_ASSIST`** |

- **Почему отклонён `LoRA v3` (Кандидат A):** хотя `SO_608_clean neg_p95` снизился (`0.5675 → 0.5598`) и `rv6 neg_p95` упал (`0.7290 → 0.7096`, `-0.0194`), полезные `rv6 pos_med` тоже сжались (`0.7056 → 0.6931`), а **гибридный `RU T1` упал `15/21 → 13/21`** (`r240` `15/18 → 14/18`). Переобучать базовый энкодер дальше на постах StackOverflow смысла нет — узкое место в неоднозначности самих форумных постов.
- **Статус `Jina LoRA v2 full36` (Кандидат B):** обучен на `out_proj + fc1 + fc2 + classifier` (`2.36M`, `0.84%`, **`3.0×`** вес на `PARTIAL/UNCOVERED/HARD_SIBLING`). Снизил `SO_608_clean` FP на **`-94%`** (`36 → 2/608`), `r240` FP на **`-100%`** (`26 → 0/222`), `rv6` FP на **`-70%`** (`33 → 10/88`). Экспортирован в **opt-in** `jina_s15_lora_int8.onnx` (`817.9 MB`, `corr=0.97040`, `p50=463.9 ms` / `p95=762.4 ms` CPU Colab). В дефолт **НЕ** включён: строгий `FAST_PATH` не улучшил (`2–4/88` sibling-FP при `t=0.85–0.90`), а на `in_stack_v1 auto` дал `WRB=4` (`t=0.50`, `29/102`, `FP=0/42`) — допустим только как opt-in `FAST_ASSIST` под защитой `VerificationProbeGate`.

### 3. Итоговый оптимум и точка остановки на StackOverflow

`data/jev_models/router_model_v9_lora.json` обновлён до **`v10_2_lora_v1_sym_dense_full_bm25_zcol@0.020`** (`meta_s12_fq`, свёрнутый алгебраически точно в один `3084d` вектор, плюс `cal`-only `runbook_bg_stats` с `__global__` fallback и `zcol_gate`). Дальнейший рост выше 67% возможен не за счёт очередной LoRA на StackOverflow, а за счёт **живых логов своего стека** через `JEV_SHADOW_MODE=true` + 1-shot `ExemplarMemory` + `VerificationProbeGate`.
