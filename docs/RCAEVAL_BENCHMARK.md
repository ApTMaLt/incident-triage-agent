# RCAEval Benchmark Report (RE1-OB, 25 real cases)

**Source:** public `phamquiluan/RCAEval` benchmark (GitHub: https://github.com/phamquiluan/RCAEval, HuggingFace dataset: https://huggingface.co/datasets/phamquiluan/RCAEval).
**License:** MIT (repository `LICENSE` and HuggingFace dataset card).
**Slice:** `RE1-OB` (Online Boutique), `repetition == 1`, `n=25` real cases = 5 root-cause services × 5 fault types (`cpu`, `mem`, `delay`, `loss`, `disk`), one repetition per service/fault pair.
**Raw data:** downloaded to `data/external/rcaeval/` (gitignored; not committed).
**Localizer:** `src/agent/telemetry_localizer.py` unchanged; zero new runbooks; zero threshold tuning.

## Reproducing

```bash
pip install pandas pyarrow  # optional evaluation dependencies
PYTHONPATH=/tmp/opencode/pylibs:. python3 scripts/eval_rcaeval.py
```

The script downloads `cases.parquet` and the 25 selected `metrics.parquet` / `inject_time.txt` files from HuggingFace into `data/external/rcaeval/` if they are missing, then writes this report and `data/incident_factory/rcaeval_results.json`.

## Adapter mapping (`telemetry_delta`)

- Split each case at `inject_time`: `before` = `time < inject_time`, `during` = `time >= inject_time`.
- `{service}_latency` (cpu/mem cases) -> `dep_avg_latency_ms` (mean during, converted seconds -> ms).
- `{service}_latency-90` (delay/loss/disk cases) -> `dep_p99_latency_ms` (tail-latency proxy, mean during, ms).
- `{service}_latency-50` (delay/loss/disk cases) -> `dep_avg_latency_ms` (median proxy, mean during, ms).
- `{service}_error` -> positive mean delta (`during - before`) -> `dep_errors_delta`.
- Before-incident mean latency -> `baseline_latency_ms`; `app_up = 1.0`.
- Pseudo-entities `PassthroughCluster`, `frontend-external`, `main` are excluded from the candidate set.
- The localizer returns a single service, so its Top-3 is honestly reported as `N/A`.

## Overall Results

| Method | Top-1 | Top-1 Wilson 95% CI | Top-3 | Top-3 Wilson 95% CI |
|---|---:|---:|---:|---:|
| Our localizer (`localize_from_telemetry`) | 1/25 (0.040) | [0.007, 0.195] | N/A (single prediction) | N/A |
| Constant (most frequent service) | 5/25 (0.200) | [0.089, 0.391] | 15/25 (0.600) | [0.407, 0.766] |
| Max z-score per metric (graphless) | 19/25 (0.760) | [0.566, 0.885] | 22/25 (0.880) | [0.700, 0.958] |
| Max relative spike per metric (graphless) | 16/25 (0.640) | [0.445, 0.798] | 21/25 (0.840) | [0.653, 0.936] |

## Results by Fault Type (Top-1)

| Fault | n | Localizer | Constant | Max z-score | Max relative spike |
|---|---:|---:|---:|---:|---:|
| `cpu` | 5 | 0/5 (0.000) | 1/5 (0.200) | 4/5 (0.800) | 3/5 (0.600) |
| `mem` | 5 | 0/5 (0.000) | 1/5 (0.200) | 4/5 (0.800) | 4/5 (0.800) |
| `delay` | 5 | 1/5 (0.200) | 1/5 (0.200) | 5/5 (1.000) | 5/5 (1.000) |
| `loss` | 5 | 0/5 (0.000) | 1/5 (0.200) | 3/5 (0.600) | 2/5 (0.400) |
| `disk` | 5 | 0/5 (0.000) | 1/5 (0.200) | 3/5 (0.600) | 2/5 (0.400) |

## Results by Fault Type (Top-3, baselines only)

| Fault | n | Constant | Max z-score | Max relative spike |
|---|---:|---:|---:|---:|
| `cpu` | 5 | 3/5 (0.600) | 4/5 (0.800) | 4/5 (0.800) |
| `mem` | 5 | 3/5 (0.600) | 5/5 (1.000) | 5/5 (1.000) |
| `delay` | 5 | 3/5 (0.600) | 5/5 (1.000) | 5/5 (1.000) |
| `loss` | 5 | 3/5 (0.600) | 4/5 (0.800) | 2/5 (0.400) |
| `disk` | 5 | 3/5 (0.600) | 4/5 (0.800) | 5/5 (1.000) |

## Per-Case Results

| Case | Fault | GT root cause | Localizer prediction | Localizer reason | Z-score Top-3 | Z-score Top-3 hit |
|---|---|---|---|---|---|---|
| `re1ob_adservice_cpu_1` | `cpu` | `adservice` | `None` | `healthy_telemetry` | `adservice, emailservice, recommendationservice` | `True` |
| `re1ob_cartservice_cpu_1` | `cpu` | `cartservice` | `None` | `healthy_telemetry` | `cartservice, emailservice, paymentservice` | `True` |
| `re1ob_checkoutservice_cpu_1` | `cpu` | `checkoutservice` | `None` | `healthy_telemetry` | `checkoutservice, productcatalogservice, recommendationservice` | `True` |
| `re1ob_currencyservice_cpu_1` | `cpu` | `currencyservice` | `frontend` | `dep_errors_delta` | `frontend, adservice, productcatalogservice` | `False` |
| `re1ob_productcatalogservice_cpu_1` | `cpu` | `productcatalogservice` | `None` | `healthy_telemetry` | `productcatalogservice, cartservice, adservice` | `True` |
| `re1ob_adservice_delay_1` | `delay` | `adservice` | `None` | `healthy_telemetry` | `adservice, recommendationservice, checkoutservice` | `True` |
| `re1ob_cartservice_delay_1` | `delay` | `cartservice` | `None` | `healthy_telemetry` | `cartservice, checkoutservice, frontend` | `True` |
| `re1ob_checkoutservice_delay_1` | `delay` | `checkoutservice` | `checkoutservice` | `dep_p99_latency_spike` | `checkoutservice, cartservice, recommendationservice` | `True` |
| `re1ob_currencyservice_delay_1` | `delay` | `currencyservice` | `checkoutservice` | `dep_p99_latency_spike` | `currencyservice, checkoutservice, frontend` | `True` |
| `re1ob_productcatalogservice_delay_1` | `delay` | `productcatalogservice` | `frontend` | `dep_p99_latency_spike` | `productcatalogservice, recommendationservice, frontend` | `True` |
| `re1ob_adservice_disk_1` | `disk` | `adservice` | `None` | `healthy_telemetry` | `adservice, cartservice, productcatalogservice` | `True` |
| `re1ob_cartservice_disk_1` | `disk` | `cartservice` | `None` | `healthy_telemetry` | `cartservice, paymentservice, checkoutservice` | `True` |
| `re1ob_checkoutservice_disk_1` | `disk` | `checkoutservice` | `None` | `healthy_telemetry` | `checkoutservice, redis, paymentservice` | `True` |
| `re1ob_currencyservice_disk_1` | `disk` | `currencyservice` | `adservice` | `dep_errors_delta` | `adservice, currencyservice, checkoutservice` | `True` |
| `re1ob_productcatalogservice_disk_1` | `disk` | `productcatalogservice` | `None` | `healthy_telemetry` | `cartservice, checkoutservice, redis` | `False` |
| `re1ob_adservice_loss_1` | `loss` | `adservice` | `None` | `healthy_telemetry` | `adservice, checkoutservice, recommendationservice` | `True` |
| `re1ob_cartservice_loss_1` | `loss` | `cartservice` | `None` | `healthy_telemetry` | `cartservice, checkoutservice, frontend` | `True` |
| `re1ob_checkoutservice_loss_1` | `loss` | `checkoutservice` | `None` | `healthy_telemetry` | `paymentservice, recommendationservice, cartservice` | `False` |
| `re1ob_currencyservice_loss_1` | `loss` | `currencyservice` | `None` | `healthy_telemetry` | `currencyservice, frontend, checkoutservice` | `True` |
| `re1ob_productcatalogservice_loss_1` | `loss` | `productcatalogservice` | `None` | `healthy_telemetry` | `cartservice, productcatalogservice, frontend` | `True` |
| `re1ob_adservice_mem_1` | `mem` | `adservice` | `None` | `healthy_telemetry` | `adservice, productcatalogservice, shippingservice` | `True` |
| `re1ob_cartservice_mem_1` | `mem` | `cartservice` | `None` | `healthy_telemetry` | `cartservice, emailservice, recommendationservice` | `True` |
| `re1ob_checkoutservice_mem_1` | `mem` | `checkoutservice` | `None` | `healthy_telemetry` | `shippingservice, checkoutservice, adservice` | `True` |
| `re1ob_currencyservice_mem_1` | `mem` | `currencyservice` | `frontend` | `dep_latency_spike` | `currencyservice, checkoutservice, adservice` | `True` |
| `re1ob_productcatalogservice_mem_1` | `mem` | `productcatalogservice` | `frontend` | `dep_latency_spike` | `productcatalogservice, emailservice, recommendationservice` | `True` |

## Honest Conclusions

- Our RED/USE localizer gets **1/25 (0.040) Top-1** (Wilson 95% CI `[0.007, 0.195]`) on this external slice. The constant most-frequent baseline gets 5/25 (0.200) (equal to the uniform-random expectation on this balanced 5-service slice), and the graphless max z-score baseline gets **19/25 (0.760) Top-1** / **22/25 (0.880) Top-3**.
- This is an honest negative result: the localizer was built for RED/USE dependency deltas (`dep_errors_delta`, `dep_avg_latency_ms`, `dep_p99_latency_ms`, `dep_inflight`, `app_up`, `probe_status`), not for general per-service metric anomaly detection. RCAEval RE1-OB includes CPU/memory/disk faults that have no dedicated field in `telemetry_delta`, and service-level latency is dominated by the entry service `frontend`; the localizer picks the largest absolute latency/error rather than the largest per-metric anomaly.
- The z-score baseline uses all raw metric columns (CPU, memory, latency, errors, load) and therefore wins on this benchmark. No localizer logic, thresholds, or runbooks were changed to improve the score.
- Limitations: `n=25`, one system (Online Boutique), one repetition per service/fault pair, metric-only RE1-OB slice, and a fixed adapter mapping. Wilson 95% intervals are wide, especially per fault type (`n=5`). Results are not directly comparable to the RCAEval paper's baselines, which use their own preprocessing and metric selection.

## Constant Baseline Detail

Most frequent service in the slice: `adservice` (tie-break alphabetical); constant Top-3: `adservice, cartservice, checkoutservice`.

## Post-Generalization Validation (`compute_metric_zscores`, 3-sigma rule, zero dataset hardcoding)

After adding the dataset-agnostic `compute_metric_zscores()` scorer (`mean_during - mean_before` with relative variance floor `max(std_b, abs(mean_b) * 1e-3, 1e-6)` and textbook `min_zscore=3.0`) to `src/agent/telemetry_localizer.py`, we kept `RE1-OB` strictly as a **regression check** and evaluated **two completely unseen `RCAEval` microservice systems** (`RE1-SS` SockShop and `RE1-TT` TrainTicket, zero new runbooks, zero threshold tuning):

| Dataset | Role | `n` | Old Localizer `Top-1` | **New Localizer `Top-1`** | **New Localizer `Top-3`** | `max z-score` baseline (`T1 / T3`) | `constant` (`T1`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`RE1-OB`** (Online Boutique) | *Regression (`before → after`)* | `25` | `1/25 (0.040)` | **`20/25 (0.800)`** | **`24/25 (0.960)`** | `19/25 (0.760) / 22/25 (0.880)` | `5/25 (0.200)` |
| **`RE1-SS`** (SockShop) | **Unseen generalization** | `25` | — | **`22/25 (0.880)`** | **`25/25 (1.000)`** | `21/25 (0.840) / 25/25 (1.000)` | `5/25 (0.200)` |
| **`RE1-TT`** (TrainTicket) | **Unseen generalization** | `25` | — | **`12/25 (0.480)`** | **`22/25 (0.880)`** | `10/25 (0.400) / 19/25 (0.760)` | `5/25 (0.200)` |
| **Combined (3 systems)** | *`50/75` unseen* | **`75`** | — | **`54/75 (0.720)`** | **`71/75 (0.947)`** | `50/75 (0.667) / 66/75 (0.880)` | `15/75 (0.200)` |

**Reproduce:** `python -m scripts.eval_rcaeval --dataset RE1-OB --no-write-report` (and `--dataset RE1-SS`, `--dataset RE1-TT`). Machine outputs saved to `data/incident_factory/rcaeval_results.json`, `rcaeval_re1-ss_results.json`, and `rcaeval_re1-tt_results.json`.

**Honest limitations:** `RE1-TT` (TrainTicket) is harder at Top-1 (`12/25 = 48.0%`, though `22/25 = 88.0%` at Top-3) because dense call graphs propagate spikes across multiple services; graph/causal-discovery methods could further improve Top-1 beyond pure per-metric z-score.

## Log-Dampened Multi-Metric Aggregation (`sum(log1p(z))`, `n=165` across RE1 + unseen RE2)

Failure analysis on `RE1-TT` showed that pure `max(z)` was dominated by single near-constant counter blips (`std_b == 0` hitting the `1e-6` floor, e.g. `error: 0 → 0.002` producing `z > 2000`). Replacing `max(z)` with textbook log-dampened evidence accumulation **`sum(log1p(z))`** over all anomalous metrics (`z >= 3.0`) — zero new thresholds, zero service/dataset rules — improved **6 out of 6 suites**, including the **90 completely unseen `RE2` multi-modal cases**:

| Dataset | Role | `n` | Prev Localizer (`max z`, `T1 / T3`) | **New Localizer (`log1p sum`, `T1 / T3`)** | Top-1 Wilson 95% CI | `max z-score` baseline (`T1 / T3`) | `rel spike` (`T1 / T3`) | `constant` (`T1`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`RE1-OB`** | Regression | `25` | `20/25 (0.800) / 24/25 (0.960)` | **`21/25 (0.840) / 25/25 (1.000)`** | `[0.653, 0.936]` | `19/25 (0.760) / 22/25 (0.880)` | `16/25 / 21/25` | `5/25 (0.200)` |
| **`RE1-SS`** | Regression | `25` | `22/25 (0.880) / 25/25 (1.000)` | **`24/25 (0.960) / 25/25 (1.000)`** | `[0.805, 0.993]` | `21/25 (0.840) / 25/25 (1.000)` | `23/25 / 24/25` | `5/25 (0.200)` |
| **`RE1-TT`** | Regression | `25` | `12/25 (0.480) / 22/25 (0.880)` | **`18/25 (0.720) / 23/25 (0.920)`** | `[0.524, 0.857]` | `10/25 (0.400) / 19/25 (0.760)` | `8/25 / 10/25` | `5/25 (0.200)` |
| **`RE1` subtotal** | *`75` real cases* | **`75`** | `54/75 (0.720) / 71/75 (0.947)` | **`63/75 (0.840) / 73/75 (0.973)`** | `[0.741, 0.906]` | `50/75 (0.667) / 66/75 (0.880)` | `47/75 / 55/75` | `15/75 (0.200)` |
| **`RE2-OB`** | **Strictly unseen** | `30` | — | **`25/30 (0.833) / 30/30 (1.000)`** | `[0.664, 0.927]` | `24/30 (0.800) / 29/30 (0.967)` | `23/30 / 28/30` | `6/30 (0.200)` |
| **`RE2-SS`** | **Strictly unseen** | `30` | — | **`23/30 (0.767) / 28/30 (0.933)`** | `[0.591, 0.882]` | `20/30 (0.667) / 27/30 (0.900)` | `23/30 / 29/30` | `6/30 (0.200)` |
| **`RE2-TT`** | **Strictly unseen** | `30` | — | **`16/30 (0.533) / 23/30 (0.767)`** | `[0.361, 0.698]` | `9/30 (0.300) / 14/30 (0.467)` | `6/30 / 14/30` | `6/30 (0.200)` |
| **`RE2` subtotal** | **Unseen (`90`)** | **`90`** | — | **`64/90 (0.711) / 81/90 (0.900)`** | `[0.610, 0.795]` | `53/90 (0.589) / 70/90 (0.778)` | `52/90 / 71/90` | `18/90 (0.200)` |
| **Combined (6 suites)** | **`n=165`** | **`165`** | — | **`127/165 (0.770) / 154/165 (0.933)`** | `[0.700, 0.827]` | `103/165 (0.624) / 136/165 (0.824)` | `99/165 / 126/165` | `33/165 (0.200)` |

- **Note on onset heuristic:** pure earliest `3σ` crossing was also tested on `RE1` in exploratory analysis and **performed worse** (`18/25` OB, `15/25` SS, `9/25` TT) due to scrape jitter across independent metrics, so it was rejected rather than added.
- **Honest limitations:** `RE2-TT` (TrainTicket with socket faults) remains the hardest slice (`16/30 = 53.3%` Top-1, `23/30 = 76.7%` Top-3), still `+23.3 pp` T1 / `+30.0 pp` T3 above `max z-score` (`30.0% / 46.7%`). Further gains on dense call graphs likely require multimodal traces/logs (available in `RE2`).
- **Reproduce:** `python -m scripts.eval_rcaeval --dataset RE2-OB --no-write-report` (and `RE1-OB`, `RE1-SS`, `RE1-TT`, `RE2-SS`, `RE2-TT`). Outputs: `data/incident_factory/rcaeval_results.json`, `rcaeval_re1-ss_results.json`, `rcaeval_re1-tt_results.json`, `rcaeval_re2-ob_results.json`, `rcaeval_re2-ss_results.json`, `rcaeval_re2-tt_results.json`.

## Multimodal Trace Self-Time & Call-Graph Causal Layer (`RE2` `rep=1` dev vs strictly unseen `rep=2`, `n=150`)

Adding the optional pure-stdlib `src/agent/trace_localizer.py` layer (exclusive span **self-time** + directed `caller → callee` downstream-explained discounting, `caller_discount=0.5`, reusing the exact same `3σ` `sum(log1p(z))` rule with zero service/dataset hardcoding) was run **once with zero tuning** on `rep=1` (dev, `n=60`), then **frozen untouched** and evaluated on strictly unseen `rep=2` (`n=90`, including trace-less `RE2-SS` fallback check):

| Suite | Role | `n` | `max z-score` (`T1 / T3`) | Metrics `log1p sum` (`T1 / T3`) | **Metrics + Traces (`T1 / T3`)** | Top-1 Wilson 95% CI | Δ vs Metrics `T1` |
|---|---|---:|---:|---:|---:|---:|---:|
| `RE2-OB rep=1` | dev | `30` | `24/30 (0.800) / 29/30 (0.967)` | `25/30 (0.833) / 30/30 (1.000)` | **`28/30 (0.933) / 30/30 (1.000)`** | `[0.787, 0.982]` | **`+10.0 pp`** |
| `RE2-TT rep=1` | dev | `30` | `9/30 (0.300) / 14/30 (0.467)` | `16/30 (0.533) / 23/30 (0.767)` | **`21/30 (0.700) / 24/30 (0.800)`** | `[0.521, 0.833]` | **`+16.7 pp`** |
| **`rep=1` subtotal** | *dev* | **`60`** | `33/60 (0.550) / 43/60 (0.717)` | `41/60 (0.683) / 53/60 (0.883)` | **`49/60 (0.817) / 54/60 (0.900)`** | `[0.701, 0.894]` | **`+13.3 pp`** |
| **`RE2-OB rep=2`** | **UNSEEN** | `30` | `23/30 (0.767) / 29/30 (0.967)` | `27/30 (0.900) / 30/30 (1.000)` | **`28/30 (0.933) / 30/30 (1.000)`** | `[0.787, 0.982]` | **`+3.3 pp`** |
| **`RE2-TT rep=2`** | **UNSEEN** | `30` | `15/30 (0.500) / 20/30 (0.667)` | `18/30 (0.600) / 25/30 (0.833)` | **`22/30 (0.733) / 26/30 (0.867)`** | `[0.556, 0.858]` | **`+13.3 pp`** |
| **`RE2-SS rep=2`** | **UNSEEN fallback** *(no traces)* | `30` | `26/30 (0.867) / 30/30 (1.000)` | `29/30 (0.967) / 30/30 (1.000)` | **`29/30 (0.967) / 30/30 (1.000)`** | `[0.833, 0.994]` | `0.0 pp` |
| **`rep=2` trace subtotal** | **UNSEEN** | **`60`** | `38/60 (0.633) / 49/60 (0.817)` | `45/60 (0.750) / 55/60 (0.917)` | **`50/60 (0.833) / 56/60 (0.933)`** | `[0.720, 0.907]` | **`+8.3 pp`** |
| **`rep=2` all 3 systems** | **UNSEEN** | **`90`** | `64/90 (0.711) / 79/90 (0.878)` | `74/90 (0.822) / 85/90 (0.944)` | **`79/90 (0.878) / 86/90 (0.956)`** | `[0.794, 0.930]` | **`+5.6 pp`** |
| **Pooled `OB+TT` (`rep=1+2`)** | **`n=120`** | **`120`** | `71/120 (0.592) / 92/120 (0.767)` | `86/120 (0.717) / 108/120 (0.900)` | **`99/120 (0.825) / 110/120 (0.917)`** | `[0.747, 0.883]` | **`+10.8 pp`** |

- **Verdict: KEEP.** On both `RE2-OB` and `RE2-TT`, adding optional distributed-trace self-time and call-graph discounting consistently beats metrics-only across **both** `rep=1` (dev) and strictly unseen `rep=2` (`+13.3 pp` to `+16.7 pp` Top-1 on TrainTicket!), while trace-less `RE2-SS` gracefully falls back to metrics-only (`29/30 = 96.7% T1 / 30/30 = 100.0% T3`).
- **Schema notes verified on real `traces.parquet`:** identical 11-column schema (`time`, `traceID`, `spanID`, `serviceName`, `methodName`, `operationName`, `parentSpanID`, `startTimeMillis`, `startTime` µs, `duration` µs, `statusCode`); `statusCode` is `<NA>` on `RE2-TT`, so self-time is the primary universal signal.
- **Reproduce:** `python -m scripts.eval_rcaeval --dataset RE2-TT --repetition 2 --with-traces --drop-traces-after --no-write-report` (raw `traces.parquet` stay in gitignored `data/external/rcaeval/`).

## Out-of-Distribution Application-Bug Test (`RCAEval RE3`, `rep=1`, `n=27`, frozen code)

Unlike `RE1`/`RE2` (resource/network fault injections), `RE3` injects **application code bugs (`f1`..`f5`)** and provides `logs.parquet` across all 3 systems. Running our **completely frozen, untouched** Wave 1 + Wave 2 localizer (no tuning, no new rules, no log parser changes) gives an honest out-of-distribution check:

| Suite | `n` | `max z-score` (`T1 / T3`) | Metrics `log1p sum` (`T1 / T3`) | Metrics + Traces (`T1 / T3`) | `constant` (`T1`) |
|---|---:|---:|---:|---:|---:|
| **`RE3-OB`** (`f1`..`f5`) | `10` | `7/10 / 10/10` | **`9/10 (0.900) / 10/10 (1.000)`** | `7/10 (0.700) / 9/10 (0.900)` | `5/10 (0.500)` |
| **`RE3-SS`** (no traces) | `9` | `4/9 / 8/9` | `3/9 (0.333) / 5/9 (0.556)` | — *(no traces)* | `3/9 (0.333)` |
| **`RE3-TT`** (`f1`..`f4`) | `8` | `1/8 / 6/8` | `1/8 (0.125) / 6/8 (0.750)` | **`3/8 (0.375) / 7/8 (0.875)`** | `4/8 (0.500)` |

- **Honest limitations:** `RE3` `rep=1` sample sizes are tiny (`n=8..10`, only 2 root services in `RE3-TT`, so `constant=4/8`). On `RE3-OB`, traces dropped `T1` from `9/10` to `7/10`, while on `RE3-TT` traces lifted `T1` from `1/8` to `3/8` and `T3` from `6/8` to `7/8`. On `RE3-SS` (`3/9 T1`) and `RE3-TT` (`3/8 T1`), code bugs manifest primarily as application exceptions inside `logs.parquet` (evaluated below in Wave 4).

---

## Wave 4: Optional 3rd Modality — Structured Log Anomalies (`logs.parquet`)

Implemented pure-stdlib `src/agent/log_localizer.py` (`error_rate_series` + `novel_template_series`, `3σ` `sum(log1p(z))`, cycle-safe `caller_discount=0.5` via `trace_graph`) wired optionally into `localize_from_telemetry(service_log_anomalies=...)` with zero behavioral change when absent/empty. `scripts/eval_rcaeval.py` supports `--with-logs` / `--log-mode {both,error,novel}` / `--drop-logs-after` and never reads `RE3-SS/root_cause.txt`.

### 1. Dev Ablation — `RE3 rep=1` (`n=27`, code frozen before `rep >= 2`)

| Suite | `n` | `metrics` | `metrics+traces` | `metrics+logs (error)` | `metrics+logs (novel)` | `metrics+logs (both)` | `metrics+traces+logs (error)` | `metrics+traces+logs (novel)` | `metrics+traces+logs (both)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`RE3-OB`** | 10 | `9/10` (`10/10` T3) | `7/10` (`9/10` T3) | `7/10` (`9/10` T3) | `9/10` (`10/10` T3) | `8/10` (`9/10` T3) | `5/10` (`9/10` T3) | `8/10` (`10/10` T3) | `8/10` (`10/10` T3) |
| **`RE3-SS`** *(no traces)* | 9 | `3/9` (`5/9` T3) | — | `3/9` (`5/9` T3) | `3/9` (`4/9` T3) | `3/9` (`4/9` T3) | — | — | — |
| **`RE3-TT`** | 8 | `1/8` (`6/8` T3) | `3/8` (`7/8` T3) | `2/8` (`6/8` T3) | `3/8` (`7/8` T3) | `3/8` (`6/8` T3) | `6/8` (`7/8` T3) | **`8/8 (1.000)`** (`8/8` T3) | `7/8` (`8/8` T3) |
| **Pooled `rep=1`** | **27** | `13/27 (0.481)` | `13/27 (0.481)` | `12/27 (0.444)` | `15/27 (0.556)` | `14/27 (0.519)` | `14/27 (0.519)` | **`19/27 (0.704)`** | `18/27 (0.667)` |

*Note on `RE3 rep=1`:* `error_rate_series` dropped `RE3-OB` due to `frontend` proxy error amplification (`7/10 → 5/10` with traces), whereas `novel_template_series` lifted `RE3-TT` to `8/8 (100%)`. Code was frozen **untouched** (keeping both `both` and `novel` modes available via `--log-mode`) before evaluating `rep >= 2`.

### 2. Frozen Unseen Evaluation — `RE3 rep=2+3` (`n=54`, zero tuning)

| Suite | `n` | `metrics` | `metrics+traces` | `metrics+logs (novel)` | `metrics+traces+logs (novel)` | `metrics+traces+logs (both)` | `max z-score` | `constant` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`RE3-OB` rep=2+3** | 20 | `15/20 (0.750)` `[0.531, 0.888]` | `14/20 (0.700)` `[0.481, 0.855]` | `15/20 (0.750)` *(T3 20/20)* | `16/20 (0.800)` `[0.584, 0.919]` *(T3 20/20)* | **`18/20 (0.900)`** `[0.699, 0.972]` *(T3 19/20)* | `15/20 (0.750)` | `10/20 (0.500)` |
| **`RE3-SS` rep=2+3** *(no traces)* | 18 | `6/18 (0.333)` `[0.163, 0.563]` | — | `6/18 (0.333)` *(T3 10/18)* | — | **`7/18 (0.389)`** *(logs-only `both`, rep2 `4/9`, rep3 `3/9`)* | `8/18 (0.444)` | `6/18 (0.333)` |
| **`RE3-TT` rep=2+3** | 16 | `1/16 (0.062)` `[0.011, 0.283]` | `5/16 (0.312)` `[0.142, 0.556]` | `6/16 (0.375)` *(T3 12/16)* | **`16/16 (1.000)`** `[0.806, 1.000]` *(T3 16/16)* | **`14/16 (0.875)`** `[0.640, 0.965]` *(T3 16/16)* | `1/16 (0.062)` | `8/16 (0.500)` |
| **Pooled unseen `rep=2+3`** | **54** | **`22/54 (0.407)`** `[0.287, 0.540]` *(T3 40/54)* | **`25/54 (0.463)`** `[0.337, 0.594]` *(T3 40/54)* | **`27/54 (0.500)`** `[0.371, 0.629]` *(T3 42/54)* | **`38/54 (0.704)`** `[0.572, 0.809]` *(T3 46/54)* | **`39/54 (0.722)`** `[0.591, 0.824]` *(T3 45/54)* | `24/54 (0.444)` | `24/54 (0.444)` |

*Key discipline lesson:* On dev `rep=1`, `error_rate_series` looked harmful; on **unseen `rep=2+3`**, keeping both signals (`both`) actually scored **`39/54 (72.2%)`** vs `38/54 (70.4%)` for `novel`-only (and across all 3 reps pooled `n=81`, both tie at **`57/81 = 70.4%`**). Non-overlapping Wilson 95% CIs vs `metrics` (`[0.287, 0.540]` vs `[0.591, 0.824]`) confirm a real out-of-distribution jump on code bugs.

### 3. Resource-Fault Regression Check — `RE2-OB rep=1` (`n=30`)

| Configuration | Top-1 | Wilson 95% CI | Top-3 | Wilson 95% CI |
|---|---:|---:|---:|---:|
| `metrics+traces` *(Wave 2 baseline)* | **`28/30 (0.933)`** | `[0.787, 0.982]` | **`30/30 (1.000)`** | `[0.886, 1.000]` |
| `metrics+traces+logs (both)` | `18/30 (0.600)` | `[0.423, 0.754]` | `29/30 (0.967)` | `[0.833, 0.994]` |
| `metrics+traces+logs (novel)` | `19/30 (0.633)` | `[0.455, 0.781]` | `29/30 (0.967)` | `[0.833, 0.994]` |
| `metrics+logs (novel)` *(no traces)* | `17/30 (0.567)` | `[0.392, 0.726]` | `30/30 (1.000)` | `[0.886, 1.000]` |

Breakdown of `RE2-OB` regressions (`metrics+traces` `28/30` → `metrics+traces+logs (both)` `18/30`):
- Affected **every** resource/network fault type: `cpu 5→3`, `delay 4→3`, `disk 5→3`, `loss 4→2`, `mem 5→4`, `socket 5→3`.
- All 10 flipped predictions went to **two noisy services**: `paymentservice` (`8/10`, a leaf service untouched by `trace_graph` caller discounting) and `frontend` (`2/10`). Unbounded `log1p(z)` from near-zero-variance background logs overwhelmed clean metric+trace anomalies.

### 4. Honest Verdict: **KEEP OPT-IN (`--with-logs`), NOT ON BY DEFAULT**

- **Where logs shine:** Application **code bugs** (`RE3 rep=2+3` unseen: **`25/54 = 46.3%` → `39/54 = 72.2%`**, `RE3-TT` **`1/16 → 14/16` (`16/16` novel)**, `RE3-OB` **`14/20 → 18/20`**).
- **Where equal-weight additive logs hurt:** **Infrastructure/resource faults** (`RE2-OB rep=1`: **`28/30 = 93.3%` → `18/30 = 60.0%`**, `−33.3 pp`).
- **Decision:** Keep `src/agent/log_localizer.py` and `--with-logs` **opt-in**. Callers with `service_log_anomalies` absent/empty get 100% unchanged Wave 2 (`metrics+traces`) behavior (`93.3%` on `RE2-OB`, `82.5%` pooled `RE2-OB+TT`).
- **Clean next hypothesis (future Wave 5):** Confidence-gated / tie-breaker log fusion (only engage log scores when metric+trace confidence margin is low, or cap/normalize per-modality z-scores) and verify simultaneously on **both** `RE2-OB` and `RE3 rep=2+3`!

---

## Wave 5: Generic Tokenizer Fix & Calibrated Discrete Log-Count Scoring (`poisson_wald`)

Read-only inspection of `re2ob_currencyservice_cpu_1/logs.parquet` uncovered two **purely generic** root causes behind Wave 4's `RE2-OB` regression (`28/30 → 18/30`):
1. **Tokenizer ordering & embedded-number bug in `normalize_log_template()`:** `_HEX_RE` ran before `_NUM_RE` and matched 8+ digit pure decimals (`820000000` → `<hex>`), while currency/unit-attached numbers (`USD247.82`, `EUR207.74`) escaped `\b\d+\b`, inflating healthy baseline traffic into `323` unique templates and `224` false novel lines on `paymentservice`. Fixed generically by running mixed-hex matching (`0x...` or containing both letter & digit) and masking `\d+(?:\.\d+)?` everywhere (zero service-specific rules).
2. **Zero-baseline `1e-6` blowup in `_window_positive_z()`:** On discrete integer log counts with zero baseline (`std_b = 0`), dividing by `1e-6` turned `1` stray line over `901 s` into `z ≈ 1100` (`log1p ≈ 7.0`) and `0.31 lines/s` into `12.647`, overwhelming real `metric = 11.592` resource anomalies. Fixed via two-sample **Poisson-Wald** excess count scoring `(d_sum - expected) / sqrt(d_sum + expected + 1.0)`.

### 1. Dev Ablation — `RE2-OB rep=1` (`n=30`) + `RE3 rep=1` (`n=27`) (fixed tokenizer, frozen before unseen `RE2 rep=2`)

| Configuration | `RE2-OB rep=1` (`30`) | `RE3-OB` (`10`) | `RE3-SS` (`9`) | `RE3-TT` (`8`) | `RE3 rep=1` (`27`) |
|---|---:|---:|---:|---:|---:|
| `metrics+traces` *(Wave 2)* | `28/30` (`T3=30`) | `7/10` (`T3=9`) | `3/9` (`T3=5`) | `3/8` (`T3=7`) | `13/27 (0.481)` |
| Wave 4 *(old tok, `legacy+add both`)* | `18/30` (`T3=29`) | `8/10` (`T3=10`) | `3/9` (`T3=4`) | `7/8` (`T3=8`) | `18/27 (0.667)` |
| **`poisson_wald + additive (novel)`** *(primary)* | **`28/30` (`T3=30`)** | **`9/10` (`T3=9`)** | **`4/9` (`T3=9`)** | `4/8` (`T3=7`) | **`17/27 (0.630)`** |
| `legacy + confidence_gated (novel)` | `27/30` (`T3=30`) | `9/10` (`T3=10`) | `4/9` (`T3=8`) | `6/8` (`T3=8`) | `19/27 (0.704)` |
| `legacy + additive (novel)` | `26/30` (`T3=30`) | `9/10` (`T3=10`) | `4/9` (`T3=9`) | `8/8` (`T3=8`) | `21/27 (0.778)` |
| `unit_floor + additive (both)` | `28/30` (`T3=30`) | `7/10` (`T3=9`) | `3/9` (`T3=5`) | `3/8` (`T3=7`) | `13/27 (0.481)` |

### 2. Frozen Dual-Suite Holdout Gate — fresh unseen `RE2-OB rep=2` (`n=30`), `RE2-TT rep=2` (`n=30`), + `RE3 rep=2+3` regression check (`n=54`)

| Configuration | `RE2-OB rep=2` *(fresh)* | `RE2-TT rep=2` *(fresh)* | `RE3-OB rep=2+3` | `RE3-SS rep=2+3` | `RE3-TT rep=2+3` | `RE3 pooled` (`54`) | All `114` pooled |
|---|---:|---:|---:|---:|---:|---:|---:|
| `metrics+traces` *(Wave 2)* | **`28/30 (0.933)`** `T3=30` | `22/30 (0.733)` `T3=26` | `14/20 (0.700)` `T3=17` | `6/18 (0.333)` `T3=10` | `5/16 (0.312)` `T3=13` | `25/54 (0.463)` `T3=40` | `75/114 (0.658)` `T3=96` |
| **`poisson_wald + add (novel)`** | **`28/30 (0.933)`** `[0.787, 0.982]` `T3=30` | **`23/30 (0.767)`** `[0.591, 0.882]` `T3=26` | **`15/20 (0.750)`** `T3=18` | **`7/18 (0.389)`** `T3=15` | **`7/16 (0.438)`** `T3=13` | **`29/54 (0.537)`** `[0.406, 0.663]` `T3=46` | **`80/114 (0.702)`** **`T3=102`** |
| `poisson_wald + add (both)` | `28/30 (0.933)` `T3=30` | `23/30 (0.767)` `T3=26` | `13/20 (0.650)` `T3=19` | `8/18 (0.444)` `T3=14` | `7/16 (0.438)` `T3=13` | `28/54 (0.519)` `T3=46` | `79/114 (0.693)` `T3=102` |
| `poisson_wald + gate (novel)` | `28/30 (0.933)` `T3=30` | `23/30 (0.767)` `T3=26` | `15/20 (0.750)` `T3=17` | `7/18 (0.389)` `T3=13` | `6/16 (0.375)` `T3=13` | `28/54 (0.519)` `T3=43` | `79/114 (0.693)` `T3=99` |
| `legacy + gate (novel)` | `26/30 (0.867)` `T3=30` | `19/30 (0.633)` `T3=24` | `16/20 (0.800)` `T3=18` | `8/18 (0.444)` `T3=15` | `15/16 (0.938)` `T3=16` | `39/54 (0.722)` `T3=49` | `84/114 (0.737)` `T3=103` |
| `legacy + add (novel)` | `24/30 (0.800)` `T3=30` | `19/30 (0.633)` `T3=24` | **`17/20 (0.850)`** `T3=20` | **`9/18 (0.500)`** **`T3=18`** | **`16/16 (1.000)`** **`T3=16`** | **`42/54 (0.778)`** **`T3=54/54`** | **`85/114 (0.746)`** **`T3=108`** |
| `legacy + add (both)` | `23/30 (0.767)` `T3=30` | `18/30 (0.600)` `T3=21` | `18/20 (0.900)` `T3=19` | `9/18 (0.500)` `T3=18` | `14/16 (0.875)` `T3=16` | `41/54 (0.759)` `T3=53` | `82/114 (0.719)` `T3=104` |

### 3. Honest Verdict: **Promote `poisson_wald` as Safe Default Log Scorer; Keep `--with-logs` Opt-In**

- **`poisson_wald + additive (novel)`** achieved **zero regressions across all 5 suites** (`RE2-OB rep=2` **`28/30`**, `RE2-TT rep=2` **`23/30`**, `RE3-OB` **`15/20`**, `RE3-SS` **`7/18` (`T3 +5`!)**, `RE3-TT` **`7/16`**), lifting pooled `114` cases from `75/114 (65.8%)` → **`80/114 (70.2%)`** (`T3 96 → 102`).
- **Pre-declared gate outcome:** `RE2-OB rep=2 >= 27/30` **PASS** (`28/30`), `RE2-TT rep=2 >= 22/30` **PASS** (`23/30`), `RE3 rep=2+3 >= 60%` **NOT MET** (`29/54 = 53.7%`, `+7.4 pp` over Wave 2). Therefore **`--with-logs` remains opt-in** in `scripts/eval_rcaeval.py` rather than moving goalposts!
- **Calibrated default change:** `log_scoring="poisson_wald"` is now the safe default inside `compute_log_zscores()` and `localize_from_telemetry()` so any caller supplying `service_log_anomalies` avoids the `1e-6` zero-baseline blowup. Users specifically triaging application code-bug suites can still opt into `--log-scoring legacy --log-mode novel`, which with the fixed Wave 5 tokenizer reached **`42/54 (77.8%)` Top-1 / `54/54 (100.0%)` Top-3** on `RE3 rep=2+3` (at the documented cost of `−4` on `RE2-OB` and `−3` on `RE2-TT`).
- Machine summary: `data/incident_factory/rcaeval_wave5_holdout_summary.json`.


