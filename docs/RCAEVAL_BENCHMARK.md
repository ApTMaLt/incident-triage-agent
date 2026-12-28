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
