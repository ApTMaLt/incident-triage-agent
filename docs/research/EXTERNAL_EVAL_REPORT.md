# Curated Canonical Symptoms Report (not an independent external benchmark)

**Active router artifact:** `v3-scaled-11-conformal` (unmodified, zero new runbooks added, zero threshold tuning).
**Fixture:** `data/external_eval_cases.json` (`n=20`: `8` covered curated canonical symptoms + `12` uncovered curated postmortem paraphrases).

> **Provenance & honesty note:** Cases are manually curated canonical error strings and one-line paraphrases of public postmortems (Cloudflare, GitLab, GitHub, Slack, Fastly, Meta, AWS) and official troubleshooting docs with source URLs in `data/external_eval_cases.json`. They are **not** raw production alerts and **not** an independent external benchmark; they share zero generation code with `data/runbooks/` or `incident_factory/`. For a real external benchmark on raw telemetry, see `docs/RCAEVAL_BENCHMARK.md`. With `n=20`, Wilson 95% intervals remain wide.

## Summary Metrics

| Metric | Score | Wilson 95% CI |
|---|---:|---:|
| Covered curated Retrieval `Recall@1` | **8/8 (1.000)** | `[0.676, 1.000]` |
| Covered curated `FAST_PATH` (correct) | **1/8 (0.125)** | `[0.022, 0.471]` |
| Uncovered `SAFE_ABSTAIN` rate | **10/12 (0.833)** | `[0.552, 0.953]` |
| Uncovered `FALSE_FAST` rate (safety!) | **0/12 (0.000)** | `[0.000, 0.242]` |

## Per-Case Results

| Case | Service | Expected Runbook | Top-1 Runbook | Route | Prob | Verdict |
|---|---|---|---|---|---:|---|
| `ext_pm_cloudflare_2019_regex` | `nginx` | `none` | `nginx_worker_connections_not_enough.md` | `SAFE_ABSTAIN` | `0.021` | **SAFE_ABSTAIN** |
| `ext_pm_cloudflare_2020_bgp` | `network` | `none` | `nginx_502_unix_socket_failed.md` | `SAFE_ABSTAIN` | `0.001` | **SAFE_ABSTAIN** |
| `ext_pm_gitlab_2017_pg_repl` | `postgresql` | `none` | `postgresql_docker_shm_no_space.md` | `SAFE_ABSTAIN` | `0.178` | **SAFE_ABSTAIN** |
| `ext_pm_github_2018_mysql_split` | `mysql` | `none` | `mysql_lock_wait_timeout.md` | `SAFE_ABSTAIN` | `0.054` | **SAFE_ABSTAIN** |
| `ext_pm_slack_2021_aws_transit` | `network` | `none` | `elasticsearch_connection_refused_9200.md` | `SAFE_ABSTAIN` | `0.001` | **SAFE_ABSTAIN** |
| `ext_pm_fastly_2021_vcl` | `nginx` | `none` | `clickhouse_connection_refused.md` | `SAFE_ABSTAIN` | `0.001` | **SAFE_ABSTAIN** |
| `ext_pm_meta_2021_bgp_withdraw` | `dns` | `none` | `dns_resolution_servfail.md` | `SLOW_PATH` | `0.650` | **SLOW_PATH** |
| `ext_pm_aws_2021_useast1_internal` | `network` | `none` | `dns_resolution_servfail.md` | `SAFE_ABSTAIN` | `0.002` | **SAFE_ABSTAIN** |
| `ext_pm_stripe_2019_db_latency` | `postgresql` | `postgresql_pool_exhaustion.md` | `postgresql_pool_exhaustion.md` | `SLOW_PATH` | `0.977` | **HIT** |
| `ext_pm_shopify_style_redis_oom` | `redis` | `redis_oom_maxmemory.md` | `redis_oom_maxmemory.md` | `SLOW_PATH` | `0.976` | **HIT** |
| `ext_pm_k8s_image_pull_dockerhub` | `kubernetes` | `kubernetes_image_pull_backoff.md` | `kubernetes_image_pull_backoff.md` | `SLOW_PATH` | `0.657` | **HIT** |
| `ext_pm_nginx_upload_413` | `nginx` | `nginx_413_request_entity_too_large.md` | `nginx_413_request_entity_too_large.md` | `SLOW_PATH` | `0.959` | **HIT** |
| `ext_pm_kafka_consumer_rebalance` | `kafka` | `kafka_rebalance_timeout.md` | `kafka_rebalance_timeout.md` | `SLOW_PATH` | `0.904` | **HIT** |
| `ext_pm_docker_oom_137` | `docker` | `docker_exit_code_137.md` | `docker_exit_code_137.md` | `SAFE_ABSTAIN` | `0.504` | **HIT** |
| `ext_pm_etcd_quota_alarm` | `etcd` | `etcd_cluster_database_space_exceeded.md` | `etcd_cluster_database_space_exceeded.md` | `FAST_PATH` | `0.992` | **HIT** |
| `ext_pm_terraform_dynamo_lock` | `terraform` | `terraform_state_lock_error.md` | `terraform_state_lock_error.md` | `SLOW_PATH` | `0.757` | **HIT** |
| `ext_pm_clickhouse_merges` | `clickhouse` | `none` | `clickhouse_readonly_replica.md` | `SAFE_ABSTAIN` | `0.032` | **SAFE_ABSTAIN** |
| `ext_pm_envoy_circuit_breaker` | `envoy` | `none` | `nginx_502_bad_gateway.md` | `SAFE_ABSTAIN` | `0.004` | **SAFE_ABSTAIN** |
| `ext_pm_coredns_conntrack` | `kubernetes` | `none` | `dns_kubernetes_cross_namespace_fqdn.md` | `SAFE_ABSTAIN` | `0.035` | **SAFE_ABSTAIN** |
| `ext_pm_prometheus_oom_wal` | `prometheus` | `none` | `prometheus_tsdb_wal_corruption.md` | `SLOW_PATH` | `0.857` | **SLOW_PATH** |

## Reproducing

```bash
python -m scripts.eval_external_benchmark
```
