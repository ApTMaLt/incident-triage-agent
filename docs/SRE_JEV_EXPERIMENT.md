# SRE-Jev Cascade Router Experiment

## Goal

Evaluate whether a lightweight CPU System-1 decision router (`SRE-Jev`) can route clear runbook matches to `FAST_PATH` (`<1s`, 0 MB VRAM) while rejecting out-of-domain (OOD) and near-miss queries (`SLOW_PATH`), measured strictly on the untouched held-out `data/benchmark_cases.json` (32 EN+RU cases).

## Training Dataset (`scripts/prepare_jev_dataset.py`)

Total collected: **1,215** samples (all benchmark cases excluded from training):
- **Positives (`pos=152` after retriever alignment):** symptom/title/root-cause phrases derived from the 22 Markdown runbooks in `data/runbooks/` with realistic log prefixes.
- **OOD System Logs (`loghub_ood=500`):** sampled from 10 real `logpai/loghub` `*_2k.log` datasets (`Linux`, `Apache`, `Zookeeper`, `OpenStack`, `HDFS`, `BGL`, `Hadoop`, `Proxifier`, `Mac`, `HPC`; `SSH` returned HTTP 404).
- **Near-Miss Stack Questions (`so_nearmiss=557`):** top-voted questions via StackExchange API across all 16 stack tags (`postgresql`, `apache-kafka`, `redis`, `nginx`, `docker`, `kubernetes`, `elasticsearch`, `clickhouse`, `mongodb`, `rabbitmq`, `keycloak`, `hashicorp-vault`, `consul`, `apache-zookeeper`, `airflow`, `etcd`), filtered against known runbook signatures.

## Held-Out Ablation Results (`scripts/run_jev_ablation.py`, `threshold=0.85`)

| Model | `fast_path_rate` | `fast_path_error_rate` | `accuracy` | `brier` | `Redis TTL` | `PG Slow SELECT` | `Printer / Borscht / HR` |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline (24-sample split, pre-Loghub/SO) | 1.000 (8/8) | **0.125** (rejected) | 0.875 | — | **0.992** | — | — |
| **A:** 8 scalar RRF/BM25/dense/service (balanced LR + Platt) | 0.312 (10/32) | **0.000** | 0.812 | **0.1918** | 0.037 | 0.200 | 0.000 / 0.000 / 0.000 |
| **B:** 392 full features (emb + 8 scalars, balanced LR + Platt) | **0.562 (18/32)** | **0.000** | 0.781 | 0.2044 | **0.000** | **0.106** | 0.000 / 0.000 / 0.000 |
| **C:** 8 scalar features (`HistGradientBoosting`) | **0.625 (20/32)** | **0.000** | 0.812 | 0.1944 | **0.004** | **0.108** | 0.000 / 0.000 / 0.000 |

## Key Findings

1. **Real negatives eliminated false `FAST_PATH` routing:** Adding Loghub OOD + StackOverflow near-miss negatives dropped `fast_path_error_rate` from `0.125` (rejected by Atomic Shadow Swap) to **`0.000`** across all three models.
2. **Selected Artifact:** Model B (`v-exp-392-balanced`) passed all validation gates (`fast_path_error_rate = 0.000`, `safety_recall = 1.000`) and is persisted as safe JSON weights at `data/jev_models/router_model.json`.
3. **Conservative cross-lingual behavior:** Russian paraphrases and typos without exact BM25 overlap safely fall back to `SLOW_PATH` rather than risking a wrong instant answer. Adding curated RU positive paraphrases is the cleanest next lever to raise `fast_path_rate` further.
