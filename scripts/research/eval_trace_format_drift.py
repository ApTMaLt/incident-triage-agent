"""Dedicated trace format-drift & mutation benchmark for production SRE-Jev v5.1 (ZERO tuning).

Tests the exact real-world claim:
  When an incident repeats after a library upgrade, log-format change (plain -> JSON -> logfmt),
  wrapper exception change, renamed host/table/port, or Russian operator summary —
  does deterministic ``strict_rule`` break while ``SRE-Jev v5.1`` (Qwen3-0.6B-Q + MLP + rerank)
  still routes accurately to the verified runbook without triggering on same-service siblings?

Zero production code or model edits. Zero threshold tuning.
Saves ``benchmarks/results/trace_format_drift_eval.json``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.agent.signature_matcher import match_distinctive_signature
from src.agent.tools import get_vector_store
from src.agent.tools.log_parser import extract_high_signal_query, strip_transport_wrappers
from src.core.config import settings
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.exemplar_memory import ExemplarMemory
from src.jev.features import extract_retrieval_signals
from src.rag.reranker import RunbookReranker
from src.rag.retriever import RunbookRetriever

RUNBOOKS_DIR = Path("data/runbooks")
OUT_PATH = Path("benchmarks/results/trace_format_drift_eval.json")

# 10 covered incidents:
# (service, runbook, original_clean_log, json_mutated, logfmt_mutated, broken_trace_synonym, ru_summary, sibling_negative_log)
_CASES: list[tuple[str, str, str, str, str, str, str, str]] = [
    (
        "postgresql",
        "postgresql_pool_exhaustion.md",
        "FATAL: remaining connection slots are reserved for non-replication superuser connections",
        '{"ts":"2026-12-31T01:02:11Z","level":"fatal","svc":"billing-api","driver":"psycopg3","msg":"FATAL: remaining connection slots are reserved for non-replication superuser connections (db=orders_v2)"}',
        'ts=2026-12-31T01:05:00Z level=err unit=pg-pool host=pg-eu-03 msg="psycopg.OperationalError: connection refused — all backend client slots exhausted for role app_checkout"',
        "DatabasePoolError: unable to allocate Postgres session; server reports max client backends reached for non-superuser app pool",
        "Сервис биллинга не может открыть соединение с Postgres — все слоты клиентских подключений заняты",
        '{"ts":"2026-12-31T01:02:15Z","level":"error","svc":"billing-api","msg":"FATAL: password authentication failed for user app_checkout"}',
    ),
    (
        "postgresql",
        "postgresql_deadlock_detected.md",
        "ERROR: deadlock detected\nDETAIL: Process 1245 waits for ShareLock on transaction 991234",
        '{"ts":"2026-12-31T01:03:00Z","level":"error","svc":"orders-worker","msg":"psycopg.errors.DeadlockDetected: deadlock detected; Process 8842 waits for ShareLock on transaction 441002"}',
        'ts=2026-12-31T01:06:10Z level=error app=checkout msg="DBTransactionAbort: two concurrent workers caught in circular row lock cycle while updating table invoices_2026"',
        "OperationalAbort: SQL update cancelled automatically because session A and session B waited mutually on each other's row locks",
        "Две параллельные транзакции в Postgres взаимно заблокировали друг друга, одна была откатана",
        '{"ts":"2026-12-31T01:03:05Z","level":"error","svc":"orders-worker","msg":"ERROR: relation invoices_2026 does not exist"}',
    ),
    (
        "redis",
        "redis_oom_maxmemory.md",
        "OOM command not allowed when used memory > 'maxmemory'",
        '{"ts":"2026-12-31T01:04:10Z","level":"error","svc":"session-svc","msg":"redis.exceptions.OutOfMemoryError: OOM command not allowed when used memory > maxmemory (key=sess:8821)"}',
        'ts=2026-12-31T01:04:12Z level=error cache=redis-eu-2 msg="CacheWriteRejected: redis refuses SET because RAM hit configured ceiling with noeviction"',
        "RedisClientFault: write command rejected — server memory usage reached hard upper limit and keys are not evicted",
        "Redis отклоняет запись новых ключей: память упёрлась в потолок, политика вытеснения выключена",
        '{"ts":"2026-12-31T01:04:20Z","level":"error","svc":"session-svc","msg":"WRONGTYPE Operation against a key holding the wrong kind of value"}',
    ),
    (
        "redis",
        "redis_wrongtype_operation.md",
        "WRONGTYPE Operation against a key holding the wrong kind of value",
        '{"ts":"2026-12-31T01:07:01Z","level":"error","svc":"profile-api","msg":"ResponseError: WRONGTYPE Operation against a key holding the wrong kind of value (key=user_cart:99)"}',
        'ts=2026-12-31T01:07:05Z level=error svc=profile msg="RedisTypeMismatch: attempted GET string command against existing hash key user_cart:99"',
        "CacheReadException: Redis rejected operation because stored data structure type does not match command expectation",
        "Команда чтения из Redis падает из-за несовпадения типа данных по ключу (ожидалась строка, лежит hash)",
        '{"ts":"2026-12-31T01:07:10Z","level":"error","svc":"profile-api","msg":"MISCONF Redis is configured to save RDB snapshots, but it is currently not able to persist on disk"}',
    ),
    (
        "nginx",
        "nginx_504_gateway_timeout.md",
        "upstream timed out (110: Connection timed out) while reading response header from upstream",
        '{"ts":"2026-12-31T01:08:00Z","level":"error","edge":"nginx-02","msg":"2026/12/31 01:08:00 [error] 42#42: *991 upstream timed out (110: Connection timed out) while reading response header from upstream, server: api.internal"}',
        'ts=2026-12-31T01:08:04Z level=error proxy=nginx msg="ProxyReadDeadline: backend 10.0.4.12:8080 did not return response headers before nginx read deadline elapsed"',
        "GatewayReadExpired: reverse proxy aborted proxied client GET /reports because upstream worker exceeded read timeout",
        "Nginx обрывает запросы по 504 таймауту: бэкенд не успел вернуть заголовки ответа до истечения ожидания",
        '{"ts":"2026-12-31T01:08:10Z","level":"error","edge":"nginx-02","msg":"413 Request Entity Too Large client intended to send too large body"}',
    ),
    (
        "nginx",
        "nginx_413_request_entity_too_large.md",
        "client intended to send too large body: 15728640 bytes",
        '{"ts":"2026-12-31T01:09:00Z","level":"error","edge":"nginx-ingress","msg":"client intended to send too large body: 28311552 bytes, request: POST /api/upload"}',
        'ts=2026-12-31T01:09:05Z level=warn proxy=nginx msg="UploadRejected: incoming multipart POST body 27MB exceeded reverse proxy configured payload ceiling"',
        "ProxyPayloadLimitError: edge web server dropped large file upload before forwarding to application upstream",
        "Nginx отклоняет загрузку большого файла на POST /api/upload — превышен лимит размера тела запроса",
        '{"ts":"2026-12-31T01:09:10Z","level":"error","edge":"nginx-ingress","msg":"connect() failed (111: Connection refused) while connecting to upstream"}',
    ),
    (
        "docker",
        "docker_exit_code_137.md",
        "Container etl-worker exited with code 137 (OOMKilled: true)",
        '{"ts":"2026-12-31T01:10:00Z","level":"crit","host":"node-07","msg":"Container analytics-job-4 exited with code 137 (SIGKILL / OOMKilled: true, limit=2Gi)"}',
        'ts=2026-12-31T01:10:02Z level=crit runtime=docker msg="ContainerTerminated: worker container abruptly killed by kernel cgroup memory reaper after crossing RAM cap"',
        "RuntimeKillEvent: Docker task stopped unexpectedly via SIGKILL because host OOM killer terminated process inside memory cgroup",
        "Контейнер Docker внезапно завершился с SIGKILL — ядро прибило процесс из-за превышения лимита памяти",
        '{"ts":"2026-12-31T01:10:08Z","level":"error","host":"node-07","msg":"Error response from daemon: Bind for 0.0.0.0:8080 failed: port is already allocated"}',
    ),
    (
        "kubernetes",
        "kubernetes_image_pull_backoff.md",
        "Failed to pull image registry.example.com/api:v9: ImagePullBackOff",
        '{"ts":"2026-12-31T01:11:00Z","level":"warn","ns":"prod","msg":"Back-off pulling image registry.corp/checkout:2026.12 — ErrImagePull / ImagePullBackOff"}',
        'ts=2026-12-31T01:11:04Z level=warn k8s_ns=billing msg="PodStartBlocked: kubelet stuck retrying container artifact download due to missing tag or pull secret"',
        "ContainerArtifactFailure: pod remains Waiting because cluster node cannot fetch the referenced container image from private registry",
        "Под в Kubernetes застрял в попытках скачать образ из приватного реестра (неверный тег или секрет доступа)",
        '{"ts":"2026-12-31T01:11:10Z","level":"warn","ns":"prod","msg":"Warning FailedScheduling: 0/5 nodes are available: 5 node(s) had untolerated taint"}',
    ),
    (
        "kafka",
        "kafka_rebalance_timeout.md",
        "CommitFailedException: This member will leave the group because consumer poll timeout has expired",
        '{"ts":"2026-12-31T01:12:00Z","level":"error","svc":"fraud-consumer","msg":"org.apache.kafka.clients.consumer.CommitFailedException: consumer poll timeout has expired (group=fraud_v3)"}',
        'ts=2026-12-31T01:12:03Z level=error svc=fraud-consumer msg="ConsumerGroupEviction: kafka worker evicted triggering rebalance because batch took longer than max poll interval"',
        "BrokerGroupDrop: Kafka consumer kicked out of group partition assignment after slow processing exceeded heartbeat/poll deadline",
        "Консьюмеры Kafka постоянно вылетают из группы и уходят в перебалансировку из-за долгой обработки батча",
        '{"ts":"2026-12-31T01:12:09Z","level":"error","svc":"fraud-consumer","msg":"RecordTooLargeException: The message is 5242880 bytes when serialized which is larger than max.message.bytes"}',
    ),
    (
        "elasticsearch",
        "elasticsearch_flood_stage_readonly.md",
        "ClusterBlockException: index read-only-allow-delete (api) flood stage disk watermark exceeded",
        '{"ts":"2026-12-31T01:13:00Z","level":"error","cluster":"logs-prod","msg":"ElasticsearchStatusException: index [app-logs-2026.12] blocked by FORBIDDEN/12/index read-only / allow delete (api)"}',
        'ts=2026-12-31T01:13:05Z level=error cluster=logs-prod msg="IndexWriteFrozen: elasticsearch locked indices into read-only mode after node disk passed critical watermark"',
        "SearchStorageBlock: bulk indexing rejected because storage utilization tripped Elasticsearch high-watermark safety lock",
        "Elasticsearch перевёл индексы в режим только чтения из-за заполнения диска выше критического порога",
        '{"ts":"2026-12-31T01:13:12Z","level":"error","cluster":"logs-prod","msg":"circuit_breaking_exception: [parent] Data too large, data for [<transport_request>]"}',
    ),
]


def _strict_match(query: str, rb_name: str, svc: str, rb_cache: dict[str, str]) -> bool:
    try:
        res = match_distinctive_signature(query, rb_cache[rb_name], expected_source=rb_name)
    except TypeError:
        res = match_distinctive_signature(query, rb_cache[rb_name])
    if isinstance(res, dict):
        return bool(res.get("matched"))
    return bool(res)


def _eval_trio(
    query_raw: str,
    svc: str,
    retriever: RunbookRetriever,
    reranker: RunbookReranker,
    store: Any,
    arb_cold: SREJevArbiter,
    arb_warm_mlp: SREJevArbiter,
    arb_live: SREJevArbiter,
    mem: ExemplarMemory,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    q = strip_transport_wrappers(extract_high_signal_query(query_raw)) or strip_transport_wrappers(query_raw)
    ms = list(retriever.retrieve(query=q, n_results=5, preferred_service=svc).get("matches") or [])
    if not ms:
        miss = {"route": "SLOW_PATH", "top_source": "", "p": 0.0, "reason": "no_match"}
        return miss, miss, miss
    top_src = Path(str(ms[0].get("source_file", ""))).name
    emb = np.asarray(store.generate_embeddings([q], is_query=True)[0], dtype=np.float32)

    ex_pos = ex_neg = 0.0
    if len(mem) > 0:
        em = mem.lookup(emb, detected_service=svc)
        if em is not None:
            if em.best_pos_source == top_src:
                ex_pos = em.best_pos_sim
            ex_neg = em.best_neg_sim

    rr_sc = 0.0
    if arb_cold.active_model is not None and arb_cold.active_model.requires_reranker:
        doc = f"{ms[0].get('title') or ''} {ms[0].get('runbook_content') or ''}".strip()[:400]
        try:
            sc = reranker._get_scores(q, [doc])
            if sc:
                rr_sc = float(sc[0])
        except (ImportError, OSError, RuntimeError, ValueError):
            pass

    sig_cold = extract_retrieval_signals(q, ms, detected_service=svc, exemplar_pos_sim=0.0, exemplar_neg_sim=0.0, rerank_score=rr_sc)
    sig_coupled_old = extract_retrieval_signals(q, ms, detected_service=svc, exemplar_pos_sim=ex_pos, exemplar_neg_sim=ex_neg, rerank_score=rr_sc)
    dc = arb_cold.route(emb, sig_cold, top_source=top_src, detected_service=svc)
    dw = arb_warm_mlp.route(emb, sig_coupled_old, top_source=top_src, detected_service=svc)
    # Decoupled production path (Option 1): cold (0,0,0) into MLP + separate ExemplarMemory kNN layer (sim >= 0.80).
    dl = arb_live.route(emb, sig_cold, top_source=top_src, detected_service=svc)
    return (
        {"route": dc.route, "top_source": top_src, "p": dc.confidence, "reason": dc.reason, "ex_pos": 0.0},
        {"route": dw.route, "top_source": top_src, "p": dw.confidence, "reason": dw.reason, "ex_pos": round(ex_pos, 3)},
        {"route": dl.route, "top_source": top_src, "p": dl.confidence, "reason": dl.reason, "ex_pos": round(ex_pos, 3)},
    )


def main() -> None:
    t0 = time.perf_counter()
    rb_cache = {p.name: p.read_text(encoding="utf-8") for p in RUNBOOKS_DIR.glob("*.md")}
    store = get_vector_store()
    retriever = RunbookRetriever(store=store)
    reranker = RunbookReranker()
    art = JevModelArtifact.from_dict(json.loads(Path(settings.jev_model_path).read_text(encoding="utf-8")))
    print(f"Loaded production model: {art.version} (tau_hi={art.tau_hi}, tau_lo={art.tau_lo}, emb={art.embedding_model})", flush=True)

    # Fresh temporary 1-shot ExemplarMemory seeded ONLY with the 10 clean original incidents!
    tmp_mem_path = Path("benchmarks/results/_tmp_drift_mem.json")
    tmp_mem_path.unlink(missing_ok=True)
    mem = ExemplarMemory(path=tmp_mem_path, embedding_model=settings.embedding_model)
    orig_texts = [strip_transport_wrappers(extract_high_signal_query(c[2])) or c[2] for c in _CASES]
    orig_embs = store.generate_embeddings(orig_texts, is_query=True)
    for (svc, rb, orig, *_), emb in zip(_CASES, orig_embs, strict=True):
        mem.add(emb, runbook_source=rb, label=1, service=svc, signature=orig[:120], source="incident_1")

    arb_cold = SREJevArbiter(model_path=Path(settings.jev_model_path), exemplar_memory=None)
    arb_warm_mlp = SREJevArbiter(model_path=Path(settings.jev_model_path), exemplar_memory=None)
    arb_live = SREJevArbiter(model_path=Path(settings.jev_model_path), exemplar_memory=mem)

    slices = ("clean_original", "json_wrapped", "logfmt_systemd", "broken_trace", "ru_summary", "sibling_negative")
    stats: dict[str, dict[str, int]] = {
        s: {"n": 0, "strict_ok": 0, "strict_fp": 0, "cold_ok": 0, "cold_fp": 0, "warm_mlp_ok": 0, "warm_mlp_fp": 0, "live_ok": 0, "live_fp": 0}
        for s in slices
    }
    details: list[dict[str, Any]] = []

    try:
        for idx, (svc, rb, orig, jmut, lmut, bmut, rmut, neg) in enumerate(_CASES, start=1):
            print(f"[{idx}/{len(_CASES)}] {svc}/{rb} ...", flush=True)
            items = [
                ("clean_original", orig, True),
                ("json_wrapped", jmut, True),
                ("logfmt_systemd", lmut, True),
                ("broken_trace", bmut, True),
                ("ru_summary", rmut, True),
                ("sibling_negative", neg, False),
            ]
            for sname, raw_txt, is_pos in items:
                sr_hit = _strict_match(raw_txt, rb, svc, rb_cache)
                d_cold, d_warm, d_live = _eval_trio(
                    raw_txt, svc, retriever, reranker, store, arb_cold, arb_warm_mlp, arb_live, mem
                )

                st = stats[sname]
                st["n"] += 1
                if is_pos:
                    if sr_hit:
                        st["strict_ok"] += 1
                    if d_cold["route"] == "FAST_PATH" and d_cold["top_source"] == rb:
                        st["cold_ok"] += 1
                    elif d_cold["route"] == "FAST_PATH":
                        st["cold_fp"] += 1
                    if d_warm["route"] == "FAST_PATH" and d_warm["top_source"] == rb:
                        st["warm_mlp_ok"] += 1
                    elif d_warm["route"] == "FAST_PATH":
                        st["warm_mlp_fp"] += 1
                    if d_live["route"] == "FAST_PATH" and d_live["top_source"] == rb:
                        st["live_ok"] += 1
                    elif d_live["route"] == "FAST_PATH":
                        st["live_fp"] += 1
                else:
                    if sr_hit:
                        st["strict_fp"] += 1
                    if d_cold["route"] == "FAST_PATH":
                        st["cold_fp"] += 1
                    if d_warm["route"] == "FAST_PATH":
                        st["warm_mlp_fp"] += 1
                    if d_live["route"] == "FAST_PATH":
                        st["live_fp"] += 1

                details.append({
                    "service": svc, "runbook": rb, "slice": sname, "is_pos": is_pos,
                    "strict_hit": sr_hit, "cold": d_cold, "warm_mlp": d_warm, "live": d_live,
                })
    finally:
        tmp_mem_path.unlink(missing_ok=True)

    OUT_PATH.write_text(
        json.dumps({"model": art.version, "tau_hi": art.tau_hi, "stats": stats, "details": details}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"\n=== TRACE FORMAT-DRIFT MUTATION TEST ({time.perf_counter() - t0:.1f}s, ZERO TUNING) ===")
    print(f"{'Slice':18s} {'n':3s} | {'strict_rule':11s} | {'v5.1 cold':11s} | {'v5.1 MLP*':11s} | {'v5.1 LIVE':11s}")
    print("-" * 76)
    for s in slices:
        st = stats[s]
        if s == "sibling_negative":
            print(
                f"{s:18s} {st['n']:3d} | {st['strict_fp']:2d} FP       | "
                f"{st['cold_fp']:2d} FP       | {st['warm_mlp_fp']:2d} FP       | {st['live_fp']:2d} FP"
            )
        else:
            print(
                f"{s:18s} {st['n']:3d} | {st['strict_ok']:2d}/{st['n']:<2d} ({st['strict_fp']}FP) | "
                f"{st['cold_ok']:2d}/{st['n']:<2d} ({st['cold_fp']}FP) | "
                f"{st['warm_mlp_ok']:2d}/{st['n']:<2d} ({st['warm_mlp_fp']}FP) | "
                f"{st['live_ok']:2d}/{st['n']:<2d} ({st['live_fp']}FP)"
            )
    print("* v5.1 MLP = pure learned MLP using 1-shot exemplar_pos_sim as feature (NO manual kNN bypass).")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
