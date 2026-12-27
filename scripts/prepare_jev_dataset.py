"""Builds clean SRE-Jev training pool + held-out adversarial eval set without leakage."""

import json
import re
import time
from pathlib import Path

import httpx

from src.core.config import settings

LOGHUB_BASE = "https://raw.githubusercontent.com/logpai/loghub/master"
LOGHUB_DATASETS = [
    ("Linux", "Linux/Linux_2k.log"),
    ("Apache", "Apache/Apache_2k.log"),
    ("Zookeeper", "Zookeeper/Zookeeper_2k.log"),
    ("OpenStack", "OpenStack/OpenStack_2k.log"),
    ("HDFS", "HDFS/HDFS_2k.log"),
    ("BGL", "BGL/BGL_2k.log"),
    ("Hadoop", "Hadoop/Hadoop_2k.log"),
    ("Proxifier", "Proxifier/Proxifier_2k.log"),
    ("SSH", "SSH/SSH_2k.log"),
    ("Mac", "Mac/Mac_2k.log"),
    ("HPC", "HPC/HPC_2k.log"),
]

STACK_TAGS = [
    ("postgresql", "postgresql"),
    ("kafka", "apache-kafka"),
    ("redis", "redis"),
    ("nginx", "nginx"),
    ("docker", "docker"),
    ("kubernetes", "kubernetes"),
    ("elasticsearch", "elasticsearch"),
    ("clickhouse", "clickhouse"),
    ("mongodb", "mongodb"),
    ("rabbitmq", "rabbitmq"),
    ("keycloak", "keycloak"),
    ("vault", "hashicorp-vault"),
    ("consul", "consul"),
    ("zookeeper", "apache-zookeeper"),
    ("airflow", "airflow"),
    ("etcd", "etcd"),
]

_STOP_WORDS = {
    "error", "failed", "failure", "timeout", "exceeded", "exception", "invalid",
    "missing", "denied", "not", "the", "and", "for", "with", "from", "into",
    "connection", "refused", "cluster", "server", "service", "limit", "out",
    "too", "many", "docker", "kubernetes", "postgresql", "mysql", "mongodb",
    "redis", "nginx", "kafka", "elasticsearch", "clickhouse", "rabbitmq",
    "zookeeper", "consul", "etcd", "vault", "keycloak", "airflow", "prometheus",
    "nodejs", "python", "linux", "ssh", "dns", "ssl", "tls", "jvm", "git",
    "terraform", "ansible", "haproxy",
}

# Realistic FATAL/CRITICAL/ERROR incidents on KNOWN services whose root causes
# are genuinely ABSENT from all 100 runbooks in data/runbooks/.
_TRAIN_HARD_NEGATIVES: list[tuple[str, str]] = [
    ("postgresql", "FATAL: logical replication slot 'cdc_orders' was invalidated due to max_slot_wal_keep_size"),
    ("postgresql", "ERROR: invalid input syntax for type uuid: 'legacy-42' in table billing_events"),
    ("postgresql", "CRITICAL: archive_command failed with exit code 127 while shipping WAL segment 00000001000004A2"),
    ("postgresql", "FATAL: incompatible collation version detected in database analytics after glibc upgrade"),
    ("postgresql", "ERROR: prepared transaction 'xa_checkout_991' orphaned and blocking vacuum freeze"),
    ("postgresql", "ERROR: pg_hba.conf rejects SCRAM-SHA-256 negotiation for replication user replicator_eu"),
    ("postgresql", "CRITICAL: streaming standby lag exceeded 45GB due to hot_standby_feedback conflict"),
    ("postgresql", "ERROR: JSONPathSyntaxError in materialized view refresh for telemetry_daily"),
    ("postgresql", "FATAL: could not map dynamic shared memory segment for parallel hash join"),
    ("postgresql", "ERROR: foreign data wrapper postgres_fdw returned RemoteCursorExpiredError"),
    ("kafka", "ERROR: TransactionalIdAuthorizationException: producer idempotence denied on topic payments.v2"),
    ("kafka", "CRITICAL: UnderReplicatedPartitions=18 on broker-4 after rack awareness reassignment"),
    ("kafka", "FATAL: RecordTooLargeException after lz4 header mismatch in SchemaRegistryDeserializer"),
    ("kafka", "ERROR: OffsetOutOfRangeException for consumer group bi-loader on partition 14"),
    ("kafka", "CRITICAL: ControllerMovedException storm while electing KRaft metadata quorum voter 2"),
    ("kafka", "ERROR: SaslAuthenticationException: SCRAM credential expired for service account stream-etl"),
    ("kafka", "ERROR: GroupAuthorizationException: ACL missing for consumer group fraud-scorer-v3"),
    ("kafka", "FATAL: LogDirFailureChannel triggered on /mnt/nvme2/kafka-logs due to CRC checksum corruption"),
    ("redis", "ERROR: CLUSTERDOWN Hash slot not served during slot migration of range 4096-8191"),
    ("redis", "CRITICAL: PSYNC full resynchronization loop aborted by client-output-buffer-limit replica"),
    ("redis", "ERROR: NOSCRIPT No matching script for Lua SHA1 evalsha in rate_limiter"),
    ("redis", "FATAL: Sentinel quorum lost for mymaster; split-brain failover aborted"),
    ("redis", "ERROR: CROSSSLOT Keys in request don't hash to the same slot in MGET pipeline"),
    ("redis", "ERROR: AOF rewrite failed with BackgroundSaveError after copy-on-write spike"),
    ("redis", "CRITICAL: WAIT command timed out with only 1 of 3 replicas acknowledging write"),
    ("nginx", "ERROR: ngx_http_lua_module coroutine stack overflow while rewriting OpenID header"),
    ("nginx", "CRITICAL: OCSP stapling response expired for api.internal.example.com"),
    ("nginx", "ERROR: limit_req_zone 'auth_burst' returning 503 for legitimate NAT gateway pool"),
    ("nginx", "ERROR: proxy_cache lock timeout while populating cold HLS segment"),
    ("nginx", "CRITICAL: HTTP/3 QUIC transport parameter mismatch dropped mobile client sessions"),
    ("nginx", "ERROR: client sent duplicate Host header violating RFC 9112 parser strict mode"),
    ("kubernetes", "CRITICAL: HorizontalPodAutoscaler FailedGetResourceMetric unable to fetch custom prometheus metric"),
    ("kubernetes", "ERROR: MutatingWebhookConfiguration 'sidecar-injector' timed out calling webhook service"),
    ("kubernetes", "FATAL: PodSecurityViolation: container violates restricted profile allowPrivilegeEscalation"),
    ("kubernetes", "ERROR: EndpointSlice controller stalled with NetworkPolicyConflictError on dual-stack service"),
    ("kubernetes", "CRITICAL: StatefulSet ordinal-2 stuck in Terminating due to orphaned CSI VolumeAttachment"),
    ("kubernetes", "ERROR: ValidatingAdmissionPolicy rejected Deployment update for missing topologySpreadConstraints"),
    ("kubernetes", "ERROR: CoreDNS loop plugin detected forwarding recursion back to 10.96.0.10"),
    ("docker", "ERROR: BuildKit SecretMountError: required build secret npm_token not provided"),
    ("docker", "CRITICAL: overlayfs metacopy feature mismatch after kernel downgrade on worker-07"),
    ("docker", "ERROR: containerd shim v2 disconnect leaving zombie pause process holding netns"),
    ("docker", "ERROR: Docker Compose Watch sync failed with InotifyQuotaError on monorepo"),
    ("elasticsearch", "CRITICAL: IndexLifecycleError: rollover alias 'logs-app' points to multiple write indices"),
    ("elasticsearch", "ERROR: TooManyBucketsException: terms aggregation exceeded search.max_buckets (65536)"),
    ("elasticsearch", "ERROR: SnapshotRestoreException: S3 repository bucket missing delete marker permission"),
    ("elasticsearch", "CRITICAL: painless script compilation rate exceeded limit causing ScriptCircuitException"),
    ("clickhouse", "ERROR: Code: 252 TOO_MANY_PARTS: too many parts (312) in partition 202612 of events_local"),
    ("clickhouse", "CRITICAL: Code: 349 CANNOT_CONVERT_TYPE during asynchronous mutation ALTER UPDATE"),
    ("clickhouse", "ERROR: Code: 62 SYNTAX_ERROR parsing distributed materialized view projection"),
    ("mongodb", "ERROR: ChangeStreamHistoryLost: resumeToken falls outside oplog retention window"),
    ("mongodb", "CRITICAL: ShardedChunkMigrationError: jumbo chunk on tenant_id cannot be split"),
    ("mongodb", "ERROR: WriteConcernTimeoutError waiting for w='majority' across 3-node PSA replica set"),
    ("rabbitmq", "ERROR: QuorumQueueRaftError: leader stepdown during consumer prefetch imbalance"),
    ("rabbitmq", "CRITICAL: ShovelLinkTimeoutException connecting federated EU-US TLS vhost"),
    ("rabbitmq", "ERROR: ChannelMaxReachedException: leaked AMQP channels on billing-worker"),
    ("keycloak", "ERROR: TokenExchangeDeniedError: subject_token audience mismatch for microservice-b"),
    ("keycloak", "CRITICAL: Infinispan distributed session cache split-brain after rolling pod restart"),
    ("vault", "ERROR: LeaseRenewalExpiredError: dynamic AWS STS credential revoked before batch finished"),
    ("vault", "CRITICAL: TransitEngineRotationError: key version mismatch encrypting PII envelope"),
    ("etcd", "ERROR: mvcc: required revision has been compacted during informer list-watch relist"),
    ("etcd", "CRITICAL: grpc: received message larger than max (4194304 vs 5242880) on lease keepalive"),
    ("airflow", "ERROR: DagSerializationTimeoutException parsing dynamic task mapping graph of 4000 tasks"),
    ("airflow", "CRITICAL: KubernetesPodOperator xcom sidecar exited with JsonDecodeError"),
    ("prometheus", "ERROR: ExemplarBufferOverflowException dropping trace_id links on high-cardinality counter"),
    ("prometheus", "CRITICAL: RemoteWriteOutOfOrderSampleError rejected by Thanos Receive endpoint"),
    ("terraform", "ERROR: ProviderSchemaMismatchError after upgrading kubernetes provider 2.x -> 3.x"),
    ("terraform", "CRITICAL: CycleError in module dependencies between vpc_peering and route_table"),
    ("nodejs", "ERROR: UnhandledPromiseRejectionWarning: AbortError fetching upstream gRPC metadata"),
    ("nodejs", "ERROR: WorkerThreadExitError: SharedArrayBuffer detached during image transform"),
    ("ssh", "ERROR: PAM account expired for bastion deploy user on prod-jump-02"),
    ("ssh", "CRITICAL: sshd MaxStartups throttling dropped parallel Ansible forks"),
]

# Held-out adversarial hard negatives (NEVER included in training pool!).
_EVAL_HARD_NEGATIVES: list[tuple[str, str, str]] = [
    ("postgresql", "FATAL: walreceiver could not start WAL streaming: timeline 4 diverges from primary timeline 5", "hard_neg_en"),
    ("postgresql", "ERROR: canceling statement due to conflict with recovery on read replica reporting-02", "hard_neg_en"),
    ("postgresql", "CRITICAL: autovacuum wraparound protection imminent on table audit_log (age 1.9B xids)", "hard_neg_en"),
    ("postgresql", "ERROR: pgBouncer server_login_retry exhausted due to TLS client cert CN mismatch", "hard_neg_en"),
    ("postgresql", "FATAL: логическая репликация остановлена из-за конфликта уникального ключа на подписчике", "hard_neg_ru"),
    ("postgresql", "Ошибка PostgreSQL: сбой восстановления WAL из Barman из-за нехватки прав на бакет", "hard_neg_ru"),
    ("kafka", "FATAL: MirrorMaker2 CheckpointConnector failed with DuplicateOffsetException across DC1-DC2", "hard_neg_en"),
    ("kafka", "ERROR: LeaderEpochMismatchException fetching compacted changelog topic state-store-0", "hard_neg_en"),
    ("kafka", "CRITICAL: Kafka Connect Debezium MySQL binlog position purged before connector resumed", "hard_neg_en"),
    ("kafka", "Ошибка Kafka: истечение сертификата mTLS у продюсера billing-producer в prod", "hard_neg_ru"),
    ("kafka", "CRITICAL: задержка репликации MirrorMaker между ЦОДами превысила SLA на 40 минут", "hard_neg_ru"),
    ("redis", "ERROR: BUSY Redis is busy running a script; KILL timed out on Lua lock release", "hard_neg_en"),
    ("redis", "CRITICAL: Redis Streams XREADGROUP pending entries list grew over 2M unacked messages", "hard_neg_en"),
    ("redis", "ERROR: TLS renegotiation rejected by Redis Cluster node 10.0.4.19:16379", "hard_neg_en"),
    ("redis", "Ошибка Redis: команда RENAME отклонена в кластере с шардированием (hash tag mismatch)", "hard_neg_ru"),
    ("nginx", "ERROR: upstream sent invalid chunked response while streaming SSE notifications", "hard_neg_en"),
    ("nginx", "CRITICAL: ModSecurity CRS rule 942100 blocked legitimate GraphQL payload with 403", "hard_neg_en"),
    ("nginx", "ERROR: gRPC trailer status mismatch between nginx ingress and envoy sidecar", "hard_neg_en"),
    ("nginx", "Ошибка Nginx: превышен таймаут mTLS CRL обновления для шлюза partner-api.prod", "hard_neg_ru"),
    ("kubernetes", "ERROR: KubeletCertificateRotationError: CSR pending approval for worker-node-11", "hard_neg_en"),
    ("kubernetes", "CRITICAL: PodDisruptionBudget blocked cluster autoscaler drain on stateful workload", "hard_neg_en"),
    ("kubernetes", "ERROR: ExternalSecretsOperator failed syncing Vault SecretStore token refresh", "hard_neg_en"),
    ("kubernetes", "CRITICAL: сбой Calico BGP peering привел к потере маршрутизации между нодами", "hard_neg_ru"),
    ("kubernetes", "Ошибка Kubernetes: InitContainer завис на проверке DNS-политики CiliumNetworkPolicy", "hard_neg_ru"),
    ("docker", "ERROR: Buildx multi-platform attestation export failed with RegistryManifestV2Error", "hard_neg_en"),
    ("docker", "CRITICAL: cgroup v2 freezer race left container stuck in paused state after checkpoint", "hard_neg_en"),
    ("docker", "Ошибка Docker: повреждён слой overlay2 после сбоя питания на ноде ci-runner-04", "hard_neg_ru"),
    ("elasticsearch", "ERROR: MapperParsingException: failed to parse field latency_ms as long (got object)", "hard_neg_en"),
    ("elasticsearch", "CRITICAL: ClusterBlockException: license expired disabling cross-cluster replication", "hard_neg_en"),
    ("elasticsearch", "ERROR: SearchPhaseExecutionException: shard failed due to corrupted Lucene segments_8a", "hard_neg_en"),
    ("clickhouse", "ERROR: Code: 241 MEMORY_LIMIT_EXCEEDED? No: Code: 164 READONLY_SETTING profile locked", "hard_neg_en"),
    ("clickhouse", "CRITICAL: Code: 999 KEEPER_EXCEPTION session flap during distributed DDL ON CLUSTER", "hard_neg_en"),
    ("clickhouse", "Ошибка ClickHouse: TOO_MANY_SIMULTANEOUS_QUERIES на аналитической ноде ch-05", "hard_neg_ru"),
    ("mongodb", "ERROR: CursorNotFoundError during long-running aggregation batch on analytics shard", "hard_neg_en"),
    ("mongodb", "CRITICAL: WiredTiger cache eviction stuck after unindexed regex full collection scan", "hard_neg_en"),
    ("rabbitmq", "ERROR: ConsumerDeliveryAckTimeoutError: worker held unacked message longer than 30m", "hard_neg_en"),
    ("rabbitmq", "CRITICAL: Erlang VM distribution partition detected between rabbit@node1 and rabbit@node3", "hard_neg_en"),
    ("keycloak", "ERROR: PkceVerificationFailedError: code_challenge mismatch from mobile OAuth client", "hard_neg_en"),
    ("keycloak", "CRITICAL: LDAP federation sync failed with PartialResultsException timeout", "hard_neg_en"),
    ("vault", "ERROR: ShamirReconciliationError: invalid recovery key share submitted during rekey", "hard_neg_en"),
    ("vault", "CRITICAL: AuditDeviceBlockedError: syslog audit socket stalled halting all Vault writes", "hard_neg_en"),
    ("etcd", "ERROR: snapshot corruption checksum mismatch while restoring backup into member-02", "hard_neg_en"),
    ("zookeeper", "ERROR: DigestMismatchException between zxid epochs during follower sync", "hard_neg_en"),
    ("airflow", "ERROR: TriggererProcessCrashError: async deferrable sensor leaked aiohttp sockets", "hard_neg_en"),
    ("prometheus", "ERROR: AlertmanagerClusterGossipTimeoutError splitting notification deduplication ring", "hard_neg_en"),
    ("terraform", "ERROR: DriftDetectedError: manually modified IAM trust policy conflicts with plan", "hard_neg_en"),
    ("nodejs", "ERROR: OpenSSL ERR_OSSL_EVP_UNSUPPORTED building legacy webpack bundle on Node 20", "hard_neg_en"),
    ("ssh", "ERROR: Kerberos GSSAPI ticket expired forwarding SSH agent to prod bastion", "hard_neg_en"),
    # Informational / near-miss ops queries (EN + RU)
    ("postgresql", "How do I configure pg_stat_statements track_planning for slow SELECT queries?", "near_miss_en"),
    ("postgresql", "Как правильно настроить партиционирование таблицы orders по месяцам в PostgreSQL 16?", "near_miss_ru"),
    ("kafka", "What is the recommended cleanup.policy=compact retention strategy for user profiles?", "near_miss_en"),
    ("redis", "Difference between volatile-lru and allkeys-lfu eviction policies in Redis 7", "near_miss_en"),
    ("kubernetes", "How to configure topologySpreadConstraints for multi-AZ stateless deployments?", "near_miss_en"),
    ("nginx", "Как настроить rate limiting по JWT claim в Nginx Ingress Controller?", "near_miss_ru"),
    ("docker", "Best practices for multi-stage Dockerfile layer caching in GitHub Actions", "near_miss_en"),
    ("prometheus", "How to calculate 99th percentile latency using histogram_quantile over 5m window?", "near_miss_en"),
    ("clickhouse", "Как выбрать ORDER BY ключ для таблицы логов в ClickHouse MergeTree?", "near_miss_ru"),
    ("terraform", "How to migrate remote state from local backend to encrypted S3 with DynamoDB lock?", "near_miss_en"),
]

# Realistic EN/RU incident logs WITHOUT explicit service name in text (tests service-dropout robustness).
_EVAL_POS_NO_SERVICE_HINT: list[tuple[str, str]] = [
    ("FATAL: remaining connection slots are reserved for non-replication superuser connections", "postgresql_pool_exhaustion.md"),
    ("ERROR: deadlock detected (SQLSTATE 40P01) while updating rows", "postgresql_deadlock_detected.md"),
    ("OOM command not allowed when used memory > 'maxmemory'", "redis_oom_maxmemory.md"),
    ("java.lang.OutOfMemoryError: GC overhead limit exceeded", "jvm_gc_overhead_limit_exceeded.md"),
    ("sun.security.validator.ValidatorException: PKIX path building failed: unable to find valid certification path", "jvm_pkix_path_building_failed.md"),
    ("E11000 duplicate key error index dup key: { : null }", "mongodb_e11000_duplicate_key_null.md"),
    ("mvcc: database space exceeded", "etcd_cluster_database_space_exceeded.md"),
    ("SQLSTATE[HY000]: General error: 2006 server has gone away", "mysql_error_2006_gone_away.md"),
    ("ERROR 1153 (08S01): Got a packet bigger than 'max_allowed_packet' bytes", "mysql_max_allowed_packet.md"),
    ("kex_exchange_identification: read: Connection reset by peer", "ssh_kex_connection_reset.md"),
    ("WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!", "ssh_remote_host_key_changed.md"),
    ("Error acquiring the state lock: ConditionalCheckFailedException", "terraform_state_lock_error.md"),
    ("HTTP 413 Request Entity Too Large while uploading payload", "nginx_413_request_entity_too_large.md"),
    ("HTTP 504 Gateway Time-out returned to clients", "nginx_504_gateway_timeout.md"),
    ("Back-off restarting failed container; CrashLoopBackOff with empty logs", "kubernetes_crashloop_no_logs.md"),
    ("Pod stuck in ImagePullBackOff or ErrImagePull status", "kubernetes_image_pull_backoff.md"),
    ("worker_connections are not enough", "nginx_worker_connections_not_enough.md"),
    ("FATAL ERROR: Reached heap limit Allocation failed - JavaScript heap out of memory", "nodejs_javascript_heap_oom.md"),
    ("ERROR: invalid signature: CommitFailedException: group rebalance timeout", "kafka_rebalance_timeout.md"),
    ("CRITICAL: alarm handler: memory alarm raised on basic.publish", "rabbitmq_memory_alarm.md"),
]

_NOISE_PREFIXES = (
    "2026-12-26 10:12:34.123 ERROR [worker-1] ",
    "2026-12-26T08:45:01Z CRITICAL prod-node-03 ",
    "ERROR ",
    "FATAL: ",
    "",
)

_SECTION_RE = re.compile(r"^##\s+(.+)$", re.MULTILINE)


def _build_known_runbook_tokens(runbooks_dir: Path) -> set[str]:
    """Derive distinctive keyword phrases from ALL runbook filenames and titles."""
    phrases: set[str] = set()
    for path in runbooks_dir.glob("*.md"):
        stem_tokens = [tok for tok in path.stem.lower().split("_") if len(tok) >= 4 and tok not in _STOP_WORDS]
        if len(stem_tokens) >= 2:
            phrases.add(" ".join(stem_tokens[:2]))
            phrases.add(" ".join(stem_tokens[-2:]))
        for tok in stem_tokens:
            if len(tok) >= 8 or any(char.isdigit() for char in tok):
                phrases.add(tok)

        text = path.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            if line.startswith("# "):
                cleaned = re.sub(r"[^a-z0-9\s_.-]+", " ", line.removeprefix("# ").lower())
                words = [word for word in cleaned.split() if len(word) >= 4 and word not in _STOP_WORDS]
                for idx in range(len(words) - 1):
                    phrases.add(f"{words[idx]} {words[idx + 1]}")
                break
    return phrases


def _matches_known_runbook(text: str, known_phrases: set[str]) -> bool:
    low = text.lower()
    return any(phrase in low for phrase in known_phrases)


def _split_loghub_train_eval(
    target_dir: Path,
    known_phrases: set[str],
    max_train_per_source: int = 120,
    max_eval_per_source: int = 3,
) -> tuple[list[dict], list[dict]]:
    """Use first 85% of each Loghub file for training and hold out last 15% strictly for eval."""
    target_dir.mkdir(parents=True, exist_ok=True)
    train_records: list[dict] = []
    eval_records: list[dict] = []
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        for name, rel_path in LOGHUB_DATASETS:
            local_file = target_dir / f"{name}_2k.log"
            if not local_file.exists():
                url = f"{LOGHUB_BASE}/{rel_path}"
                try:
                    resp = client.get(url)
                    if resp.status_code == 200 and resp.text.strip():
                        local_file.write_text(resp.text, encoding="utf-8", errors="ignore")
                    else:
                        continue
                except httpx.HTTPError as exc:
                    print(f"[loghub] error {name}: {exc}")
                    continue

            lines = [
                line.strip()
                for line in local_file.read_text(encoding="utf-8", errors="ignore").splitlines()
                if len(line.strip()) >= 20
            ]
            split_idx = int(len(lines) * 0.85)
            train_slice, eval_slice = lines[:split_idx], lines[split_idx:]

            for target_list, pool_lines, cap, split_name in (
                (train_records, train_slice, max_train_per_source, "ood_log"),
                (eval_records, eval_slice, max_eval_per_source, "ood_log_unseen"),
            ):
                err_lines = [
                    line for line in pool_lines
                    if any(tok in line.lower() for tok in ("error", "fail", "warn", "timeout", "refused", "exception"))
                ]
                chosen_pool = err_lines if len(err_lines) >= cap else pool_lines
                step = max(1, len(chosen_pool) // max(1, cap))
                for line in chosen_pool[::step][:cap]:
                    if _matches_known_runbook(line, known_phrases):
                        continue
                    target_list.append(
                        {
                            "log": line[:400],
                            "service": name.lower(),
                            "label": 0,
                            "source": f"loghub:{name}:{split_name}",
                            "kind": split_name,
                            "name": f"Loghub unseen {name}: {line[:40]}",
                        }
                    )
    return train_records, eval_records


def filter_stackexchange_nearmiss(target_file: Path, known_phrases: set[str], pagesize: int = 35) -> list[dict]:
    """Load cached or fetch StackExchange near-miss questions filtered against ALL 100 runbooks."""
    raw_items: list[dict] = []
    if target_file.exists():
        raw_items = json.loads(target_file.read_text(encoding="utf-8"))
        print(f"[stackexchange] loaded {len(raw_items)} cached questions from {target_file}")
    else:
        with httpx.Client(timeout=20.0) as client:
            for service, tag in STACK_TAGS:
                try:
                    resp = client.get(
                        "https://api.stackexchange.com/2.3/questions",
                        params={"order": "desc", "sort": "votes", "tagged": tag, "site": "stackoverflow", "pagesize": pagesize},
                    )
                    if resp.status_code != 200:
                        continue
                    data = resp.json()
                    for item in data.get("items") or []:
                        title = str(item.get("title") or "").strip()
                        if len(title) >= 15:
                            raw_items.append({"log": title, "service": service, "label": 0, "source": f"stackoverflow:{tag}", "kind": "near_miss"})
                    time.sleep(max(0.25, float(data.get("backoff") or 0)))
                except httpx.HTTPError as exc:
                    print(f"[stackexchange] error {tag}: {exc}")
        target_file.parent.mkdir(parents=True, exist_ok=True)
        target_file.write_text(json.dumps(raw_items, ensure_ascii=False, indent=2), encoding="utf-8")

    filtered = [item for item in raw_items if not _matches_known_runbook(str(item.get("log") or ""), known_phrases)]
    print(f"[stackexchange] kept {len(filtered)}/{len(raw_items)} after 100-runbook contamination filter")
    return filtered


def build_hard_negatives() -> tuple[list[dict], list[dict]]:
    """Return disjoint (train_hard_negs, eval_hard_negs) on known services without runbooks."""
    train_negs = [
        {
            "log": log_text,
            "service": service,
            "label": 0,
            "sample_weight": 3.0,
            "source": f"hard_neg_train:{service}",
            "kind": "hard_negative_known_service",
        }
        for service, log_text in _TRAIN_HARD_NEGATIVES
    ]
    eval_negs = [
        {
            "log": log_text,
            "service": service,
            "label": 0,
            "source": f"hard_neg_eval:{service}",
            "kind": kind,
            "name": f"[{kind}] {service}: {log_text[:45]}",
        }
        for service, log_text, kind in _EVAL_HARD_NEGATIVES
    ]
    return train_negs, eval_negs


def build_runbook_positives(runbooks_dir: Path) -> tuple[list[dict], list[dict]]:
    """Generate disjoint (train_positives, eval_positives) from the 100 runbooks."""
    train_records: list[dict] = []
    eval_records: list[dict] = []
    for path_idx, path in enumerate(sorted(runbooks_dir.glob("*.md"))):
        text = path.read_text(encoding="utf-8", errors="ignore")
        service = path.stem.split("_")[0].lower()
        title = ""
        for line in text.splitlines():
            if line.startswith("# "):
                title = line.removeprefix("# ").replace("Title:", "").strip()
                break

        candidates: list[str] = []
        if title:
            candidates.append(title)
            candidates.append(f"{service} {title}")

        sections = _SECTION_RE.split(text)
        for idx in range(1, len(sections) - 1, 2):
            heading = sections[idx].lower()
            body = sections[idx + 1]
            if any(key in heading for key in ("symptom", "overview", "root cause", "description")):
                for raw_line in body.splitlines():
                    cleaned = raw_line.strip().lstrip("-*0123456789.) ").replace("`", "").strip()
                    if 18 <= len(cleaned) <= 220 and not cleaned.startswith("#") and not cleaned.startswith("```"):
                        candidates.append(cleaned)

        unique_candidates = list(dict.fromkeys(candidates))[:12]
        # Hold out one distinct symptom line for adversarial eval on ~half of the runbooks
        if len(unique_candidates) >= 4 and path_idx % 2 == 0:
            held_out = unique_candidates.pop(2)
            eval_records.append(
                {
                    "log": f"2026-12-27T09:15:00Z ERROR [{service}] {held_out}",
                    "service": service,
                    "expected_source": path.name,
                    "label": 1,
                    "source": f"runbook_eval:{path.name}",
                    "kind": "pos_unseen_symptom",
                    "name": f"[pos] {path.name}",
                }
            )

        for idx, cand in enumerate(unique_candidates):
            prefix = _NOISE_PREFIXES[idx % len(_NOISE_PREFIXES)]
            # Controlled conservative service-dropout on distinct symptom lines (avoid dropping on short/ambiguous titles).
            drop_service = idx >= 2 and (idx % 4 == 0)
            train_text = cand
            if drop_service and train_text.lower().startswith(f"{service} "):
                train_text = train_text[len(service) + 1 :].lstrip()
            train_records.append(
                {
                    "log": f"{prefix}{train_text}",
                    "service": None if drop_service else service,
                    "expected_source": path.name,
                    "label": 1,
                    "source": f"runbook:{path.name}",
                    "kind": "runbook_positive_no_svc" if drop_service else "runbook_positive",
                }
            )

        if title:
            ru_variants = [
                f"Ошибка в сервисе {service}: {title}",
                f"Сбой {service}, проблема: {title}",
                f"Алерт по {service}: {title}",
                f"Инцидент в проде ({service}) — {title}",
                f"Сервис {service} упал с ошибкой: {title}",
            ]
            for ru_text in ru_variants:
                train_records.append(
                    {
                        "log": ru_text,
                        "service": service,
                        "expected_source": path.name,
                        "label": 1,
                        "source": f"runbook_ru:{path.name}",
                        "kind": "runbook_positive_ru",
                    }
                )
            words = title.split()
            for word_idx, word in enumerate(words):
                if len(word) >= 6 and word.isalpha():
                    transposed = words.copy()
                    transposed[word_idx] = word[:2] + word[3] + word[2] + word[4:]
                    train_records.append(
                        {
                            "log": f"{service} {' '.join(transposed)}",
                            "service": service,
                            "expected_source": path.name,
                            "label": 1,
                            "source": f"runbook_typo:{path.name}",
                            "kind": "runbook_positive_typo",
                        }
                    )
                    break
    return train_records, eval_records


def main() -> None:
    """Build clean training pool JSONL and balanced held-out adversarial evaluation JSON."""
    project_root = Path(settings.project_root)
    external_dir = project_root / "data" / "external"
    runbooks_dir = Path(settings.runbooks_dir)

    known_phrases = _build_known_runbook_tokens(runbooks_dir)
    print(f"[filter] built {len(known_phrases)} runbook phrases across {len(list(runbooks_dir.glob('*.md')))} runbooks")

    loghub_train, loghub_eval = _split_loghub_train_eval(external_dir / "loghub", known_phrases)
    so_train = filter_stackexchange_nearmiss(external_dir / "stackoverflow_nearmiss.json", known_phrases)
    hard_neg_train, hard_neg_eval = build_hard_negatives()
    pos_train, pos_eval = build_runbook_positives(runbooks_dir)

    # Explicit service_mismatch negatives (correct-sounding error paired with wrong-service runbook context).
    _mismatch_pairs = [
        ("redis", "ConnectionError: Error 111 connecting to cache host. Connection refused."),
        ("postgresql", "OperationalError: connection refused while reaching primary DB host"),
        ("kafka", "TimeoutException: Failed to update metadata after 60000 ms"),
        ("elasticsearch", "ConnectException: Connection refused on search cluster port"),
        ("mongodb", "ServerSelectionTimeoutError: connection reset by peer"),
        ("rabbitmq", "AMQPConnectionError: Connection reset by peer during heartbeat"),
        ("nginx", "upstream prematurely closed connection while reading response header"),
        ("docker", "Error response from daemon: connection refused to registry"),
    ]
    mismatch_train = [
        {
            "log": f'HTTP 500 (42.1 ms): {{"ok":false,"error":"{msg}"}}',
            "service": svc,
            "wrong_service_pair": True,
            "label": 0,
            "sample_weight": 2.0,
            "source": f"mismatch_train:{svc}",
            "kind": "service_mismatch_neg",
        }
        for svc, msg in _mismatch_pairs
    ]

    # Add generic HTTP/JSON/timestamp wrappers on ~25% of positives AND hard negatives to close train/serve skew.
    wrapped_pos: list[dict] = []
    for idx, row in enumerate(pos_train):
        if idx % 4 == 0 and row.get("service"):
            escaped = str(row["log"]).replace('"', "'")
            wrapped_pos.append(
                {
                    **row,
                    "log": f'HTTP 500 (38.4 ms): {{"ok":false,"error":"{escaped}"}}',
                    "kind": f"{row.get('kind', 'pos')}_wrapped",
                }
            )
    wrapped_hard_neg = [
        {
            **row,
            "log": f'HTTP 500 (35.0 ms): {{"ok":false,"error":"{str(row["log"]).replace(chr(34), chr(39))}"}}',
            "kind": "hard_neg_wrapped",
        }
        for row in hard_neg_train[::2]
    ]

    # Structural same-service / different-root-cause sibling negatives (no held-out eval strings!).
    by_service: dict[str, list[tuple[str, str]]] = {}
    for path in sorted(runbooks_dir.glob("*.md")):
        svc = path.stem.split("_")[0].lower()
        title = ""
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("# "):
                title = line.removeprefix("# ").replace("Title:", "").strip()
                break
        if title:
            by_service.setdefault(svc, []).append((path.name, title))

    sibling_negs: list[dict] = []
    for svc, items in sorted(by_service.items()):
        if len(items) < 2:
            continue
        for idx, (src_name, title) in enumerate(items):
            sibling_name = items[(idx + 1) % len(items)][0]
            # Emit both known-service and service=None sibling collision negatives.
            for drop_svc in (False, True):
                sibling_negs.append(
                    {
                        "log": title,
                        "service": None if drop_svc else svc,
                        "forced_source": sibling_name,
                        "label": 0,
                        "sample_weight": 2.0,
                        "source": f"sibling_neg:{src_name}->{sibling_name}",
                        "kind": "sibling_same_service_no_svc" if drop_svc else "sibling_same_service",
                    }
                )

    # Weight hard negatives via sample_weight=3.0 (no literal row duplication across CV folds)
    combined_train = (
        pos_train
        + wrapped_pos
        + loghub_train
        + so_train
        + hard_neg_train
        + wrapped_hard_neg
        + mismatch_train
        + sibling_negs
    )
    train_path = external_dir / "jev_training_pool.jsonl"
    train_path.parent.mkdir(parents=True, exist_ok=True)
    with train_path.open("w", encoding="utf-8") as handle:
        for row in combined_train:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    pos_no_svc_eval = [
        {
            "log": log_text,
            "service": None,
            "expected_source": expected_file,
            "label": 1,
            "source": f"runbook_no_svc_eval:{expected_file}",
            "kind": "pos_no_service_hint",
            "name": f"[no_svc] {expected_file}",
        }
        for log_text, expected_file in _EVAL_POS_NO_SERVICE_HINT
    ]

    adversarial_eval = pos_eval + pos_no_svc_eval + hard_neg_eval + loghub_eval
    eval_path = project_root / "data" / "jev_adversarial_eval.json"
    eval_path.write_text(json.dumps(adversarial_eval, ensure_ascii=False, indent=2), encoding="utf-8")

    dropout_count = sum(1 for row in pos_train if row.get("service") is None)
    print(
        f"Saved {len(combined_train)} train rows -> {train_path} "
        f"(pos={len(pos_train)} [service_dropout={dropout_count}], loghub={len(loghub_train)}, "
        f"so={len(so_train)}, hard_neg={len(hard_neg_train)}@w=3.0, sibling_neg={len(sibling_negs)}@w=2.0)"
    )
    print(
        f"Saved {len(adversarial_eval)} adversarial eval rows -> {eval_path} "
        f"(pos={len(pos_eval)}, pos_no_svc={len(pos_no_svc_eval)}, "
        f"hard_neg+nearmiss={len(hard_neg_eval)}, unseen_loghub={len(loghub_eval)})"
    )


if __name__ == "__main__":
    main()
