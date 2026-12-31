"""Build an expanded, strictly disjoint EN+RU hard paraphrase DEV suite for SRE-Jev v4.1.

Covers 40+ verified runbooks in ``data/runbooks/`` across the 5 core confusion clusters
(postgresql, redis, nginx, docker, kubernetes) plus breadth services (kafka, elasticsearch,
mongodb, rabbitmq, mysql, clickhouse, etcd, consul, vault, keycloak, zookeeper, linux,
dns, tls, airflow, haproxy, prometheus, jvm, nodejs, terraform, ssh).

STRICT ANTI-LEAKAGE:
- Asserts ZERO exact-text or normalized-text overlap against:
  1. ``benchmarks/results/hard_paraphrase_holdout.jsonl``
  2. ``data/jev_adversarial_eval.json``
  3. ``data/real_incidents_se.jsonl``
  4. ``data/benchmark_cases.json``
- Never touches any frozen holdout file.
- Combines newly authored realistic operator tickets with the original
  ``benchmarks/results/hard_paraphrase_dev.jsonl`` into
  ``benchmarks/results/hard_paraphrase_dev_expanded.jsonl``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from scripts.research.build_hard_paraphrase_suite import _check_strict

RUNBOOKS_DIR = Path("data/runbooks")
ORIG_DEV = Path("benchmarks/results/hard_paraphrase_dev.jsonl")
HOLDOUT = Path("benchmarks/results/hard_paraphrase_holdout.jsonl")
ADV = Path("data/jev_adversarial_eval.json")
SE = Path("data/real_incidents_se.jsonl")
BENCH = Path("data/benchmark_cases.json")
OUT_PATH = Path("benchmarks/results/hard_paraphrase_dev_expanded.jsonl")

_NORM_RE = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _NORM_RE.sub(" ", text.strip().lower())


# (service, runbook_source, en_ticket, ru_ticket) — 100% original phrasing, zero holdout overlap.
_EXTRA_PAIRS: list[tuple[str, str, str, str]] = [
    # --- PostgreSQL cluster (high confusion!) ---
    (
        "postgresql",
        "postgresql_pool_exhaustion.md",
        "New web workers keep failing to acquire a Postgres handle because the active backend count hit the ceiling.",
        "Новые воркеры приложения не могут взять коннект к Postgres: упёрлись в предел одновременных сессий.",
    ),
    (
        "postgresql",
        "postgresql_pool_exhaustion.md",
        "Checkout service alerts say Postgres refuses additional client logins until idle sessions are closed.",
        "Мониторинг биллинга пишет, что Postgres перестал впускать новые клиенты, пока не освободятся текущие подключения.",
    ),
    (
        "postgresql",
        "postgresql_deadlock_detected.md",
        "Two batch jobs updating the same order rows in opposite order keep killing one of the Postgres transactions.",
        "Два фоновых задания меняют одни и те же строки заказов в разном порядке, и Postgres откатывает одну транзакцию.",
    ),
    (
        "postgresql",
        "postgresql_deadlock_detected.md",
        "Payments write path fails intermittently when concurrent Postgres sessions wait on each other's locks.",
        "Периодически падает запись платежей: две сессии Postgres бесконечно ждут снятия блокировок друг друга.",
    ),
    (
        "postgresql",
        "postgresql_peer_auth_failed.md",
        "Running psql as root over the local socket fails because Postgres expects the matching operating system account.",
        "Запуск psql от root через локальный сокет не проходит: Postgres требует совпадения имени системной учётки и роли.",
    ),
    (
        "postgresql",
        "postgresql_permission_denied_schema_public.md",
        "After moving the database to Postgres 15, Flyway cannot create tables in the default schema anymore.",
        "После переезда на Postgres 15 миграции не могут создавать новые таблицы в базовой схеме.",
    ),
    (
        "postgresql",
        "postgresql_docker_shm_no_space.md",
        "Reporting queries with parallel workers crash in our Postgres container because shared memory segment is full.",
        "Аналитические запросы с параллелизмом валятся в контейнере Postgres из-за заполненного сегмента общей памяти.",
    ),
    (
        "postgresql",
        "postgresql_connection_refused_stale_pid.md",
        "Postgres refuses to start after an abrupt host reboot because an old lock file is still sitting in the data directory.",
        "Postgres не поднимается после жёсткой перезагрузки сервера: в каталоге данных остался старый файл блокировки процесса.",
    ),
    (
        "postgresql",
        "postgresql_role_does_not_exist.md",
        "A newly deployed microservice cannot log in to Postgres because the requested database account has not been created yet.",
        "Новый микросервис не может авторизоваться в Postgres: нужного пользователя ещё не завели в базе.",
    ),
    (
        "postgresql",
        "postgresql_sequence_out_of_sync.md",
        "Inserts fail with duplicate primary key values after a bulk CSV import into a Postgres table with serial IDs.",
        "После ручного импорта строк вставку в таблицу Postgres блокирует конфликт первичных ключей из-за отставшего счётчика.",
    ),
    (
        "postgresql",
        "postgresql_out_of_shared_memory_locks.md",
        "A massive multi-partition DDL job in Postgres fails complaining it cannot allocate enough lock table entries.",
        "Крупная миграция по партициям в Postgres падает: базе не хватает слотов в таблице блокировок в общей памяти.",
    ),
    # --- Redis cluster ---
    (
        "redis",
        "redis_oom_maxmemory.md",
        "Session storage writes are rejected by Redis because cached data filled up the configured RAM budget.",
        "Redis не даёт сохранять новые сессии: кэш полностью съел выделенную оперативку, а вытеснение выключено.",
    ),
    (
        "redis",
        "redis_oom_maxmemory.md",
        "Background workers cannot enqueue new cache entries in Redis once allocated memory hits the hard cap.",
        "Фоновые задачи получают отказ при записи в Redis, так как объём ключей достиг потолка памяти.",
    ),
    (
        "redis",
        "redis_wrongtype_operation.md",
        "Cache read crashes in Redis because the key already stores a sorted set while our code calls a string command.",
        "Чтение из Redis падает: по этому ключу лежит другой тип структуры, а код обращается как к обычной строке.",
    ),
    (
        "redis",
        "redis_wrongtype_operation.md",
        "After a schema change, Redis throws a type mismatch error when reading an existing hash key with GET.",
        "После обновления формата данных Redis ругается на несовместимый тип значения при попытке чтения ключа.",
    ),
    (
        "redis",
        "redis_misconf_rdb_snapshot.md",
        "Redis flipped into read-only mode because background persistence could not flush the snapshot file to disk.",
        "Redis перестал принимать любые записи: фоновая выгрузка снимка данных на диск закончилась ошибкой.",
    ),
    (
        "redis",
        "redis_misconf_rdb_snapshot.md",
        "Write commands to Redis fail after the disk hosting dump files ran low on space during snapshotting.",
        "Запись в Redis заблокирована после неудачной попытки сохранить резервный дамп на диск.",
    ),
    (
        "redis",
        "redis_docker_localhost_econnrefused.md",
        "The backend container keeps failing to reach Redis via loopback instead of using the Compose network hostname.",
        "Контейнер бэкенда стучится в Redis на свой локальный адрес вместо имени сервиса в сети Docker Compose.",
    ),
    (
        "redis",
        "redis_docker_localhost_econnrefused.md",
        "Our containerized worker cannot connect to Redis on 127.0.0.1 because Redis lives in a sibling container.",
        "Воркер в контейнере не видит Redis по локальному интерфейсу, так как кэш крутится в соседнем контейнере.",
    ),
    # --- Nginx cluster ---
    (
        "nginx",
        "nginx_413_request_entity_too_large.md",
        "Users uploading 25 MB PDFs get rejected by the edge proxy before the application server even sees the request.",
        "Загрузка крупных файлов обрывается на входном прокси Nginx ещё до передачи запроса на бэкенд.",
    ),
    (
        "nginx",
        "nginx_413_request_entity_too_large.md",
        "Avatar uploads over a few megabytes are dropped at Nginx due to the body size cap being too tight.",
        "Nginx не пропускает большие формы с вложениями, потому что превышен настроенный лимит размера тела запроса.",
    ),
    (
        "nginx",
        "nginx_502_bad_gateway.md",
        "Traffic through Nginx suddenly gets bad gateway replies because the backend process stopped accepting TCP connections.",
        "Клиенты получают плохой шлюз от Nginx: процесс приложения за ним перестал отвечать на соединения.",
    ),
    (
        "nginx",
        "nginx_502_bad_gateway.md",
        "Edge load balancer fails to talk to upstream workers after the app crashed mid-request.",
        "Nginx отдаёт ошибку шлюза, потому что апстрим-воркер закрыл соединение прямо во время обработки запроса.",
    ),
    (
        "nginx",
        "nginx_504_gateway_timeout.md",
        "Long-running report exports hang and Nginx cuts off the client because the upstream took past the wait limit.",
        "Тяжёлые отчёты отваливаются на стороне Nginx: бэкенд не успел вернуть ответ до истечения времени ожидания.",
    ),
    (
        "nginx",
        "nginx_504_gateway_timeout.md",
        "Slow downstream API calls cause Nginx to close proxied connections once the read window expires.",
        "Из-за медленного ответа бэкенда прокси Nginx обрывает клиентские запросы по таймауту чтения.",
    ),
    (
        "nginx",
        "nginx_403_directory_index_forbidden.md",
        "Opening the static assets root URL on Nginx returns forbidden because no index file exists and listing is disabled.",
        "При обращении к корневому каталогу статики Nginx отвечает запретом доступа: нет индексного файла и листинг выключен.",
    ),
    (
        "nginx",
        "nginx_bind_port_80_in_use.md",
        "Nginx fails on startup because another web server process is already holding the HTTP listening port.",
        "Nginx не стартует: нужный HTTP-порт уже занят другим запущенным веб-сервером.",
    ),
    (
        "nginx",
        "nginx_upstream_too_big_header.md",
        "Authenticated requests with large JWT cookies fail at Nginx because the upstream response headers overflowed the buffer.",
        "Авторизованные запросы с большими куками падают на Nginx: заголовки ответа от бэкенда не влезают в буфер.",
    ),
    (
        "nginx",
        "nginx_worker_connections_not_enough.md",
        "During traffic spikes Nginx drops incoming sockets because each worker exhausted its allowed concurrent connection count.",
        "В пик нагрузки Nginx теряет часть соединений: воркеры упёрлись в ограничение на число одновременных клиентов.",
    ),
    (
        "nginx",
        "nginx_502_unix_socket_failed.md",
        "Nginx cannot forward PHP requests because the configured backend unix socket file does not exist on disk.",
        "Nginx не может передать запросы в бэкенд: файл локального unix-сокета отсутствует по указанному пути.",
    ),
    (
        "nginx",
        "nginx_ssl_handshake_sni.md",
        "TLS negotiation fails between Nginx and an HTTPS client due to a missing or mismatched server name indication.",
        "Рукопожатие TLS на Nginx обрывается: клиент и сервер не сходятся по имени хоста в SNI.",
    ),
    # --- Docker cluster ---
    (
        "docker",
        "docker_exit_code_137.md",
        "The ETL worker container abruptly died after hitting its memory ceiling and getting killed by the host kernel.",
        "Контейнер обработки данных внезапно завершился: ядро прибило процесс из-за превышения лимита памяти.",
    ),
    (
        "docker",
        "docker_disk_space_out.md",
        "Docker builds fail mid-layer because old images and overlay layers filled up the host root volume.",
        "Сборка образов Docker падает: на хосте полностью кончилось место из-за старых слоёв и неиспользуемых контейнеров.",
    ),
    (
        "docker",
        "docker_port_already_allocated.md",
        "Starting a new container fails because the requested host port is already mapped by another running service.",
        "Новый контейнер не запускается: указанный порт на хосте уже проброшен к другому работающему сервису.",
    ),
    (
        "docker",
        "docker_socket_permission_denied.md",
        "A CI user cannot invoke docker ps because it lacks read and write access to the daemon unix socket.",
        "Пользователь CI не может выполнять команды Docker: нет прав доступа к локальному сокету демона.",
    ),
    (
        "docker",
        "docker_daemon_not_running.md",
        "Running docker compose up fails immediately because the background container engine service is stopped.",
        "Команды docker не выполняются: фоновый сервис демона Docker сейчас не запущен на машине.",
    ),
    (
        "docker",
        "docker_no_matching_manifest_arm64.md",
        "Pulling a database image on an Apple Silicon laptop fails because no ARM64 build exists in the registry manifest.",
        "Образ не скачивается на ноутбук с ARM-процессором: в манифесте реестра нет сборки под нужную архитектуру.",
    ),
    (
        "docker",
        "docker_push_access_denied.md",
        "CI pipeline fails while uploading a built image because the registry credentials lack push permission for that repo.",
        "Пайплайн не может отправить собранный образ в реестр: не хватает прав на запись в репозиторий.",
    ),
    # --- Kubernetes cluster ---
    (
        "kubernetes",
        "kubernetes_image_pull_backoff.md",
        "Freshly rolled-out pods stay stuck retrying to download the container image because the tag or auth secret is broken.",
        "Новые поды застряли в повторных попытках скачать образ: неверный тег либо нет доступа к приватному реестру.",
    ),
    (
        "kubernetes",
        "kubernetes_crashloop_oomkilled.md",
        "An API pod keeps restarting in Kubernetes every minute because its container exceeds the configured memory limit.",
        "Под сервиса постоянно перезапускается в Kubernetes: контейнер регулярно превышает заданный предел памяти.",
    ),
    (
        "kubernetes",
        "kubernetes_unbound_pvc.md",
        "Stateful database pod stays Pending because no persistent volume satisfies the claim storage class or size.",
        "Под базы данных висит в ожидании: запрошенный диск не может привязаться ни к одному доступному тому.",
    ),
    (
        "kubernetes",
        "kubernetes_node_not_ready.md",
        "Workloads were evicted from a worker node after the node stopped sending heartbeats to the cluster control plane.",
        "Кластер снял нагрузку с одной из нод: она перестала отправлять сигналы готовности в control plane.",
    ),
    (
        "kubernetes",
        "kubernetes_node_untolerated_taint.md",
        "New pods remain unscheduled in Kubernetes because every available node carries a taint the pod does not tolerate.",
        "Планировщик Kubernetes не может разместить поды: на доступных узлах стоят ограничения, которые не допущены в манифесте.",
    ),
    (
        "kubernetes",
        "kubernetes_kubectl_localhost_8080_refused.md",
        "CLI commands against the cluster fail because no kubeconfig is loaded and kubectl tries an insecure local port.",
        "Утилита kubectl не подключается к кластеру: не подхвачен конфиг, и запросы уходят на локальный порт 8080.",
    ),
    (
        "kubernetes",
        "kubernetes_evicted_ephemeral_storage.md",
        "Pods writing verbose local temp files get evicted from the node after crossing the ephemeral disk quota.",
        "Под выселен с узла Kubernetes из-за переполнения временного локального дискового пространства.",
    ),
    # --- Breadth across remaining covered SRE services ---
    (
        "kafka",
        "kafka_rebalance_timeout.md",
        "Kafka consumers keep dropping out of the group because slow batch processing exceeds the poll deadline.",
        "Консьюмеры Kafka постоянно вылетают из группы и запускают перебалансировку из-за слишком долгой обработки пачки.",
    ),
    (
        "kafka",
        "kafka_broker_not_available.md",
        "Producers fail on startup because none of the configured Kafka bootstrap brokers accept connections.",
        "Продюсер не может стартовать: ни один из указанных брокеров Kafka не доступен по сети.",
    ),
    (
        "kafka",
        "kafka_invalid_message_size.md",
        "Publishing a large JSON event to Kafka fails because the serialized payload exceeds the broker maximum message cap.",
        "Публикация крупного события в Kafka отклоняется: размер сообщения выше максимального лимита брокера.",
    ),
    (
        "kafka",
        "kafka_unknown_topic_or_partition.md",
        "Service logs show Kafka rejected reads because the requested topic name has not been created on the cluster.",
        "Сервис не может читать из Kafka: указанный топик отсутствует в кластере.",
    ),
    (
        "elasticsearch",
        "elasticsearch_unassigned_shards.md",
        "Elasticsearch cluster health stays yellow because replica shards cannot be allocated across the available nodes.",
        "Состояние кластера Elasticsearch жёлтое: часть реплик шардов не может распределиться по узлам.",
    ),
    (
        "elasticsearch",
        "elasticsearch_flood_stage_readonly.md",
        "Elasticsearch stopped accepting new log documents after disk usage passed the high-watermark threshold and locked indices.",
        "Elasticsearch перевёл индексы в режим только чтения из-за заполнения диска выше критической отметки.",
    ),
    (
        "elasticsearch",
        "elasticsearch_vm_max_map_count.md",
        "Elasticsearch node exits immediately during bootstrap because the Linux kernel virtual memory map limit is too low.",
        "Нода Elasticsearch падает при старте: на хосте занижен лимит ядра на число областей виртуальной памяти.",
    ),
    (
        "elasticsearch",
        "elasticsearch_circuit_breaker.md",
        "Heavy aggregation queries fail in Elasticsearch because in-flight memory tripped the parent safety limiter.",
        "Тяжёлые запросы агрегации в Elasticsearch отменяются защитным ограничителем памяти.",
    ),
    (
        "mongodb",
        "mongodb_connection_spike.md",
        "MongoDB starts refusing incoming drivers after open client sockets surged past the configured cap.",
        "MongoDB перестала принимать новые подключения из-за резкого всплеска числа открытых сокетов.",
    ),
    (
        "mongodb",
        "mongodb_econnrefused_27017.md",
        "App service cannot talk to MongoDB on its standard database port because the process is down or bound locally.",
        "Приложение не может достучаться до MongoDB на стандартном порту 27017: соединение отклоняется.",
    ),
    (
        "rabbitmq",
        "rabbitmq_memory_alarm.md",
        "RabbitMQ blocked every publisher connection after node RAM consumption crossed the configured watermark.",
        "RabbitMQ заморозил приём сообщений от издателей, так как потребление памяти узла перешло защитный порог.",
    ),
    (
        "rabbitmq",
        "rabbitmq_precondition_failed_inequivalent_arg.md",
        "Declaring a RabbitMQ queue fails because its durability or TTL settings differ from the queue already on the broker.",
        "Объявление очереди в RabbitMQ падает: параметры не совпадают с настройками уже созданной очереди.",
    ),
    (
        "rabbitmq",
        "rabbitmq_access_refused_guest.md",
        "Remote microservice cannot sign into RabbitMQ with the default guest credentials over a non-localhost interface.",
        "Удалённый сервис не может войти в RabbitMQ под дефолтной учёткой guest не с локального адреса.",
    ),
    (
        "mysql",
        "mysql_error_2006_gone_away.md",
        "Long-lived Python worker hits a broken MySQL link after the server closed an idle connection behind the scenes.",
        "Фоновый воркер теряет соединение с MySQL после долгого простоя: сервер сам закрыл неактивную сессию.",
    ),
    (
        "mysql",
        "mysql_lock_wait_timeout.md",
        "Order updates time out in MySQL because another open transaction held row locks for too long.",
        "Обновление записей в MySQL обрывается по таймауту ожидания блокировки строк другой транзакцией.",
    ),
    (
        "mysql",
        "mysql_max_allowed_packet.md",
        "Saving a huge binary blob into MySQL aborts because the query payload exceeds the maximum allowed packet limit.",
        "Запись крупного файла в MySQL падает: размер запроса превышает допустимый пакет сервера.",
    ),
    (
        "clickhouse",
        "clickhouse_memory_limit_exceeded.md",
        "Complex analytical JOIN in ClickHouse aborts because query execution tried to allocate beyond the per-query RAM cap.",
        "Большой аналитический запрос в ClickHouse прерывается: превышен лимит оперативной памяти на один запрос.",
    ),
    (
        "clickhouse",
        "clickhouse_readonly_replica.md",
        "Ingest jobs fail against a ClickHouse replica because it lost metadata sync and switched to read-only mode.",
        "Вставка логов в реплику ClickHouse падает: таблица перешла в режим только чтения.",
    ),
    (
        "etcd",
        "etcd_cluster_database_space_exceeded.md",
        "Kubernetes API rejects writes because the etcd key-value store hit its database storage quota alarm.",
        "Кластер не принимает изменения: хранилище etcd упёрлось в квоту размера базы и включило аварийную блокировку.",
    ),
    (
        "etcd",
        "etcd_context_deadline_exceeded.md",
        "Control-plane components fail calling etcd because disk latency or network lag caused requests to exceed the deadline.",
        "Обращения к etcd завершаются по истечении времени ожидания из-за задержек сети или медленного диска.",
    ),
    (
        "consul",
        "consul_raft_leader_election_failed.md",
        "Consul server cluster stalled because nodes lost quorum and cannot finish electing a Raft leader.",
        "Кластер Consul завис: узлы потеряли кворум и не могут завершить выборы нового лидера.",
    ),
    (
        "vault",
        "vault_sealed_error.md",
        "Secrets API requests fail after restarting Vault because the storage engine has not been unsealed yet.",
        "Сервис не может получить секреты после перезапуска Vault: хранилище всё ещё находится в запечатанном состоянии.",
    ),
    (
        "keycloak",
        "keycloak_invalid_redirect_uri_logout.md",
        "Users signing out via Keycloak hit an error page because the post-logout callback URL is not whitelisted on the client.",
        "При выходе из приложения Keycloak показывает ошибку неразрешённого адреса возврата.",
    ),
    (
        "zookeeper",
        "zookeeper_session_expired.md",
        "Distributed clients lose ephemeral locks because GC pauses prevented them from heartbeating to ZooKeeper in time.",
        "Клиенты теряют временные узлы и блокировки в ZooKeeper из-за просроченной сессии после длинной паузы.",
    ),
    (
        "linux",
        "linux_too_many_open_files.md",
        "High-concurrency server cannot accept more sockets because the process ran out of allowed file descriptors.",
        "Сервис перестал принимать новые подключения: процесс исчерпал лимит открытых файловых дескрипторов в ОС.",
    ),
    (
        "dns",
        "dns_kubernetes_cross_namespace_fqdn.md",
        "A pod cannot resolve a sibling service in another Kubernetes namespace using only the short service name.",
        "Под не может отрезолвить имя сервиса из соседнего namespace по короткому имени без полного домена.",
    ),
    (
        "ssl",
        "ssl_certificate_expired.md",
        "Browsers and internal clients reject HTTPS calls to our endpoint because the TLS certificate validity window ended.",
        "Клиенты перестали доверять HTTPS-соединению: истёк срок действия серверного сертификата.",
    ),
    (
        "airflow",
        "airflow_scheduler_heartbeat_timeout.md",
        "Scheduled DAGs stopped launching in Airflow because the scheduler loop froze and missed heartbeat updates.",
        "Задачи в Airflow перестали запускаться по расписанию: планировщик завис и перестал слать сигналы жизни.",
    ),
    (
        "haproxy",
        "haproxy_backend_servers_down.md",
        "HAProxy returns service unavailable to all traffic because every backend pool node failed health checks.",
        "HAProxy отвечает недоступностью сервиса: все серверы бэкенда выпали из пула по проверкам здоровья.",
    ),
    (
        "prometheus",
        "prometheus_scrape_deadline_exceeded.md",
        "Prometheus marks a heavy metrics target as down because collecting its /metrics page takes longer than the scrape timeout.",
        "Prometheus помечает таргет как недоступный: сбор страницы метрик не укладывается в заданный таймаут.",
    ),
    (
        "terraform",
        "terraform_state_lock_error.md",
        "Deployment pipeline cannot apply Terraform changes because a previous crashed run left the remote state locked.",
        "Деплой через Terraform не стартует: предыдущий упавший запуск оставил блокировку удалённого стейта.",
    ),
    (
        "ssh",
        "ssh_remote_host_key_changed.md",
        "Automated Ansible SSH login aborts after rebuilding a VM because the saved host fingerprint no longer matches.",
        "Подключение по SSH к пересозданному серверу обрывается: отпечаток ключа хоста не совпадает с сохранённым.",
    ),
]


def _load_forbidden_norms() -> set[str]:
    forbidden: set[str] = set()
    if HOLDOUT.exists():
        for line in HOLDOUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                forbidden.add(_norm(str(json.loads(line).get("raw_log") or "")))
    if ADV.exists():
        for rec in json.loads(ADV.read_text(encoding="utf-8")):
            forbidden.add(_norm(str(rec.get("log") or rec.get("raw_log") or "")))
    if SE.exists():
        for line in SE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                forbidden.add(_norm(str(json.loads(line).get("raw_log") or "")))
    if BENCH.exists():
        for rec in json.loads(BENCH.read_text(encoding="utf-8")):
            forbidden.add(_norm(str(rec.get("log") or rec.get("query") or "")))
    return forbidden


def main() -> None:
    forbidden = _load_forbidden_norms()
    rows: list[dict[str, Any]] = []
    # Preserve original hard_paraphrase_dev.jsonl verbatim first.
    if ORIG_DEV.exists():
        for line in ORIG_DEV.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    orig_count = len(rows)

    seen_norms = {_norm(str(r["raw_log"])) for r in rows}
    skipped_strict = 0
    added = 0

    rb_cache: dict[str, str] = {}
    for idx, (svc, rb, en_text, ru_text) in enumerate(_EXTRA_PAIRS, 1):
        rb_path = RUNBOOKS_DIR / rb
        assert rb_path.exists(), f"Missing runbook: {rb_path}"
        rb_cache.setdefault(rb, rb_path.read_text(encoding="utf-8"))
        for lang, text in (("en", en_text), ("ru", ru_text)):
            nt = _norm(text)
            assert nt not in forbidden, f"LEAKAGE DETECTED for {rb} ({lang}): {text}"
            assert nt not in seen_norms, f"Duplicate DEV text for {rb} ({lang}): {text}"
            seen_norms.add(nt)
            hit = bool(_check_strict(text, rb, svc, rb_cache))
            if hit:
                skipped_strict += 1
            rows.append(
                {
                    "id": f"ex_{idx:02d}_{lang}_dev",
                    "service": svc,
                    "runbook_source": rb,
                    "label": 1,
                    "lang": lang,
                    "source": f"expanded_dev_{lang}_ticket",
                    "strict_rule_hit": hit,
                    "raw_log": text,
                }
            )
            added += 1

    OUT_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    n_pos = sum(1 for r in rows if int(r["label"]) == 1)
    n_neg = len(rows) - n_pos
    n_rbs = len({r["runbook_source"] for r in rows if int(r["label"]) == 1})
    print(
        f"Wrote {OUT_PATH} | orig={orig_count}, added={added}, total={len(rows)} "
        f"({n_pos}+ / {n_neg}-, {n_rbs} unique runbooks, strict_hit_in_added={skipped_strict})"
    )


if __name__ == "__main__":
    main()
