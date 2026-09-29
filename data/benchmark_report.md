# Отчет по результатам бенчмарка и тестирования сценариев инцидентов

- **Дата тестирования:** 2026-09-29 17:41:48
- **Модель LLM:** `qwen2.5-devops:7b` (Ollama GPU инференс)
- **Векторная модель:** `BAAI/bge-small-en-v1.5` / `BGE-M3` (FastEmbed CPU)
- **Хранилище регламентов:** `ChromaDB PersistentClient`
- **Средняя задержка отклика (E2E):** `223.46 сек`

## Таблица результатов сквозного тестирования

| ID | Сценарий сбоя | Сервис | Критичность | Найденный регламент (RAG) | Время | Статус |
|---|---|---|---|---|---|---|
| 1 | **PostgreSQL Connection Pool Exhaustion** | `postgresql` | `CRITICAL` | `postgresql_pool_exhaustion.md` | `84.4s` | ✅ PASS |
| 2 | **Kafka Consumer Group Rebalance Timeout** | `kafka` | `MEDIUM` | `kafka_rebalance_timeout.md` | `172.87s` | ✅ PASS |
| 3 | **JVM OutOfMemoryError Java Heap Space** | `jvm` | `MEDIUM` | `Base knowledge article: 'How to handle Java OutOfMemoryError: Java heap space'` | `115.15s` | ⚠️ WARN |
| 4 | **Nginx Upstream Connection Refused** | `nginx` | `MEDIUM` | `nginx_502_bad_gateway.md` | `301.23s` | ✅ PASS |
| 5 | **Docker Storage No Space Left On Device** | `docker` | `CRITICAL` | `docker_disk_space_out.md` | `443.67s` | ✅ PASS |

## Детализация сценариев и команд восстановления

### Сценарий 1: PostgreSQL Connection Pool Exhaustion
- **Сервис:** `postgresql`
- **Сигнатура ошибки:** `FATAL: remaining connection slots are reserved for non-replication superuser connections`
- **Root Cause:** The number of active backend client connections has reached or exceeded PostgreS...
- **Регламент:** `postgresql_pool_exhaustion.md`
- **Пример исполняемой команды:** `SELECT pid, usename, client_addr, state, query_start, age(clock_timestamp(), query_start) AS duration, query FROM pg_stat_activity WHERE state != 'idle' ORDER BY query_start ASC;`

### Сценарий 2: Kafka Consumer Group Rebalance Timeout
- **Сервис:** `kafka`
- **Сигнатура ошибки:** `CommitFailedException: Commit cannot be completed since the group has already rebalanced and assigned the partitions to another member`
- **Root Cause:** A consumer client took longer to process a batch of records than the configured ...
- **Регламент:** `kafka_rebalance_timeout.md`
- **Пример исполняемой команды:** `kafka-consumer-groups.sh --bootstrap-server localhost:9092 --describe --group customer-events-group`

### Сценарий 3: JVM OutOfMemoryError Java Heap Space
- **Сервис:** `jvm`
- **Сигнатура ошибки:** `java.lang.OutOfMemoryError: Java heap space`
- **Root Cause:** Insufficient heap space for JVM...
- **Регламент:** `Base knowledge article: 'How to handle Java OutOfMemoryError: Java heap space'`
- **Пример исполняемой команды:** `sudo systemctl start jvm`

### Сценарий 4: Nginx Upstream Connection Refused
- **Сервис:** `nginx`
- **Сигнатура ошибки:** `ConnectionRefusedError`
- **Root Cause:** Nginx acting as a reverse proxy or ingress controller received an invalid respon...
- **Регламент:** `nginx_502_bad_gateway.md`
- **Пример исполняемой команды:** `tail -n 50 /var/log/nginx/error.log | grep -E "connect\(\) failed|Connection reset"`

### Сценарий 5: Docker Storage No Space Left On Device
- **Сервис:** `docker`
- **Сигнатура ошибки:** `no space left on device`
- **Root Cause:** The storage partition hosting /var/lib/docker has reached 100% capacity due to u...
- **Регламент:** `docker_disk_space_out.md`
- **Пример исполняемой команды:** `df -hT /var/lib/docker`
