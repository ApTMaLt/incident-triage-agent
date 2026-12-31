"""Build leak-free dev/holdout hard query suites where strict_rule (signature_matcher) misses.

Combines:
1. Real public StackOverflow posts from ``data/real_incidents_se.jsonl`` (zero runbook ID overlap),
   selecting ``strict_rule``-miss positives plus same-service hard negatives.
2. Tight same-service EN paraphrases and RU operator tickets across 5 confusion clusters
   (postgresql, redis, nginx, docker, kubernetes), tagged with actual ``strict_rule_hit``.

Writes:
- ``benchmarks/results/hard_paraphrase_dev.jsonl`` (for Step 3 Teacher drafting & ExemplarMemory seeding)
- ``benchmarks/results/hard_paraphrase_holdout.jsonl`` (strictly frozen for Step 4 4-mode evaluation)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.agent.signature_matcher import match_distinctive_signature

RUNBOOKS_DIR = Path("data/runbooks")
SE_DATASET_PATH = Path("data/real_incidents_se.jsonl")
OUT_DEV = Path("benchmarks/results/hard_paraphrase_dev.jsonl")
OUT_HOLDOUT = Path("benchmarks/results/hard_paraphrase_holdout.jsonl")

# Tight same-service classes: (service, runbook_source, dev_en, dev_ru, holdout_en, holdout_ru)
_CLUSTER_CASES: list[tuple[str, str, str, str, str, str]] = [
    (
        "postgresql",
        "postgresql_pool_exhaustion.md",
        "PostgreSQL started rejecting new backend sessions because every client connection slot is already occupied.",
        "Postgres перестал принимать новые подключения от приложения, все слоты клиентов заняты.",
        "Our API cannot open a fresh Postgres session — the server says all allowed client connections are taken.",
        "Сервис не может открыть новое соединение с БД PostgreSQL: достигнут лимит активных подключений.",
    ),
    (
        "postgresql",
        "postgresql_deadlock_detected.md",
        "Two concurrent Postgres transactions aborted after waiting on each other's row locks in a cycle.",
        "Две параллельные транзакции в Postgres взаимно заблокировали друг друга и одна была откатана.",
        "Postgres cancelled a checkout update because two database sessions formed a circular row-lock wait.",
        "Обновление заказа в PostgreSQL упало из-за циклической взаимной блокировки строк двумя транзакциями.",
    ),
    (
        "postgresql",
        "postgresql_peer_auth_failed.md",
        "Local psql login over Unix socket was rejected because the OS user name did not match the database role.",
        "Локальный вход в psql через сокет отклонён: системный пользователь не совпадает с ролью БД.",
        "Connecting locally to Postgres without host fails because socket authentication rejects the Linux account.",
        "Ошибка локального подключения к PostgreSQL через unix-сокет: проверка соответствия имени ОС и роли не прошла.",
    ),
    (
        "postgresql",
        "postgresql_permission_denied_schema_public.md",
        "After upgrading to Postgres 15, the application role can no longer create new tables in the default namespace.",
        "После обновления Postgres до 15 версии роль приложения не может создавать таблицы в схеме по умолчанию.",
        "A migration job on Postgres 15+ fails because the service account lacks CREATE privileges on the main schema.",
        "Миграция в PostgreSQL 15+ падает: у сервисной учётной записи нет прав на создание объектов в публичной схеме.",
    ),
    (
        "postgresql",
        "postgresql_docker_shm_no_space.md",
        "Parallel analytical queries in containerized Postgres crash because /dev/shm ran out of shared memory space.",
        "Параллельные запросы в Postgres внутри контейнера падают: закончилось разделяемое пространство /dev/shm.",
        "Postgres running in Docker aborts heavy joins because the container shared memory segment is too small.",
        "Тяжёлые SELECT с параллельными воркерами в Docker-контейнере Postgres завершаются ошибкой нехватки памяти в shm.",
    ),
    (
        "redis",
        "redis_oom_maxmemory.md",
        "Redis refused a SET write because memory usage reached the configured ceiling with no eviction policy.",
        "Redis отклоняет запись новых ключей: память упёрлась в лимит, политика вытеснения отключена.",
        "Writes into our Redis cache fail immediately since allocated RAM hit the upper cap and keys are not evicted.",
        "Кэш Redis не принимает новые данные из-за заполнения всей выделенной памяти без автоматического удаления старых ключей.",
    ),
    (
        "redis",
        "redis_wrongtype_operation.md",
        "Redis rejected a command because the caller treated an existing hash or list key as a plain string.",
        "Redis вернул ошибку типа: приложение пытается прочитать ключ другого типа данных как строку.",
        "A Redis lookup fails because the stored structure under that key does not match the command's data type.",
        "Команда к Redis завершилась сбоем из-за несовпадения типа значения по ключу.",
    ),
    (
        "redis",
        "redis_misconf_rdb_snapshot.md",
        "Redis stopped accepting all write operations after failing to persist a background RDB snapshot to disk.",
        "Redis перешёл в режим только чтения после неудачного сохранения фонового RDB-снимка на диск.",
        "Cache writes are blocked by Redis because saving the last point-in-time dump file to storage failed.",
        "Redis блокирует изменение ключей, так как не удалось записать последний дамп базы на диск.",
    ),
    (
        "redis",
        "redis_docker_localhost_econnrefused.md",
        "An app container cannot reach Redis on loopback inside its own network namespace in Docker Compose.",
        "Приложение в Docker-контейнере не может достучаться до Redis по адресу localhost внутри контейнера.",
        "Service inside Docker gets connection refused targeting 127.0.0.1:6379 instead of the Compose Redis alias.",
        "Внутри Docker-контейнера сервис получает отказ в соединении к Redis на локальном loopback-адресе.",
    ),
    (
        "nginx",
        "nginx_413_request_entity_too_large.md",
        "Nginx rejected a multipart file upload before reaching the backend because the request body exceeded the limit.",
        "Nginx отклонил загрузку большого файла ещё до бэкенда: превышен допустимый размер тела запроса.",
        "Large POST uploads are blocked at the Nginx reverse proxy due to the configured payload size ceiling.",
        "Обратный прокси Nginx не пропускает крупный POST-запрос на загрузку документа из-за ограничения размера тела.",
    ),
    (
        "nginx",
        "nginx_502_bad_gateway.md",
        "Nginx returned bad gateway responses because the upstream application server closed or refused the connection.",
        "Nginx отдаёт ошибку плохого шлюза: бэкенд-сервис закрыл или отклонил соединение.",
        "Reverse proxy clients hit gateway errors when Nginx could not get a valid response from the upstream process.",
        "Пользователи получают ошибку шлюза от Nginx: вышестоящий процесс приложения недоступен или оборвал связь.",
    ),
    (
        "nginx",
        "nginx_504_gateway_timeout.md",
        "Nginx aborted proxied requests because the backend service did not finish replying before the read deadline.",
        "Nginx прервал проксированный запрос: бэкенд не успел ответить за отведённое время ожидания.",
        "Slow report requests time out at the Nginx edge while waiting for the upstream API to send headers.",
        "На стороне прокси Nginx истекает таймаут ожидания ответа от медленного бэкенд-сервиса.",
    ),
    (
        "nginx",
        "nginx_worker_connections_not_enough.md",
        "Nginx stopped accepting incoming traffic under peak load because each worker exhausted its open connection limit.",
        "Под пиковой нагрузкой Nginx перестал принимать трафик: закончился лимит соединений у воркера.",
        "Nginx drops new client sockets during traffic spikes after saturating per-worker connection slots.",
        "Во время всплеска запросов воркеры Nginx исчерпали максимальное число одновременных подключений.",
    ),
    (
        "nginx",
        "nginx_upstream_too_big_header.md",
        "Nginx returned an error when proxying responses carrying oversized cookies or JWT headers from the backend.",
        "Nginx вернул ошибку при проксировании ответа из-за слишком большого заголовка с куками или JWT от бэкенда.",
        "Login responses fail at Nginx because upstream HTTP response headers exceed the configured proxy buffer.",
        "Авторизация падает на прокси Nginx: заголовки ответа от приложения не помещаются в буфер прокси.",
    ),
    (
        "docker",
        "docker_exit_code_137.md",
        "A Docker worker container was abruptly terminated by the kernel memory killer under a tight RAM limit.",
        "Контейнер воркера в Docker внезапно завершился из-за срабатывания системного OOM-киллера по лимиту памяти.",
        "Containerized batch job died suddenly with fatal signal 9 because cgroup RAM allocation ran out.",
        "Фоновый процесс в контейнере Docker был принудительно убит ядром из-за превышения лимита оперативной памяти.",
    ),
    (
        "docker",
        "docker_disk_space_out.md",
        "Docker build and container startup fail because the host disk partition filled up with old images and layers.",
        "Сборка и запуск контейнеров Docker падают: на диске хоста не осталось места из-за старых образов и слоёв.",
        "Daemon refuses to pull new container layers because storage backing /var/lib/docker is completely full.",
        "Демон Docker не может скачать слои нового образа: раздел диска с данными контейнеров полностью заполнен.",
    ),
    (
        "docker",
        "docker_port_already_allocated.md",
        "Starting a new Docker container fails because another process is already listening on the published host port.",
        "Новый контейнер Docker не стартует: публикуемый порт на хосте уже занят другим процессом.",
        "Compose startup aborts when trying to bind the exposed TCP port since another service already owns it.",
        "Запуск сервиса в Docker Compose обрывается: внешний порт хоста уже используется другим приложением.",
    ),
    (
        "kubernetes",
        "kubernetes_crashloop_oomkilled.md",
        "A Kubernetes pod keeps restarting repeatedly after hitting its container memory limit during peak processing.",
        "Под в Kubernetes постоянно перезапускается: контейнер упирается в лимит памяти под нагрузкой.",
        "Deployment replicas enter repeated restart backoff because kubelet detects memory exhaustion inside the pod.",
        "Реплики сервиса в Kubernetes уходят в цикл перезапусков из-за превышения лимита RAM внутри контейнера.",
    ),
    (
        "kubernetes",
        "kubernetes_image_pull_backoff.md",
        "Kubernetes leaves new pods pending because the cluster node cannot download the container image from the registry.",
        "Новые поды в Kubernetes зависают: узел кластера не может скачать образ контейнера из реестра.",
        "Rollout stalls because kubelet fails to retrieve the tagged container artifact due to missing registry access.",
        "Выкатка в Kubernetes остановилась: кластер не может загрузить нужный тег образа из container registry.",
    ),
    (
        "kubernetes",
        "kubernetes_evicted_ephemeral_storage.md",
        "Kubernetes forcefully evicted running pods after container writable logs consumed the node's temporary disk quota.",
        "Kubernetes принудительно выселил поды: логи и временные файлы превысили квоту локального диска.",
        "Workloads were kicked off the node by kubelet because scratch disk usage crossed the configured limit.",
        "Планировщик Kubernetes вытеснил работающий под из-за переполнения временного хранилища на узле.",
    ),
]


def _check_strict(text: str, runbook_source: str, service: str, rb_cache: dict[str, str]) -> bool:
    md = rb_cache.get(runbook_source, "")
    return match_distinctive_signature(text, md, service=service) if md else False


def build_suite() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rb_cache = {p.name: p.read_text(encoding="utf-8") for p in RUNBOOKS_DIR.glob("*.md")}
    dev_rows: list[dict[str, Any]] = []
    holdout_rows: list[dict[str, Any]] = []

    # 1. Curated tight same-service EN paraphrases & RU operator tickets (dev/holdout strictly disjoint).
    for idx, (svc, rb, dev_en, dev_ru, ho_en, ho_ru) in enumerate(_CLUSTER_CASES, start=1):
        for kind, lang, text, target in (
            ("en_paraphrase", "en", dev_en, dev_rows),
            ("ru_ticket", "ru", dev_ru, dev_rows),
            ("en_paraphrase", "en", ho_en, holdout_rows),
            ("ru_ticket", "ru", ho_ru, holdout_rows),
        ):
            target.append(
                {
                    "id": f"cl_{idx:02d}_{kind}_{'dev' if target is dev_rows else 'ho'}",
                    "source": kind,
                    "lang": lang,
                    "service": svc,
                    "runbook_source": rb,
                    "label": 1,
                    "raw_log": text,
                    "strict_rule_hit": _check_strict(text, rb, svc, rb_cache),
                }
            )

    # 2. Hard same-service negatives (pair each runbook query against a WRONG runbook of the SAME service).
    # Note: keep same-text wrong-runbook pairs strictly in HOLDOUT evaluation (in DEV, duplicating a positive
    # text as label=0 would poison ExemplarMemory by setting best_neg_sim == best_pos_sim on every query).
    by_svc: dict[str, list[str]] = {}
    for svc, rb, *_ in _CLUSTER_CASES:
        if rb not in by_svc.setdefault(svc, []):
            by_svc[svc].append(rb)
    for idx, (svc, rb, _dev_en, _dev_ru, ho_en, ho_ru) in enumerate(_CLUSTER_CASES, start=1):
        siblings = [other for other in by_svc[svc] if other != rb]
        wrong_rb = siblings[idx % len(siblings)]
        for kind, lang, text in (
            ("hard_neg_en", "en", ho_en),
            ("hard_neg_ru", "ru", ho_ru),
        ):
            holdout_rows.append(
                {
                    "id": f"hn_{idx:02d}_{kind}_ho",
                    "source": "same_service_hard_negative",
                    "lang": lang,
                    "service": svc,
                    "runbook_source": wrong_rb,
                    "label": 0,
                    "raw_log": text,
                    "strict_rule_hit": _check_strict(text, wrong_rb, svc, rb_cache),
                }
            )

    # 3. Real public StackOverflow strict_rule-miss positives + real same-service hard negatives (disjoint IDs).
    if SE_DATASET_PATH.exists():
        se_rows = [json.loads(line) for line in SE_DATASET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        se_pos_miss = [
            r for r in se_rows
            if r.get("label") == 1 and not _check_strict(r.get("raw_log", ""), r.get("runbook_source", ""), r.get("service", ""), rb_cache)
        ]
        se_neg_by_svc: dict[str, list[dict[str, Any]]] = {}
        for r in se_rows:
            if r.get("label") == 0:
                se_neg_by_svc.setdefault(str(r.get("service")), []).append(r)

        for i, r in enumerate(se_pos_miss):
            target = dev_rows if i % 2 == 0 else holdout_rows
            target.append(
                {
                    "id": f"so_pos_{r.get('question_id', i)}",
                    "source": "stackoverflow_real_strict_miss",
                    "lang": "en",
                    "service": r.get("service"),
                    "runbook_source": r.get("runbook_source"),
                    "label": 1,
                    "raw_log": r.get("raw_log", "")[:1200],
                    "strict_rule_hit": False,
                }
            )
        # Add 10 real same-service SO hard negatives per service (5 dev, 5 holdout -> 100 real hard negs).
        for svc, items in sorted(se_neg_by_svc.items()):
            for j, r in enumerate(items[:10]):
                target = dev_rows if j < 5 else holdout_rows
                # Compare against the first cluster runbook for that service (never ground truth).
                cand_rb = by_svc.get(svc, [""])[0]
                target.append(
                    {
                        "id": f"so_neg_{r.get('question_id', j)}",
                        "source": "stackoverflow_real_hard_negative",
                        "lang": "en",
                        "service": svc,
                        "runbook_source": cand_rb,
                        "label": 0,
                        "raw_log": r.get("raw_log", "")[:1200],
                        "strict_rule_hit": _check_strict(r.get("raw_log", ""), cand_rb, svc, rb_cache),
                    }
                )

    return dev_rows, holdout_rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def main() -> None:
    dev_rows, holdout_rows = build_suite()
    _write_jsonl(OUT_DEV, dev_rows)
    _write_jsonl(OUT_HOLDOUT, holdout_rows)
    for label, rows in (("DEV", dev_rows), ("HOLDOUT", holdout_rows)):
        pos = [r for r in rows if r["label"] == 1]
        neg = [r for r in rows if r["label"] == 0]
        pos_strict_hit = sum(1 for r in pos if r["strict_rule_hit"])
        neg_strict_fp = sum(1 for r in neg if r["strict_rule_hit"])
        print(
            f"{label:7s}: total={len(rows)} pos={len(pos)} (strict_hit={pos_strict_hit}, strict_MISS={len(pos)-pos_strict_hit}) "
            f"| neg={len(neg)} (strict_FP={neg_strict_fp})"
        )
    print(f"Wrote {OUT_DEV} and {OUT_HOLDOUT}")


if __name__ == "__main__":
    main()
