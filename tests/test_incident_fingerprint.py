"""Tests for structural incident fingerprint extraction, compatibility, and policy."""

from src.agent.incident_fingerprint import (
    SIBLING_LOG_TEMPLATE_THRESHOLD,
    IncidentFingerprint,
    apply_fingerprint_policy,
    compare_fingerprints,
    derive_runbook_fingerprint,
    extract_incident_fingerprint,
    find_sibling_fingerprints,
    fingerprint_from_runbook_metadata,
    log_template_similarity,
)
from src.core.config import Settings, settings
from src.schemas.incident import IncidentReport


def test_extract_full_fingerprint_with_http_code_and_config_key() -> None:
    log = (
        'HTTP 500 (110.5 ms): {"ok":false,"error":"LockNotAvailable: canceling statement '
        'due to lock timeout on relation items"}'
    )
    fp = extract_incident_fingerprint(
        log,
        service="postgresql",
        telemetry={"probe_status": 500, "dep_errors_delta": {"order-svc": 1.0}},
        probe_facts={"config_drift": {"lock_timeout": {"current": "50"}}},
    )
    assert fp.service == "postgresql"
    assert fp.dependency == "order-svc"
    assert fp.http_code == 500
    assert fp.config_key == "lock_timeout"
    assert fp.error_class is not None
    assert fp.log_template is not None
    assert fp.is_complete()


def test_extract_partial_and_human_readable_input_does_not_fail() -> None:
    partial = extract_incident_fingerprint("ERROR: connection refused to redis", service="redis")
    assert partial.service == "redis"
    assert partial.error_class == "ECONNREFUSED" or partial.error_class == "connection_refused"
    assert partial.http_code is None

    human = extract_incident_fingerprint("Сервис недоступен, пользователи жалуются на ошибки", service=None)
    assert isinstance(human, IncidentFingerprint)
    assert human.to_dict()["service"] is None or isinstance(human.service, str)


def test_log_template_normalizes_variable_values() -> None:
    first = extract_incident_fingerprint(
        "2026-01-01 10:00:00 ERROR request_id=abc123 failed after 42 ms on host 10.0.0.1",
        service="nginx",
    )
    second = extract_incident_fingerprint(
        "2026-01-02 11:22:33 ERROR request_id=def456 failed after 99 ms on host 10.0.0.2",
        service="nginx",
    )
    assert first.log_template == second.log_template
    assert first.log_template is not None


def test_sibling_fingerprints_mismatch_on_config_key() -> None:
    lock = IncidentFingerprint(service="postgresql", error_class="lock_timeout", config_key="lock_timeout")
    statement = IncidentFingerprint(
        service="postgresql",
        error_class="statement_timeout",
        config_key="statement_timeout",
    )
    comparison = compare_fingerprints(lock, statement)
    assert comparison.status == "mismatch"
    assert comparison.mismatched_field == "config_key"


def test_service_mismatch_and_incomplete_statuses() -> None:
    incident = IncidentFingerprint(service="postgresql", error_class="lock_timeout", config_key="lock_timeout")
    other_service = IncidentFingerprint(service="redis", error_class="lock_timeout", config_key="lock_timeout")
    mismatch = compare_fingerprints(incident, other_service)
    assert mismatch.status == "mismatch"
    assert mismatch.mismatched_field == "service"

    incomplete = compare_fingerprints(IncidentFingerprint(service="postgresql"), incident)
    assert incomplete.status == "incomplete"

    missing_candidate = compare_fingerprints(incident, None)
    assert missing_candidate.status == "incomplete"


def test_fingerprint_policy_lenient_strict_off() -> None:
    incomplete = compare_fingerprints(IncidentFingerprint(service="postgresql"), None)
    assert apply_fingerprint_policy(incomplete, "lenient")[0] is True
    assert apply_fingerprint_policy(incomplete, "strict")[0] is False
    assert apply_fingerprint_policy(incomplete, "off") == (True, "off", "fingerprint gate disabled")

    mismatch = compare_fingerprints(
        IncidentFingerprint(service="postgresql", config_key="lock_timeout"),
        IncidentFingerprint(service="postgresql", config_key="statement_timeout"),
    )
    assert apply_fingerprint_policy(mismatch, "lenient")[0] is False
    assert apply_fingerprint_policy(mismatch, "off")[0] is True


def test_fingerprint_policy_matrix_for_complete_and_incomplete_sides() -> None:
    complete = IncidentFingerprint(
        service="postgresql",
        error_class="lock_timeout",
        config_key="lock_timeout",
    )
    incomplete = IncidentFingerprint(service="postgresql")
    incident_error_only = IncidentFingerprint(service="postgresql", error_class="lock_timeout")
    candidate_config_only = IncidentFingerprint(service="postgresql", config_key="statement_timeout")

    cases = [
        # (incident, candidate, strict_allowed, lenient_allowed)
        (complete, complete, True, True),
        (complete, incomplete, False, False),
        (incomplete, complete, False, False),
        (incomplete, incomplete, False, True),
        (complete, None, False, False),
        (incomplete, None, False, True),
        (incident_error_only, candidate_config_only, False, False),
    ]
    for incident, candidate, strict_allowed, lenient_allowed in cases:
        comparison = compare_fingerprints(incident, candidate)
        assert apply_fingerprint_policy(comparison, "strict")[0] is strict_allowed
        assert apply_fingerprint_policy(comparison, "lenient")[0] is lenient_allowed
        assert apply_fingerprint_policy(comparison, "off")[0] is True


def test_fingerprint_policy_off_allows_mismatch() -> None:
    mismatch = compare_fingerprints(
        IncidentFingerprint(service="postgresql", config_key="lock_timeout"),
        IncidentFingerprint(service="redis", config_key="maxclients"),
    )
    assert mismatch.status == "mismatch"
    assert apply_fingerprint_policy(mismatch, "off")[0] is True
    assert apply_fingerprint_policy(mismatch, "lenient")[0] is False
    assert apply_fingerprint_policy(mismatch, "strict")[0] is False


def test_fingerprint_policy_setting_default_and_env_override(monkeypatch) -> None:
    assert settings.jev_fingerprint_policy == "incomplete_to_assist"
    monkeypatch.setenv("JEV_FINGERPRINT_POLICY", "lenient")
    assert Settings().jev_fingerprint_policy == "lenient"


def test_runbook_fingerprint_derivation_and_metadata_preference() -> None:
    content = (
        "# Title: PostgreSQL lock_timeout too low\n\n## Symptoms\n"
        "- Service: `postgresql`\n- Error signature: `LockNotAvailable: lock timeout`\n"
    )
    derived = derive_runbook_fingerprint(content, source_file="postgresql_lock_timeout.md")
    assert derived.service == "postgresql"
    assert derived.config_key == "lock_timeout"

    explicit = fingerprint_from_runbook_metadata(
        {"service": "postgresql", "error_class": "lock_timeout", "config_key": "lock_timeout"},
        content,
        source_file="postgresql_lock_timeout.md",
    )
    assert explicit.config_key == "lock_timeout"
    assert explicit.error_class == "lock_timeout"


def test_noisy_snake_case_tokens_are_not_config_keys() -> None:
    log = (
        "git fetch_head failed while node_modules and style_1 were loaded; "
        "docker_ckan container restarted"
    )
    fp = extract_incident_fingerprint(log, service="git")
    assert fp.config_key is None
    assert fp.error_class is None


def test_known_config_key_still_extracted_from_prose() -> None:
    fp = extract_incident_fingerprint(
        "FATAL: LockNotAvailable: canceling statement due to lock timeout on relation items",
        service="postgresql",
    )
    assert fp.config_key == "lock_timeout"
    assert fp.error_class == "lock_timeout"


def test_error_class_canonicalization() -> None:
    assert extract_incident_fingerprint("connect ECONNREFUSED 127.0.0.1:6379", service="redis").error_class == "connection_refused"
    assert extract_incident_fingerprint("java.lang.OutOfMemoryError: Java heap space", service="jvm").error_class == "oom"
    assert extract_incident_fingerprint("ERROR: deadlock detected (SQLSTATE 40P01)", service="postgresql").error_class == "deadlock"
    assert extract_incident_fingerprint("WRONGTYPE Operation against a key", service="redis").error_class == "wrongtype"
    assert extract_incident_fingerprint("SSLError: certificate verify failed", service="python").error_class == "ssl_error"
    assert IncidentFingerprint.from_dict({"service": "jvm", "error_class": "OutOfMemoryError"}).error_class == "oom"


def test_http_code_prefers_reason_phrase_over_generic_http_code() -> None:
    fp = extract_incident_fingerprint(
        "How can I make Nginx return HTTP 503 when my proxied app server is down? "
        "Nginx returns a HTTP 502 Bad Gateway.",
        service="nginx",
    )
    assert fp.http_code == 502


def test_service_detection_prefers_telemetry_and_canonicalizes_aliases() -> None:
    telemetry_wins = extract_incident_fingerprint(
        "ERROR: connection refused to redis",
        service="redis",
        telemetry={"service": "postgresql"},
    )
    assert telemetry_wins.service == "postgresql"

    assert extract_incident_fingerprint("ERROR: connection refused", service="psql").service == "postgresql"
    assert extract_incident_fingerprint("ERROR: connection refused", service="postgres").service == "postgresql"
    assert extract_incident_fingerprint("ERROR: connection refused", service="k8s").service == "kubernetes"

    ambiguous = extract_incident_fingerprint("ERROR: redis and nginx both failing", service=None)
    assert ambiguous.service is None

    docker_daemon = extract_incident_fingerprint(
        "Docker-Compose can't connect to Docker Daemon\n"
        "I am getting an error message saying I can't connect to the docker daemon. "
        "I am running the version of Ubuntu 15.10.",
        service=None,
    )
    assert docker_daemon.service == "docker"


def test_service_detection_regressions_for_so_clean_cases() -> None:
    cases = [
        (
            "Docker-Compose can't connect to Docker Daemon\n"
            "I am getting an error message saying I can't connect to the docker daemon. "
            "I am running the version of Ubuntu 15.10.",
            "docker",
        ),
        (
            "Why redis can not set maximum open file\n"
            "1167:M 26 Apr 13:00:34.666 # You requested maxclients of 10000 requiring at least "
            "10032 max file descriptors. Redis can't set maximum open files to 10032 because of "
            "OS error: Operation not permitted. Current maximum open files is 4096. "
            "maxclients has been reduced to 4064 to compensate for low ulimit.",
            "linux",
        ),
        (
            "Kubernetes: expired certificate\n"
            "Our Kubernetes 1.6 cluster had certificates generated when the cluster was built. "
            "Unable to authenticate the request due to an error: "
            "[x509: certificate has expired or is not yet valid]",
            "ssl",
        ),
        (
            "Docker: Temporary failure resolving 'deb.debian.org'\n"
            "I have a Rails application that I want to deploy using Docker on an Ubuntu server. "
            "I want to view the nginx conf in its container.",
            "dns",
        ),
        (
            "Error connecting to kafka broker as a k8s pod on local machine\n"
            "I am creating kafka pods for my Apache Kafka broker in my k8s cluster locally. "
            "Node 1 disconnected.",
            "kafka",
        ),
        (
            "mongo Attempted to create a lock file on a read-only directory: /data/db\n"
            "The docker.service and containerd.service do not specify User= or Group=, so both "
            "must be running as root. My docker-compose file doesn't specify user.",
            "mongodb",
        ),
        (
            "Docker Swarm containers suddenly have nofile soft limit 1024 after docker upgrade\n"
            "After upgrading Docker on my Ubuntu 24.04 Servers, Swarm services suddenly inherit: "
            "Max open files: soft=1024, hard=524288. MongoDB, Redis, etc. suddenly throw file "
            "descriptor errors like too many open files on Mongo. Adding ulimits to stack YAML fixes it.",
            "linux",
        ),
        (
            "Testcontainer error: Could not find a valid Docker environment\n"
            "Why am I suddenly encountering this error when running the repository tests locally? "
            "ERROR DockerClientProviderStrategy - Could not find a valid Docker environment.",
            "docker",
        ),
    ]
    for log, expected_service in cases:
        fp = extract_incident_fingerprint(log, service=None)
        assert fp.service == expected_service, (expected_service, fp.service, log[:80])


def test_sibling_discriminator_blocks_wrong_jvm_sibling() -> None:
    incident = IncidentFingerprint(
        service="jvm",
        error_class="oom",
        log_template="java.lang.outofmemoryerror: java heap space",
    )
    gc_overhead = IncidentFingerprint(
        service="jvm",
        error_class="oom",
        log_template="jvm outofmemoryerror gc overhead limit exceeded",
    )
    heap_space = IncidentFingerprint(
        service="jvm",
        error_class="oom",
        log_template="jvm outofmemoryerror java heap space",
    )
    siblings = find_sibling_fingerprints(gc_overhead, [heap_space])
    assert siblings == [heap_space]

    wrong = compare_fingerprints(incident, gc_overhead, sibling_fingerprints=[gc_overhead, heap_space])
    assert wrong.status == "ambiguous"
    assert apply_fingerprint_policy(wrong, "lenient")[0] is False
    assert apply_fingerprint_policy(wrong, "strict")[0] is False
    assert apply_fingerprint_policy(wrong, "off")[0] is True

    right = compare_fingerprints(incident, heap_space, sibling_fingerprints=[gc_overhead, heap_space])
    assert right.status == "match"
    assert apply_fingerprint_policy(right, "lenient")[0] is True


def test_sibling_discriminator_blocks_wrong_nginx_sibling() -> None:
    unix_incident = IncidentFingerprint(
        service="nginx",
        error_class="bad_gateway",
        http_code=502,
        log_template="connect() to unix:/var/run/php-fpm.sock failed",
    )
    unix_socket = IncidentFingerprint(
        service="nginx",
        error_class="bad_gateway",
        http_code=502,
        log_template="nginx 502 bad gateway on php-fpm unix socket",
    )
    bad_gateway = IncidentFingerprint(
        service="nginx",
        error_class="bad_gateway",
        http_code=502,
        log_template="nginx 502 bad gateway",
    )
    siblings = [unix_socket, bad_gateway]

    assert log_template_similarity(unix_incident.log_template, unix_socket.log_template) > SIBLING_LOG_TEMPLATE_THRESHOLD
    assert compare_fingerprints(unix_incident, unix_socket, sibling_fingerprints=siblings).status == "match"
    assert compare_fingerprints(unix_incident, bad_gateway, sibling_fingerprints=siblings).status == "ambiguous"

    generic_incident = IncidentFingerprint(
        service="nginx",
        error_class="bad_gateway",
        http_code=502,
        log_template="nginx 502 bad gateway",
    )
    assert compare_fingerprints(generic_incident, bad_gateway, sibling_fingerprints=siblings).status == "match"
    assert compare_fingerprints(generic_incident, unix_socket, sibling_fingerprints=siblings).status == "ambiguous"


def test_sibling_discriminator_accepts_config_key_or_dependency() -> None:
    incident = IncidentFingerprint(
        service="postgresql",
        error_class="lock_timeout",
        config_key="lock_timeout",
    )
    candidate = IncidentFingerprint(
        service="postgresql",
        error_class="lock_timeout",
        config_key="lock_timeout",
    )
    sibling = IncidentFingerprint(
        service="postgresql",
        error_class="lock_timeout",
        config_key="statement_timeout",
    )
    assert compare_fingerprints(incident, candidate, sibling_fingerprints=[sibling]).status == "match"

    dependency_incident = IncidentFingerprint(
        service="nginx",
        dependency="postgresql",
        error_class="bad_gateway",
        http_code=502,
    )
    dependency_candidate = IncidentFingerprint(
        service="nginx",
        dependency="postgresql",
        error_class="bad_gateway",
        http_code=502,
    )
    dependency_sibling = IncidentFingerprint(
        service="nginx",
        dependency="redis",
        error_class="bad_gateway",
        http_code=502,
    )
    assert (
        compare_fingerprints(
            dependency_incident,
            dependency_candidate,
            sibling_fingerprints=[dependency_sibling],
        ).status
        == "match"
    )


def test_incident_report_serializes_fingerprint_and_probe_fields() -> None:
    report = IncidentReport(
        service_name="postgresql",
        error_signature="lock timeout",
        root_cause="lock_timeout too low",
        severity="HIGH",
        incident_fingerprint={"service": "postgresql", "config_key": "lock_timeout"},
        fingerprint_status="mismatch",
        probe_status="contradicted",
        probe_reason="contradict condition matched",
    )
    payload = report.model_dump()
    assert payload["incident_fingerprint"]["config_key"] == "lock_timeout"
    assert payload["fingerprint_status"] == "mismatch"
    assert payload["probe_status"] == "contradicted"
    assert payload["probe_reason"] == "contradict condition matched"
