"""Tests for structural incident fingerprint extraction, compatibility, and policy."""

from src.agent.incident_fingerprint import (
    IncidentFingerprint,
    apply_fingerprint_policy,
    compare_fingerprints,
    derive_runbook_fingerprint,
    extract_incident_fingerprint,
    fingerprint_from_runbook_metadata,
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


def test_fingerprint_policy_setting_default_and_env_override(monkeypatch) -> None:
    assert settings.jev_fingerprint_policy == "lenient"
    monkeypatch.setenv("JEV_FINGERPRINT_POLICY", "strict")
    assert Settings().jev_fingerprint_policy == "strict"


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
