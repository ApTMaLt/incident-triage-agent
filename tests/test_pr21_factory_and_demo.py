"""Config and dry-run smoke tests for PR #21 (incident_factory Loki/Alertmanager + demo_closed_loop)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

from scripts.demo_closed_loop import _http_json, build_dry_alertmanager_payload, build_loki_push_payload


def test_incident_factory_loki_and_alertmanager_configs_are_valid() -> None:
    compose = yaml.safe_load(Path("incident_factory/docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert "loki" in services
    assert "alertmanager" in services
    assert any("127.0.0.1:13100:3100" in p for p in services["loki"]["ports"])
    assert any("127.0.0.1:15433:5432" in p for p in services["postgres"]["ports"])
    assert any("127.0.0.1:16380:6379" in p for p in services["redis"]["ports"])

    loki_cfg = yaml.safe_load(Path("incident_factory/loki-config.yml").read_text(encoding="utf-8"))
    assert loki_cfg["auth_enabled"] is False
    assert loki_cfg["server"]["http_listen_port"] == 3100

    am_cfg = yaml.safe_load(Path("incident_factory/alertmanager.yml").read_text(encoding="utf-8"))
    url = am_cfg["receivers"][0]["webhook_configs"][0]["url"]
    assert "/api/v1/webhooks/alertmanager" in url


def test_demo_closed_loop_dry_run_and_payload_builders() -> None:
    push = build_loki_push_payload("billing-svc", "ERROR: boom", ts_ns=123)
    assert push["streams"][0]["stream"]["service"] == "billing-svc"
    assert push["streams"][0]["values"] == [["123", "ERROR: boom"]]

    am = build_dry_alertmanager_payload("billing-svc")
    assert am["alerts"][0]["labels"]["service"] == "billing-svc"

    proc = subprocess.run(
        [sys.executable, "scripts/demo_closed_loop.py", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    assert parsed["covered_step"]["runbook"] == "nginx_413_request_entity_too_large.md"


def test_http_json_handles_empty_204_response(monkeypatch) -> None:
    class _EmptyResp:
        status = 204

        def read(self) -> bytes:
            return b""

        def __enter__(self) -> _EmptyResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=0: _EmptyResp())
    status, body = _http_json("POST", "http://127.0.0.1:13100/loki/api/v1/push", {"streams": []})
    assert status == 204
    assert body == {}
