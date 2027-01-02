"""Tests for origin precedence, shorter TTL for teacher_expanded, and bounded exemplar expansion."""

import json
import sqlite3
from datetime import datetime, timedelta, timezone

import numpy as np

from src.core.config import Settings, settings
from src.jev.exemplar_expander import expand_exemplar_cluster
from src.jev.exemplar_memory import ExemplarMemory


def _unit(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=8).astype(np.float32)
    return v / float(np.linalg.norm(v))


def test_sqlite_legacy_migration_and_origin_precedence(tmp_path, monkeypatch):
    """Legacy SQLite DB gains origin='human_verified'; teacher negative cannot override human positive; shorter TTL applies."""
    fresh = Settings(_env_file=None)
    assert fresh.jev_teacher_expansion_enabled is False
    assert fresh.jev_teacher_expansion_ttl_days == 30

    monkeypatch.setattr(settings, "jev_exemplar_ttl_days", 0)
    monkeypatch.setattr(settings, "jev_teacher_expansion_ttl_days", 30)
    monkeypatch.setattr(settings, "jev_exemplar_sim_threshold", 0.90)

    # Create legacy table without origin column.
    db_path = tmp_path / "legacy_ex.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE exemplar_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE exemplars (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT UNIQUE NOT NULL,
            service TEXT,
            runbook_source TEXT NOT NULL,
            label INTEGER NOT NULL,
            sanitized_signature TEXT NOT NULL,
            embedding_blob BLOB NOT NULL,
            dim INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            source TEXT NOT NULL
        );
        """
    )
    vec = _unit(1)
    old_ts = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()
    conn.execute(
        "INSERT INTO exemplars (id, service, runbook_source, label, sanitized_signature, embedding_blob, dim, timestamp, source) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("legacy1", "postgresql", "pg_lock.md", 1, "lock_timeout", vec.astype("<f4").tobytes(), 8, old_ts, "human_feedback"),
    )
    conn.execute("INSERT INTO exemplar_meta (key, value) VALUES ('version', '1')")
    conn.execute("INSERT INTO exemplar_meta (key, value) VALUES ('embedding_model', ?)", (settings.embedding_model,))
    conn.execute("INSERT INTO exemplar_meta (key, value) VALUES ('embedding_dim', '8')")
    conn.commit()
    conn.close()

    mem = ExemplarMemory(path=db_path)
    try:
        assert len(mem) == 1
        # Add teacher_expanded negative with identical vector -> MUST NOT override human_verified positive!
        t_rec = mem.add(
            vec,
            runbook_source="pg_lock.md",
            label=0,
            service="postgresql",
            signature="synthetic negative",
            source="teacher_expansion",
            origin="teacher_expanded",
        )
        assert t_rec is not None and t_rec.origin == "teacher_expanded"
        match = mem.lookup(vec, detected_service="postgresql")
        assert match is not None
        assert match.best_pos_sim > 0.99
        assert match.best_neg_sim == 0.0

        # Strictly closer teacher_expanded negative moat (0.96) DOES block a weaker human_verified positive (0.91).
        orth = _unit(2)
        orth = orth - float(np.dot(orth, vec)) * vec
        orth = orth / float(np.linalg.norm(orth))
        q_sibling = 0.91 * vec + float(np.sqrt(1.0 - 0.91**2)) * orth
        moat_vec = 0.96 * q_sibling + float(np.sqrt(1.0 - 0.96**2)) * orth
        moat_rec = mem.add(
            moat_vec,
            runbook_source="pg_lock.md",
            label=0,
            service="postgresql",
            signature="statement_timeout moat",
            source="teacher_expansion",
            origin="teacher_expanded",
        )
        assert moat_rec is not None
        moat_match = mem.lookup(q_sibling, detected_service="postgresql")
        assert moat_match is not None
        assert 0.90 < moat_match.best_pos_sim < 0.92
        assert moat_match.best_neg_sim > moat_match.best_pos_sim
        mem.delete(moat_rec.id)

        # Age teacher record beyond 30 days -> expired while 45-day human record stays active!
        c2 = sqlite3.connect(str(db_path))
        c2.execute("UPDATE exemplars SET timestamp = ? WHERE id = ?", (old_ts, t_rec.id))
        c2.commit()
        c2.close()
        mem._init_sqlite_and_sync(force=True)
        assert len(mem) == 1
        _, rows = mem.list_records(include_expired=False)
        assert [r["id"] for r in rows] == ["legacy1"]
        assert rows[0]["origin"] == "human_verified"
    finally:
        mem.close()


def test_expand_exemplar_cluster_caps_sanitizes_and_handles_bad_json(tmp_path):
    mem = ExemplarMemory(path=tmp_path / "exp.json", embedding_dim=8)

    # Disabled by default.
    off = expand_exemplar_cluster(
        mem,
        cleaned_log="ERROR lock_timeout",
        service="postgresql",
        runbook_source="pg_lock.md",
        generate_fn=lambda *_a: "{}",
        embed_fn=lambda xs: [_unit(i).tolist() for i in range(len(xs))],
        enabled=False,
    )
    assert off.enabled is False and off.added_positives == 0 and off.added_negatives == 0

    # Caps at <= 4 positives and <= 3 negatives + redacts secrets.
    payload = json.dumps(
        {
            "positives": [f"token=supersecret999 lock timeout variant {i}" for i in range(10)],
            "sibling_negatives": [f"statement timeout sibling {i}" for i in range(8)],
        }
    )
    res = expand_exemplar_cluster(
        mem,
        cleaned_log="ERROR lock_timeout",
        service="postgresql",
        runbook_source="postgresql_lock_timeout.md [Раздел: Symptoms]",
        generate_fn=lambda *_a: payload,
        embed_fn=lambda xs: [_unit(10 + i).tolist() for i in range(len(xs))],
        enabled=True,
        normalize_entities=True,
    )
    assert res.added_positives == 4
    assert res.added_negatives == 3
    raw_saved = (tmp_path / "exp.json").read_text(encoding="utf-8")
    assert "supersecret999" not in raw_saved
    assert '"origin":"teacher_expanded"' in raw_saved

    # Malformed JSON degrades gracefully.
    bad = expand_exemplar_cluster(
        mem,
        cleaned_log="ERROR lock_timeout",
        service="postgresql",
        runbook_source="pg_lock.md",
        generate_fn=lambda *_a: "{not json",
        embed_fn=lambda xs: [],
        enabled=True,
    )
    assert bad.added_positives == 0 and bad.skipped_reason == "empty_or_malformed"
