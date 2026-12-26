"""Hermetic unit tests for LogTemplateMiner and staged StackExchange runbook generation."""

import json

from scripts.mine_kaggle_to_runbooks import stage_runbook_draft
from src.mining.log_template_miner import LogTemplate, LogTemplateMiner


def test_log_template_miner_normalizes_and_filters_high_signal_errors():
    """Repeated errors with different timestamps/IPs/PIDs collapse into one template; info lines ignored."""
    miner = LogTemplateMiner()
    lines = [
        "2026-12-26 10:00:01 ERROR 10.0.0.1:5432 connection refused by upstream pid=101",
        "2026-12-26 10:01:02 ERROR 10.0.0.2:5432 connection refused by upstream pid=205",
        "2026-12-26 10:02:03 INFO block blk_1234567890 received successfully from node",
    ]
    templates = miner.mine_lines(lines, source_name="test.log", top_n=5)
    assert len(templates) == 1
    assert templates[0].count == 2
    assert "<TS>" in templates[0].template
    assert "<IP>" in templates[0].template
    assert "connection refused" in templates[0].search_query.lower()


def test_log_template_miner_reads_csv_column(tmp_path):
    """Miner supports Kaggle-style CSV logs with auto-detected log column."""
    csv_file = tmp_path / "kaggle_sample.csv"
    csv_file.write_text(
        "id,message\n"
        "1,FATAL: connection timeout reaching backend service\n"
        "2,FATAL: connection timeout reaching backend service\n"
        "3,INFO: health check passed ok\n",
        encoding="utf-8",
    )
    miner = LogTemplateMiner()
    templates = miner.mine_path(csv_file, top_n=5)
    assert len(templates) == 1
    assert templates[0].count == 2


def test_stage_runbook_draft_separates_clean_and_quarantine(tmp_path):
    """Clean drafts go to staging with trust metadata; destructive commands go to quarantine/."""
    template = LogTemplate(
        template="<TS> ERROR docker no space left on device",
        count=12,
        sample_line="2026-12-26 ERROR docker no space left on device",
        search_query="docker no space left device",
        source_name="docker.log",
    )
    question = {
        "question_id": 12345,
        "title": "Docker no space left on device",
        "link": "https://stackoverflow.com/questions/12345",
    }

    clean_entry = stage_runbook_draft(
        template=template,
        question=question,
        answer={"answer_id": 111, "score": 42, "body": "<p>Check disk:</p><pre><code>df -h</code></pre>"},
        output_dir=tmp_path / "staging",
    )
    assert clean_entry["quarantined"] is False
    assert clean_entry["source"] == "so_draft"
    assert clean_entry["verified"] is False
    assert len(clean_entry["content_sha256"]) == 64
    clean_text = (tmp_path / "staging" / clean_entry["filename"]).read_text(encoding="utf-8")
    assert "verified: false" in clean_text
    assert "source: so_draft" in clean_text
    assert "## Source" in clean_text

    risky_entry = stage_runbook_draft(
        template=template,
        question={**question, "question_id": 67890},
        answer={
            "answer_id": 222,
            "score": 10,
            "body": "<p>Wipe it:</p><pre><code>rm -rf /var/lib/docker</code></pre>",
        },
        output_dir=tmp_path / "staging",
    )
    assert risky_entry["quarantined"] is True
    assert risky_entry["risk_summary"]["DESTRUCTIVE_BLOCKED"] == 1
    assert (tmp_path / "staging" / "quarantine" / risky_entry["filename"]).exists()
    assert json.dumps(risky_entry)
