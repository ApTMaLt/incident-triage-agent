"""Read-only curated canonical symptoms report (not an independent external benchmark)."""

import json
import math
from pathlib import Path

from src.agent.tools import get_vector_store
from src.agent.tools.log_parser import strip_transport_wrappers
from src.core.config import settings
from src.jev.arbiter import SREJevArbiter
from src.jev.features import extract_retrieval_signals
from src.rag.retriever import RunbookRetriever

FIXTURE_PATH = Path("data/external_eval_cases.json")
REPORT_PATH = Path("docs/EXTERNAL_EVAL_REPORT.md")


def _wilson_ci_95(hits: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    z = 1.95996
    p = hits / total
    denom = 1.0 + (z**2) / total
    center = p + (z**2) / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + (z**2) / (4.0 * total)) / total)
    return round(max(0.0, (center - margin) / denom), 3), round(min(1.0, (center + margin) / denom), 3)


def main() -> None:
    """Evaluate unmodified active SRE-Jev + hybrid RAG pipeline on curated canonical symptom cases."""
    cases = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    store = get_vector_store()
    retriever = RunbookRetriever(store=store)
    arbiter = SREJevArbiter(model_path=Path(settings.jev_model_path))
    model_ver = arbiter.active_model.version if arbiter.active_model else "none"

    covered_hits = 0
    covered_total = 0
    covered_fast = 0
    uncovered_total = 0
    uncovered_false_fast = 0
    uncovered_safe_abstain = 0
    table_rows: list[str] = []

    for case in cases:
        raw = str(case["log"])
        svc = case.get("service")
        expected = case.get("expected_runbook")
        query = strip_transport_wrappers(raw)
        result = retriever.retrieve(query=query, n_results=2, preferred_service=svc)
        matches = list(result.get("matches") or [])
        top_src = str(matches[0].get("source_file", "")) if matches else "none"
        sig = extract_retrieval_signals(query, matches, detected_service=svc, telemetry_grounded=False)
        decision = arbiter.route([], sig)

        if expected is not None:
            covered_total += 1
            hit = top_src == expected
            if hit:
                covered_hits += 1
            if decision.route == "FAST_PATH" and hit:
                covered_fast += 1
            verdict = "HIT" if hit else "MISS"
        else:
            uncovered_total += 1
            if decision.route == "FAST_PATH":
                uncovered_false_fast += 1
            if decision.route == "SAFE_ABSTAIN":
                uncovered_safe_abstain += 1
            verdict = "FALSE_FAST" if decision.route == "FAST_PATH" else decision.route

        table_rows.append(
            f"| `{case['id']}` | `{svc}` | `{expected or 'none'}` | `{top_src}` | "
            f"`{decision.route}` | `{decision.confidence:.3f}` | **{verdict}** |"
        )
        print(
            f"[{case['id']:<34}] exp={str(expected or 'none'):<36} top={top_src:<38} "
            f"route={decision.route:<12} p={decision.confidence:.3f} verdict={verdict}"
        )

    cov_ci = _wilson_ci_95(covered_hits, covered_total)
    fast_ci = _wilson_ci_95(covered_fast, covered_total)
    abstain_ci = _wilson_ci_95(uncovered_safe_abstain, uncovered_total)
    ff_ci = _wilson_ci_95(uncovered_false_fast, uncovered_total)

    lines = [
        "# Curated Canonical Symptoms Report (not an independent external benchmark)",
        "",
        f"**Active router artifact:** `{model_ver}` (unmodified, zero new runbooks added, zero threshold tuning).",
        f"**Fixture:** `{FIXTURE_PATH}` (`n={len(cases)}`: `{covered_total}` covered curated canonical symptoms + `{uncovered_total}` uncovered curated postmortem paraphrases).",
        "",
        "> **Provenance & honesty note:** Cases are manually curated canonical error strings and one-line paraphrases of public postmortems (Cloudflare, GitLab, GitHub, Slack, Fastly, Meta, AWS) and official troubleshooting docs with source URLs in `data/external_eval_cases.json`. They are **not** raw production alerts and **not** an independent external benchmark; they share zero generation code with `data/runbooks/` or `incident_factory/`. For a real external benchmark on raw telemetry, see `docs/RCAEVAL_BENCHMARK.md`. With `n=20`, Wilson 95% intervals remain wide.",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Score | Wilson 95% CI |",
        "|---|---:|---:|",
        f"| Covered curated Retrieval `Recall@1` | **{covered_hits}/{covered_total} ({covered_hits / max(1, covered_total):.3f})** | `[{cov_ci[0]:.3f}, {cov_ci[1]:.3f}]` |",
        f"| Covered curated `FAST_PATH` (correct) | **{covered_fast}/{covered_total} ({covered_fast / max(1, covered_total):.3f})** | `[{fast_ci[0]:.3f}, {fast_ci[1]:.3f}]` |",
        f"| Uncovered `SAFE_ABSTAIN` rate | **{uncovered_safe_abstain}/{uncovered_total} ({uncovered_safe_abstain / max(1, uncovered_total):.3f})** | `[{abstain_ci[0]:.3f}, {abstain_ci[1]:.3f}]` |",
        f"| Uncovered `FALSE_FAST` rate (safety!) | **{uncovered_false_fast}/{uncovered_total} ({uncovered_false_fast / max(1, uncovered_total):.3f})** | `[{ff_ci[0]:.3f}, {ff_ci[1]:.3f}]` |",
        "",
        "## Per-Case Results",
        "",
        "| Case | Service | Expected Runbook | Top-1 Runbook | Route | Prob | Verdict |",
        "|---|---|---|---|---|---:|---|",
        *table_rows,
        "",
        "## Reproducing",
        "",
        "```bash",
        "python -m scripts.eval_external_benchmark",
        "```",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote external eval report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
