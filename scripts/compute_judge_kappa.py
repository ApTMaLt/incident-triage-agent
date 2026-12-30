"""Compute exact Cohen's kappa, agreement, and precision for blind manual audit vs LLM judge.

Usage:
  1. Generate clean offline HTML review sheet (zero external CDN, hides judge verdicts):
       python -m scripts.compute_judge_kappa --make-html
  2. Fill labels in browser, download `blind_audit_50_labeled.jsonl`, then compute kappa:
       python -m scripts.compute_judge_kappa --labeled path/to/blind_audit_50_labeled.jsonl
"""

from __future__ import annotations

import argparse
import html
import json
from collections import Counter
from pathlib import Path

BLIND_IN = Path("data/external/real_v5/blind_audit_50_test.jsonl")
JUDGED_IN = Path("data/external/real_v5/real_incidents_v2_judged.jsonl")
HTML_OUT = Path("data/external/real_v5/blind_audit_50.html")


def _cohens_kappa(y1: list[str], y2: list[str]) -> float:
    n = len(y1)
    if n == 0:
        return 0.0
    p_o = sum(a == b for a, b in zip(y1, y2, strict=True)) / n
    c1 = Counter(y1)
    c2 = Counter(y2)
    labels = set(c1) | set(c2)
    p_e = sum((c1[k] / n) * (c2[k] / n) for k in labels)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def _make_html() -> None:
    rows = [json.loads(ln) for ln in BLIND_IN.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cards: list[str] = []
    for idx, r in enumerate(rows, 1):
        opts = "".join(
            f'<option value="{html.escape(c)}">{html.escape(c)}</option>'
            for c in r.get("candidate_union", [])
        )
        cards.append(
            f'<div class="card" data-id="{html.escape(str(r["id"]))}">'
            f'<div class="hdr"><b>#{idx}</b> &nbsp; <span class="svc">{html.escape(str(r["service"]))}</span>'
            f' &nbsp; <a href="{html.escape(str(r.get("url", "")))}" target="_blank">source</a></div>'
            f'<pre>{html.escape(str(r["raw_log"])[:1200])}</pre>'
            f'<div class="ctrl">'
            f'<select class="verdict">'
            f'<option value="">-- verdict --</option>'
            f'<option value="EXACT_MATCH">EXACT_MATCH</option>'
            f'<option value="PARTIAL">PARTIAL</option>'
            f'<option value="UNCOVERED">UNCOVERED</option>'
            f'<option value="OOD">OOD</option>'
            f'</select> '
            f'<select class="rb"><option value="">(matched runbook if EXACT_MATCH)</option>{opts}</select>'
            f'</div></div>'
        )
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Blind Audit n={len(rows)} (Judge Hidden)</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:980px;margin:20px auto;background:#0f172a;color:#e2e8f0;padding:0 16px}}
.card{{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:14px;margin:14px 0}}
.hdr{{display:flex;gap:8px;align-items:center;margin-bottom:8px}}
.svc{{background:#334155;padding:2px 8px;border-radius:6px;font-size:12px}}
a{{color:#38bdf8}} pre{{white-space:pre-wrap;background:#0f172a;padding:10px;border-radius:6px;font-size:12px;max-height:220px;overflow:auto}}
select,button{{background:#0f172a;color:#e2e8f0;border:1px solid #475569;padding:6px 10px;border-radius:6px}}
button.dl{{position:sticky;top:10px;background:#2563eb;border:none;font-weight:600;cursor:pointer;z-index:5}}
</style></head><body>
<h1>Blind Audit (n={len(rows)}) — Judge Verdicts Hidden</h1>
<p>Progress: <span id="prog">0</span>/{len(rows)} &nbsp; <button class="dl" onclick="exportJsonl()">Download blind_audit_50_labeled.jsonl</button></p>
{''.join(cards)}
<script>
document.addEventListener('change',()=>{{
  const n=[...document.querySelectorAll('.verdict')].filter(s=>s.value).length;
  document.getElementById('prog').textContent=n;
}});
function exportJsonl(){{
  const lines=[...document.querySelectorAll('.card')].map(c=>JSON.stringify({{
    id:c.dataset.id,
    human_verdict:c.querySelector('.verdict').value,
    human_matched_runbook:c.querySelector('.rb').value||null
  }}));
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([lines.join('\\n')+'\\n'],{{type:'application/jsonl'}}));
  a.download='blind_audit_50_labeled.jsonl'; a.click();
}}
</script></body></html>"""
    HTML_OUT.write_text(doc, encoding="utf-8")
    print(f"Wrote {HTML_OUT} ({len(rows)} cases, judge verdicts strictly hidden).")


def _evaluate(labeled_path: Path) -> None:
    judged = {
        str(r["id"]): r
        for ln in JUDGED_IN.read_text(encoding="utf-8").splitlines()
        if ln.strip()
        for r in [json.loads(ln)]
    }
    human_rows = [json.loads(ln) for ln in labeled_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    h_v: list[str] = []
    j_v: list[str] = []
    h_bin: list[str] = []
    j_bin: list[str] = []
    exact_tp = exact_fp = exact_fn = 0

    for hr in human_rows:
        hv = str(hr.get("human_verdict") or "").strip().upper()
        if not hv:
            continue
        jr = judged.get(str(hr["id"]))
        if not jr:
            continue
        jv = str(jr.get("verdict") or "").strip().upper()
        h_v.append(hv)
        j_v.append(jv)
        h_bin.append("EXACT" if hv == "EXACT_MATCH" else "NON_EXACT")
        j_bin.append("EXACT" if jv == "EXACT_MATCH" else "NON_EXACT")
        if jv == "EXACT_MATCH" and hv == "EXACT_MATCH":
            exact_tp += 1
        elif jv == "EXACT_MATCH":
            exact_fp += 1
        elif hv == "EXACT_MATCH":
            exact_fn += 1

    n = len(h_v)
    raw_agree = sum(a == b for a, b in zip(h_v, j_v, strict=True)) / n if n else 0.0
    k4 = _cohens_kappa(h_v, j_v)
    k2 = _cohens_kappa(h_bin, j_bin)
    prec = exact_tp / (exact_tp + exact_fp) if (exact_tp + exact_fp) else 0.0
    rec = exact_tp / (exact_tp + exact_fn) if (exact_tp + exact_fn) else 0.0
    print(f"\n=== BLIND MANUAL AUDIT vs LLM JUDGE (n={n}) ===")
    print(f"4-class raw agreement: {raw_agree:.3f} | Cohen's kappa (4-class): {k4:.3f}")
    print(f"Binary (EXACT vs rest) Cohen's kappa: {k2:.3f}")
    print(f"Judge EXACT_MATCH precision={prec:.3f} ({exact_tp}/{exact_tp + exact_fp}) | recall={rec:.3f} ({exact_tp}/{exact_tp + exact_fn})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--make-html", action="store_true")
    parser.add_argument("--labeled", type=Path, default=None)
    args = parser.parse_args()
    if args.make_html:
        _make_html()
    if args.labeled is not None:
        _evaluate(args.labeled)


if __name__ == "__main__":
    main()
