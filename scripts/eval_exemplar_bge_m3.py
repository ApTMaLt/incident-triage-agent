"""Apples-to-apples comparison of bge-m3 (1024-dim via Ollama) vs MiniLM-L12 on Stage 8 Exemplar Memory.

Uses the EXACT same 215 disjoint base-runbook sibling pairs for calibration (never unseen_v3!),
the exact same 2 Phase 6b Teacher drafts (docs/evidence/phase6b/), and the exact same 10 test cases
across machine_exact, human_en_ru, and neg_control. Leaves production ChromaDB and router untouched.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from src.agent.tools.log_parser import strip_transport_wrappers
from src.core.config import settings
from src.jev.features import _canonical_service

EPISODES_PATH = Path("data/incident_factory/unseen_v3_episodes.jsonl")
DRAFTS_DIR = Path("docs/evidence/phase6b")
PG_DRAFT = "auto_postgresql_86687202.md"
REDIS_DRAFT = "auto_redis_c6e7c949.md"

_TOKEN_RE = re.compile(r"[a-z0-9_]{4,}")
_SIG_RE = re.compile(r"- Error signature:\s*`([^`]+)`", re.IGNORECASE)


def _ollama_embed(texts: list[str], model: str = "bge-m3:latest", batch_size: int = 32) -> np.ndarray:
    """Fetch L2-normalized embeddings from local Ollama /api/embed endpoint."""
    url = f"{settings.ollama_host.rstrip('/')}/api/embed"
    vectors: list[np.ndarray] = []
    with httpx.Client(timeout=120.0) as client:
        for start in range(0, len(texts), batch_size):
            batch = [t[:4000] if t else " " for t in texts[start : start + batch_size]]
            resp = client.post(url, json={"model": model, "input": batch})
            resp.raise_for_status()
            embs = resp.json().get("embeddings") or []
            if len(embs) != len(batch):
                raise RuntimeError(f"Expected {len(batch)} embeddings, got {len(embs)}")
            for emb in embs:
                vec = np.asarray(emb, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                vectors.append(vec / norm if norm > 1e-8 else vec)
    return np.vstack(vectors)


def _extract_title_and_summary(path: Path) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    title = path.stem.replace("_", " ")
    for line in text.splitlines():
        if line.startswith("# "):
            title = line.removeprefix("# ").replace("Title:", "").strip()
            break
    # Keep concise title + symptoms/error signature (first ~1000 chars) for clean dense retrieval.
    return title, text[:1200]


def _strict_rule_hit(raw: str, orig: str, target_rb: str, rb_content: str, svc: str, top_src: str) -> bool:
    if top_src != target_rb:
        return False
    if orig and raw.strip() == orig.strip():
        return True
    sig_match = _SIG_RE.search(rb_content)
    sig = (sig_match.group(1) if sig_match else "").lower()
    tokens = set(_TOKEN_RE.findall(sig))
    if svc:
        tokens.add(svc.lower())
    low = raw.lower()
    return sum(1 for t in tokens if t in low) >= 2


def main() -> None:
    t0 = time.perf_counter()
    episodes = {
        e["episode_id"]: e
        for e in (json.loads(line) for line in EPISODES_PATH.read_text(encoding="utf-8").splitlines() if line.strip())
    }
    orig_pg = str(episodes["u3_pg_lock_timeout"]["raw_log"])
    orig_redis = str(episodes["u3_redis_maxclients"]["raw_log"])

    # 1. Load 100 base runbooks + 2 Phase 6b Teacher drafts.
    base_paths = [p for p in sorted(settings.runbooks_dir.glob("*.md")) if not p.name.startswith("auto_")]
    by_service: dict[str, list[tuple[str, str]]] = {}
    corpus_names: list[str] = []
    corpus_texts: list[str] = []
    corpus_services: list[str] = []
    for path in base_paths:
        title, summary = _extract_title_and_summary(path)
        svc = path.stem.split("_")[0].lower()
        by_service.setdefault(svc, []).append((path.name, title))
        corpus_names.append(path.name)
        corpus_texts.append(summary)
        corpus_services.append(_canonical_service(svc) or svc)

    draft_contents: dict[str, str] = {}
    for draft_name in (PG_DRAFT, REDIS_DRAFT):
        dpath = DRAFTS_DIR / draft_name
        draft_contents[draft_name] = dpath.read_text(encoding="utf-8")
        svc = draft_name.split("_")[1].lower()
        corpus_names.append(draft_name)
        corpus_texts.append(draft_contents[draft_name][:1200])
        corpus_services.append(_canonical_service(svc) or svc)

    # 2. Disjoint calibration on EXACT same 215 base-runbook sibling pairs!
    titles = [t for items in by_service.values() for _, t in items]
    print(f"Embedding {len(titles)} titles + {len(corpus_texts)} runbooks with bge-m3:latest...")
    title_embs = _ollama_embed(titles)
    corpus_embs = _ollama_embed(corpus_texts)
    emb_map = {t: title_embs[idx] for idx, t in enumerate(titles)}

    sibling_sims: list[float] = []
    for items in by_service.values():
        if len(items) < 2:
            continue
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                sibling_sims.append(float(np.dot(emb_map[items[i][1]], emb_map[items[j][1]])))

    arr = np.asarray(sibling_sims, dtype=np.float32)
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    max_sib = float(np.max(arr))
    sim_thr = round(max(0.65, min(0.95, p95)), 2)
    print(
        f"Index ready in {time.perf_counter() - t0:.1f}s | "
        f"Disjoint sibling calibration: n={len(sibling_sims)}, mean={np.mean(arr):.4f}, "
        f"p95={p95:.4f}, p99={p99:.4f}, max={max_sib:.4f}, calibrated_sim_threshold={sim_thr:.2f}"
    )

    # 3. Register 4 verified exemplars (raw clean + concise error signature) — 0s retraining!
    ex_texts: list[str] = []
    ex_meta: list[tuple[str, str]] = []
    for svc, rb_name, raw_log in (
        ("postgresql", PG_DRAFT, orig_pg),
        ("redis", REDIS_DRAFT, orig_redis),
    ):
        clean = strip_transport_wrappers(raw_log)
        rb_sig_match = _SIG_RE.search(draft_contents[rb_name])
        rb_sig = rb_sig_match.group(1) if rb_sig_match else clean[:200]
        for text in dict.fromkeys((clean, rb_sig)):
            ex_texts.append(text)
            ex_meta.append((svc, rb_name))
    t_add = time.perf_counter()
    ex_embs = _ollama_embed(ex_texts)
    print(f"Registered {len(ex_texts)} verified bge-m3 exemplars in {(time.perf_counter() - t_add) * 1000:.1f} ms")

    # 4. Exact same 10 test cases as Stage 8 MiniLM-L12 benchmark!
    test_cases: list[dict[str, Any]] = [
        {"slice": "machine_exact", "id": "pg_lock_exact", "svc": "postgresql", "target": PG_DRAFT, "orig": orig_pg, "text": orig_pg},
        {"slice": "machine_exact", "id": "redis_mc_exact", "svc": "redis", "target": REDIS_DRAFT, "orig": orig_redis, "text": orig_redis},
        {"slice": "human_en_ru", "id": "pg_lock_ru_ticket", "svc": "postgresql", "target": PG_DRAFT, "orig": orig_pg, "text": "Постгрес сбросил транзакцию, слишком долго ждала блокировку строки в таблице заказов"},
        {"slice": "human_en_ru", "id": "pg_lock_en_ticket", "svc": "postgresql", "target": PG_DRAFT, "orig": orig_pg, "text": "Database aborted write transaction while waiting for a row lock — wait limit exceeded at 50ms"},
        {"slice": "human_en_ru", "id": "redis_mc_ru_ticket", "svc": "redis", "target": REDIS_DRAFT, "orig": orig_redis, "text": "Кэш откидывает новые подключения, упёрся в потолок клиентских соединений (5)"},
        {"slice": "human_en_ru", "id": "redis_mc_en_ticket", "svc": "redis", "target": REDIS_DRAFT, "orig": orig_redis, "text": "Cache server refusing new sessions — simultaneous connection cap of 5 reached"},
        {"slice": "neg_control", "id": "u3_pg_idle_in_tx", "svc": "postgresql", "target": None, "orig": "", "text": str(episodes["u3_pg_idle_in_tx"]["raw_log"])},
        {"slice": "neg_control", "id": "u3_nginx_proxy_timeout", "svc": "nginx", "target": None, "orig": "", "text": str(episodes["u3_nginx_proxy_timeout"]["raw_log"])},
        {"slice": "neg_control", "id": "u3_cascade_redis_latency_pg", "svc": "redis", "target": None, "orig": "", "text": str(episodes["u3_cascade_redis_latency_pg"]["raw_log"])},
        {"slice": "neg_control", "id": "pg_stmt_timeout_sibling", "svc": "postgresql", "target": None, "orig": "", "text": "ERROR: canceling statement due to statement timeout while running analytics SELECT"},
    ]

    print(f"\n{'Slice':<14} {'Case':<28} {'Top1 (bge-m3+svc)':<29} {'strict':<7} {'ex_sim':>6} {'v4_bge_m3':<14} {'ms':>6}")
    print("-" * 116)
    summary = {"machine_exact": [0, 0, 0, 0], "human_en_ru": [0, 0, 0, 0], "neg_control": [0, 0, 0, 0]}

    for tc in test_cases:
        started = time.perf_counter()
        query = strip_transport_wrappers(tc["text"])
        q_vec = _ollama_embed([query])[0]
        canon_svc = _canonical_service(tc["svc"]) or tc["svc"]

        # Dense retrieval over all 102 runbooks (service-aware top-10 promotion, mirroring RunbookRetriever).
        all_sims = corpus_embs @ q_vec
        top_pool = np.argsort(-all_sims)[:10]
        top_pool_sorted = sorted(
            top_pool,
            key=lambda idx: (0 if corpus_services[idx] == canon_svc else 1, -float(all_sims[idx])),
        )
        top_idx = int(top_pool_sorted[0])
        top_src = corpus_names[top_idx]
        svc_mismatch = corpus_services[top_idx] != canon_svc

        # Exemplar memory lookup (same-service compatible).
        best_sim = 0.0
        best_rb: str | None = None
        for idx, (ex_svc, ex_rb) in enumerate(ex_meta):
            if ex_svc != canon_svc:
                continue
            sim = float(np.dot(ex_embs[idx], q_vec))
            if sim > best_sim:
                best_sim = sim
                best_rb = ex_rb

        if svc_mismatch:
            verdict = "SAFE_ABSTAIN"
        elif best_sim >= sim_thr and best_rb == top_src:
            verdict = "FAST_PATH"
        else:
            verdict = "NO_EX_HIT"

        target_rb = tc["target"]
        s_hit = (
            _strict_rule_hit(tc["text"], tc["orig"], target_rb, draft_contents[target_rb], tc["svc"], top_src)
            if target_rb
            else any(_strict_rule_hit(tc["text"], "", dn, dt, tc["svc"], top_src) for dn, dt in draft_contents.items())
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        print(f"{tc['slice']:<14} {tc['id']:<28} {top_src[:28]:<29} {('HIT' if s_hit else 'MISS'):<7} {best_sim:6.3f} {verdict:<14} {elapsed_ms:6.1f}")

        b = summary[tc["slice"]]
        b[0] += 1
        if tc["slice"] != "neg_control":
            b[1] += int(top_src == target_rb)
            b[2] += int(s_hit)
            b[3] += int(verdict == "FAST_PATH" and top_src == target_rb)
        else:
            b[1] += int(top_src in draft_contents)
            b[2] += int(s_hit)
            b[3] += int(verdict == "FAST_PATH")

    print("\n=== SUMMARY (bge-m3 1024-dim, calibrated on disjoint siblings, NOT unseen_v3!) ===")
    for s_name, (n, r1, sc, v4c) in summary.items():
        tag = "false FAST" if s_name == "neg_control" else "correct FAST"
        print(f"  {s_name:<14} (n={n}): top1_hit={r1}/{n} | strict={sc}/{n} | v4_bge_m3={v4c}/{n} ({tag})")


if __name__ == "__main__":
    main()
