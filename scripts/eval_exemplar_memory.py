"""Honest CPU benchmark for SRE-Jev v4 (Exemplar Memory + LR) vs strict_rule vs global v3 LR.

Calibrates ``sim_threshold`` strictly on disjoint runbook sibling pairs (NEVER on unseen_v3!),
runs inside ``tempfile.TemporaryDirectory()`` using the saved Phase 6b Teacher drafts in
``docs/evidence/phase6b/``, and compares all three methods across:
  (a) Exact automated machine alerts (where strict_rule excels)
  (b) Realistic human-written / EN<->RU / client-variant tickets (no copied signature tokens)
  (c) Same-service sibling negative controls (checking false FAST_PATH == 0)
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.agent.tools.log_parser import strip_transport_wrappers
from src.core.config import settings
from src.jev.arbiter import SREJevArbiter
from src.jev.exemplar_memory import ExemplarMemory
from src.jev.features import extract_retrieval_signals
from src.rag.retriever import RunbookRetriever
from src.rag.runbook_service import RunbookService
from src.rag.vector_store import VectorStoreManager

EPISODES_PATH = Path("data/incident_factory/unseen_v3_episodes.jsonl")
DRAFTS_DIR = Path("docs/evidence/phase6b")
PG_DRAFT = "auto_postgresql_86687202.md"
REDIS_DRAFT = "auto_redis_c6e7c949.md"

_TOKEN_RE = re.compile(r"[a-z0-9_]{4,}")
_SIG_RE = re.compile(r"- Error signature:\s*`([^`]+)`", re.IGNORECASE)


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


def _calibrate_on_runbook_siblings(store: VectorStoreManager, runbooks_dir: Path) -> tuple[float, dict[str, float]]:
    """Derive sim_threshold from disjoint same-service sibling runbook pairs (never unseen_v3!)."""
    by_service: dict[str, list[tuple[str, str]]] = {}
    for path in sorted(runbooks_dir.glob("*.md")):
        if path.name.startswith("auto_"):
            continue
        svc = path.stem.split("_")[0].lower()
        title = ""
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("# "):
                title = line.removeprefix("# ").replace("Title:", "").strip()
                break
        if title:
            by_service.setdefault(svc, []).append((path.name, title))

    titles = [t for items in by_service.values() for _, t in items]
    embs = store.generate_embeddings(titles)
    emb_map: dict[str, np.ndarray] = {}
    for title, emb in zip(titles, embs, strict=True):
        vec = np.asarray(emb, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            emb_map[title] = vec / norm

    sibling_sims: list[float] = []
    for items in by_service.values():
        if len(items) < 2:
            continue
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                v1, v2 = emb_map.get(items[i][1]), emb_map.get(items[j][1])
                if v1 is not None and v2 is not None:
                    sibling_sims.append(float(np.dot(v1, v2)))

    arr = np.asarray(sibling_sims, dtype=np.float32)
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    max_sib = float(np.max(arr))
    # Honest conservative threshold: 95th percentile of cross-runbook same-service siblings (rounded to 0.01).
    calibrated = round(max(0.65, min(0.95, p95)), 2)
    return calibrated, {
        "n_sibling_pairs": float(len(sibling_sims)),
        "sib_mean": round(float(np.mean(arr)), 4),
        "sib_p95": round(p95, 4),
        "sib_p99": round(p99, 4),
        "sib_max": round(max_sib, 4),
        "calibrated_sim_threshold": calibrated,
    }


def main() -> None:
    episodes = {e["episode_id"]: e for e in (json.loads(line) for line in EPISODES_PATH.read_text(encoding="utf-8").splitlines() if line.strip())}
    orig_pg = str(episodes["u3_pg_lock_timeout"]["raw_log"])
    orig_redis = str(episodes["u3_redis_maxclients"]["raw_log"])

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        temp_rb = tmp_dir / "runbooks"
        shutil.copytree(settings.runbooks_dir, temp_rb)

        store = VectorStoreManager(
            db_path=str(tmp_dir / "chroma"),
            collection_name="incident_runbooks",
            cache_dir=settings.fastembed_cache_dir,
        )
        rb_svc = RunbookService(runbooks_dir=temp_rb)
        print("Indexing temp runbook copy (100 base + 2 Phase 6b Teacher drafts)...")
        t0 = time.perf_counter()
        for path in sorted(temp_rb.glob("*.md")):
            parsed = rb_svc.parse_markdown_file(path)
            rb_svc.save_and_index(store=store, title=parsed["title"], error_type=parsed["error_type"], content=parsed["content"])

        draft_contents: dict[str, str] = {}
        for draft_name in (PG_DRAFT, REDIS_DRAFT):
            src_path = DRAFTS_DIR / draft_name
            content = src_path.read_text(encoding="utf-8")
            draft_contents[draft_name] = content
            (temp_rb / draft_name).write_text(content, encoding="utf-8")
            parsed = rb_svc.parse_markdown_file(temp_rb / draft_name)
            rb_svc.save_and_index(store=store, title=parsed["title"], error_type=parsed["error_type"], content=parsed["content"])
        print(f"Temp index ready in {time.perf_counter() - t0:.1f}s")

        # 1. Calibrate sim_threshold STRICTLY on disjoint base runbook sibling pairs!
        sim_thr, cal_stats = _calibrate_on_runbook_siblings(store, settings.runbooks_dir)
        settings.jev_exemplar_enabled = True
        settings.jev_exemplar_sim_threshold = sim_thr
        settings.jev_exemplar_margin = 0.05
        print(f"Disjoint sibling calibration: {cal_stats}")

        # 2. Register 1 concise verified exemplar (error_signature, NOT noisy 20-line container dump) per fault.
        mem = ExemplarMemory(path=tmp_dir / "exemplar_memory.json")
        t_add = time.perf_counter()
        for svc, rb_name, raw_log in (
            ("postgresql", PG_DRAFT, orig_pg),
            ("redis", REDIS_DRAFT, orig_redis),
        ):
            clean = strip_transport_wrappers(raw_log)
            rb_sig_match = _SIG_RE.search(draft_contents[rb_name])
            rb_sig = rb_sig_match.group(1) if rb_sig_match else clean[:200]
            for text in dict.fromkeys((clean, rb_sig)):
                emb = store.generate_embeddings([text])[0]
                mem.add(emb, runbook_source=rb_name, label=1, service=svc, signature=text[:200], source="phase6b_approved")
        print(f"Registered {len(mem)} verified exemplars (raw + concise signature) in {(time.perf_counter() - t_add) * 1000:.1f} ms (0s retraining!)")

        retriever = RunbookRetriever(store=store)
        arbiter_v3 = SREJevArbiter(model_path=settings.jev_model_path, exemplar_memory=ExemplarMemory())
        arbiter_v4 = SREJevArbiter(model_path=settings.jev_model_path, exemplar_memory=mem)

        test_cases: list[dict[str, Any]] = [
            # Slice A: Exact automated machine logs (where strict_rule is naturally strong)
            {"slice": "machine_exact", "id": "pg_lock_exact", "svc": "postgresql", "target": PG_DRAFT, "orig": orig_pg, "text": orig_pg},
            {"slice": "machine_exact", "id": "redis_mc_exact", "svc": "redis", "target": REDIS_DRAFT, "orig": orig_redis, "text": orig_redis},
            # Slice B: Realistic human / cross-language / client-variant tickets (NO copied error signature tokens!)
            {"slice": "human_en_ru", "id": "pg_lock_ru_ticket", "svc": "postgresql", "target": PG_DRAFT, "orig": orig_pg, "text": "Постгрес сбросил транзакцию, слишком долго ждала блокировку строки в таблице заказов"},
            {"slice": "human_en_ru", "id": "pg_lock_en_ticket", "svc": "postgresql", "target": PG_DRAFT, "orig": orig_pg, "text": "Database aborted write transaction while waiting for a row lock — wait limit exceeded at 50ms"},
            {"slice": "human_en_ru", "id": "redis_mc_ru_ticket", "svc": "redis", "target": REDIS_DRAFT, "orig": orig_redis, "text": "Кэш откидывает новые подключения, упёрся в потолок клиентских соединений (5)"},
            {"slice": "human_en_ru", "id": "redis_mc_en_ticket", "svc": "redis", "target": REDIS_DRAFT, "orig": orig_redis, "text": "Cache server refusing new sessions — simultaneous connection cap of 5 reached"},
            # Slice C: Same-service sibling negative controls (MUST produce 0 false FAST_PATH!)
            {"slice": "neg_control", "id": "u3_pg_idle_in_tx", "svc": "postgresql", "target": None, "orig": "", "text": str(episodes["u3_pg_idle_in_tx"]["raw_log"])},
            {"slice": "neg_control", "id": "u3_nginx_proxy_timeout", "svc": "nginx", "target": None, "orig": "", "text": str(episodes["u3_nginx_proxy_timeout"]["raw_log"])},
            {"slice": "neg_control", "id": "u3_cascade_redis_latency_pg", "svc": "redis", "target": None, "orig": "", "text": str(episodes["u3_cascade_redis_latency_pg"]["raw_log"])},
            {"slice": "neg_control", "id": "pg_stmt_timeout_sibling", "svc": "postgresql", "target": None, "orig": "", "text": "ERROR: canceling statement due to statement timeout while running analytics SELECT"},
        ]

        print(f"\n{'Slice':<14} {'Case':<28} {'Top1':<29} {'strict':<7} {'v3_LR':<13} {'v4_Hybrid':<28} {'ms':>5}")
        print("-" * 128)
        summary = {"machine_exact": [0, 0, 0, 0], "human_en_ru": [0, 0, 0, 0], "neg_control": [0, 0, 0, 0]}

        for tc in test_cases:
            started = time.perf_counter()
            query = strip_transport_wrappers(tc["text"])
            res = retriever.retrieve(query=query, n_results=2, preferred_service=tc["svc"])
            matches = list(res.get("matches") or [])
            top_src = str(matches[0].get("source_file", "")) if matches else "none"
            emb = store.generate_embeddings([query])[0]
            sig = extract_retrieval_signals(query, matches, detected_service=tc["svc"], telemetry_grounded=True)

            target_rb = tc["target"]
            s_hit = _strict_rule_hit(tc["text"], tc["orig"], target_rb or "", draft_contents.get(target_rb or "", ""), tc["svc"], top_src) if target_rb else any(
                _strict_rule_hit(tc["text"], "", dname, dtxt, tc["svc"], top_src) for dname, dtxt in draft_contents.items()
            )
            d3 = arbiter_v3.route(emb, sig, top_source=top_src, detected_service=tc["svc"])
            d4 = arbiter_v4.route(emb, sig, top_source=top_src, detected_service=tc["svc"])
            elapsed_ms = (time.perf_counter() - started) * 1000.0

            ex_match = mem.lookup(emb, detected_service=tc["svc"])
            ex_sim = ex_match.best_pos_sim if ex_match else 0.0
            print(
                f"{tc['slice']:<14} {tc['id']:<28} {top_src[:28]:<29} "
                f"{('HIT' if s_hit else 'MISS'):<7} {d3.route:<13} "
                f"{d4.route}({d4.confidence:.2f},sim={ex_sim:.2f},{d4.reason[:8]})".ljust(36) + f" {elapsed_ms:5.1f}"
            )
            bucket = summary[tc["slice"]]
            bucket[0] += 1
            if tc["slice"] != "neg_control":
                bucket[1] += int(s_hit)
                bucket[2] += int(d3.route == "FAST_PATH" and top_src == target_rb)
                bucket[3] += int(d4.route == "FAST_PATH" and top_src == target_rb)
            else:
                bucket[1] += int(s_hit)
                bucket[2] += int(d3.route == "FAST_PATH")
                bucket[3] += int(d4.route == "FAST_PATH")

        print("\n=== SUMMARY (calibrated on disjoint siblings, NOT unseen_v3!) ===")
        for s_name, (n, sc, v3c, v4c) in summary.items():
            label = "false FAST" if s_name == "neg_control" else "correct FAST"
            print(f"  {s_name:<14} (n={n}): strict={sc}/{n} | v3_LR={v3c}/{n} | v4_Exemplar+LR={v4c}/{n} ({label})")


if __name__ == "__main__":
    main()
