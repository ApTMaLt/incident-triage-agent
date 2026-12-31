"""Prepare ``so_cal (214) + so_holdout (644)`` for honest independent LLM re-judging.

Legacy automatic heuristics labeled many genuine StackOverflow runbook matches as ``0``
(e.g. ``docker.sock permission denied``, ``docker-compose: redis connection refused``).
This script exports all ``858`` rows with an **unbiased** candidate shortlist:
``union(top-5 LoRA Qwen3 + top-3 BM25)`` and preserves ``legacy_is_exact`` so every
downstream evaluation MUST report ``SO_625_legacy`` side-by-side with ``SO_625_clean``.

Outputs (gitignored):
  - ``data/external/so_clean/so_rejudge_prepared.jsonl`` (consumed directly by ``judge_real_inscope_v6_corp.py``)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from src.agent.tools import get_vector_store
from src.rag.retriever import RunbookRetriever

LORA_DIR = Path("data/external/lora_v1")
OUT_PATH = Path("data/external/so_clean/so_rejudge_prepared.jsonl")
_WS_RE = re.compile(r"\s+")


def _norm_rows(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def _snippet(text: str, limit: int = 240) -> str:
    clean = _WS_RE.sub(" ", text.strip())
    return clean[:limit]


def main() -> None:
    tc_rows = [json.loads(ln) for ln in (LORA_DIR / "train_cal_bundle.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    ho_rows = [json.loads(ln) for ln in (LORA_DIR / "holdout_eval_bundle.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    tc_q = _norm_rows(np.load(LORA_DIR / "lora_train_cal_embs.npz")["q_lora"])
    ho_npz = np.load(LORA_DIR / "lora_holdout_embs.npz", allow_pickle=True)
    ho_q = _norm_rows(ho_npz["q_lora"])
    d_lora = _norm_rows(ho_npz["d_lora"])
    rb_names = [str(x) for x in ho_npz["rb_names"]]
    rb_corpus = json.loads((LORA_DIR / "runbooks_corpus.json").read_text(encoding="utf-8"))
    rb_titles = {k: v.splitlines()[0].lstrip("# ").strip() for k, v in rb_corpus.items()}
    rb_snips = {k: _snippet(v) for k, v in rb_corpus.items()}

    retriever = RunbookRetriever(store=get_vector_store())
    _ = retriever._get_bm25_results("warmup", 1)

    prepared: list[dict[str, Any]] = []

    def _emit_subset(rows: list[dict[str, Any]], q_embs: np.ndarray, suite: str, split_name: str) -> None:
        idxs = [i for i, r in enumerate(rows) if r["suite"] == suite]
        for i in idxs:
            r = rows[i]
            query = str(r.get("query") or "")
            sims = q_embs[i] @ d_lora.T
            d_ord = np.argpartition(-sims, 5)[:5]
            d_ord = d_ord[np.argsort(-sims[d_ord])]
            dense_top5 = [rb_names[int(ci)] for ci in d_ord]
            bm25_res = retriever._get_bm25_results(query, 10)
            bm25_top3: list[str] = []
            for entry in bm25_res:
                src = Path(str((entry.get("metadata") or {}).get("source_file") or "")).name
                if src in rb_corpus and src not in bm25_top3:
                    bm25_top3.append(src)
                if len(bm25_top3) >= 3:
                    break
            union: list[str] = []
            for src in [*dense_top5, *bm25_top3]:
                if src in rb_corpus and src not in union:
                    union.append(src)
            details = [
                {"source_file": src, "title": rb_titles.get(src, ""), "snippet": rb_snips.get(src, "")}
                for src in union
            ]
            prepared.append(
                {
                    "id": f"{suite}_{r['id']}",
                    "orig_id": str(r["id"]),
                    "suite": suite,
                    "split": split_name,
                    "service": str(r.get("service") or ""),
                    "raw_log": query,
                    "legacy_is_exact": bool(r.get("is_exact")),
                    "candidate_union": union,
                    "candidate_details": details,
                }
            )

    _emit_subset(tc_rows, tc_q, "so_cal", "cal")
    _emit_subset(ho_rows, ho_q, "so_holdout", "test")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        for rec in prepared:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n_cal = sum(1 for r in prepared if r["suite"] == "so_cal")
    n_ho = sum(1 for r in prepared if r["suite"] == "so_holdout")
    n_leg_ex = sum(1 for r in prepared if r["suite"] == "so_holdout" and r["legacy_is_exact"])
    avg_cands = sum(len(r["candidate_union"]) for r in prepared) / max(len(prepared), 1)
    print(f"Wrote {OUT_PATH}: total={len(prepared)} (so_cal={n_cal}, so_holdout={n_ho} [legacy_exact={n_leg_ex}]), avg_union={avg_cands:.2f}")


if __name__ == "__main__":
    main()
