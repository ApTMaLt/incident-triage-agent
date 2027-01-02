"""Unit tests for SRE-Jev v4 semantic features, JSON MLP parity, and non-ASCII retrieval gating."""

from __future__ import annotations

import numpy as np
from sklearn.neural_network import MLPClassifier

from src.agent.orchestrator import AgentOrchestrator
from src.jev.arbiter import JevModelArtifact, SREJevArbiter
from src.jev.features import (
    SCALAR_FEATURE_COUNT,
    V3_SCALAR_FEATURE_COUNT,
    V4_SCALAR_FEATURE_COUNT,
    RetrievalSignals,
    extract_retrieval_signals,
)


def test_extract_retrieval_signals_v4_deduplicates_top2_by_source_file() -> None:
    """top1_top2_dense_margin compares distinct runbooks, never sibling chunks of the same file."""
    matches = [
        {"source_file": "nginx_504_gateway_timeout.md", "rrf_score": 0.03, "relevance_distance": 0.20, "bm25_rank": None},
        {"source_file": "nginx_504_gateway_timeout.md", "rrf_score": 0.029, "relevance_distance": 0.21, "bm25_rank": None},
        {"source_file": "nginx_502_bad_gateway.md", "rrf_score": 0.015, "relevance_distance": 0.45, "bm25_rank": 1},
    ]
    sig = extract_retrieval_signals(
        "На прокси Nginx истекает таймаут ответа от бэкенда",
        matches,
        detected_service="nginx",
        exemplar_pos_sim=0.78,
        exemplar_neg_sim=0.41,
        rerank_score=0.5,
    )
    assert abs(sig.top1_dense_sim - 0.80) < 1e-6
    assert abs(sig.top1_top2_dense_margin - 0.25) < 1e-6
    assert abs(sig.exemplar_margin - 0.37) < 1e-6
    assert len(sig.as_list()) == SCALAR_FEATURE_COUNT
    assert len(sig.as_list_v3()) == V3_SCALAR_FEATURE_COUNT
    assert len(sig.as_list_v4()) == V4_SCALAR_FEATURE_COUNT
    assert len(sig.as_list_v4_rerank()) == 16


def test_json_mlp_matches_sklearn_logits_and_russian_agreement_gate(tmp_path) -> None:
    """Pure-numpy JSON MLP reproduces sklearn raw logits and passes dense agreement when bm25_hit=0."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=(60, V4_SCALAR_FEATURE_COUNT)).astype(np.float32)
    y = (x[:, 11] + x[:, 14] > 0.0).astype(int)
    mlp = MLPClassifier(hidden_layer_sizes=(8,), activation="relu", alpha=1.0, max_iter=1500, random_state=7)
    mlp.fit(x, y)

    w1 = mlp.coefs_[0].tolist()
    b1 = mlp.intercepts_[0].tolist()
    w2 = mlp.coefs_[1].reshape(-1).tolist()
    b2 = float(mlp.intercepts_[1][0])
    art = JevModelArtifact(
        version="v4-mlp-test",
        model_type="mlp",
        coef=[],
        intercept=0.0,
        platt_a=1.0,
        platt_b=0.0,
        feature_dim=V4_SCALAR_FEATURE_COUNT,
        mlp_w1=w1,
        mlp_b1=b1,
        mlp_w2=w2,
        mlp_b2=b2,
        tau_hi=0.50,
        tau_lo=0.10,
        min_dense_margin=0.03,
    )
    loaded = JevModelArtifact.from_dict(art.to_dict())
    sk_probs = mlp.predict_proba(x[:5])[:, 1]
    for i in range(5):
        assert abs(loaded.predict_proba(x[i]) - float(sk_probs[i])) < 1e-4

    # Russian query with bm25_hit=0 and tiny rrf_margin still passes v4 agreement via dense_margin.
    arb = SREJevArbiter(model_path=tmp_path / "m.json", exemplar_memory=None)
    arb.swap_model(
        JevModelArtifact(
            version="v4-dense-gate",
            coef=[0.0] * V4_SCALAR_FEATURE_COUNT,
            intercept=5.0,
            feature_dim=V4_SCALAR_FEATURE_COUNT,
            tau_hi=0.90,
            tau_lo=0.10,
            min_dense_margin=0.03,
        )
    )
    ru_sig = RetrievalSignals(
        bm25_hit=0.0,
        rrf_margin=0.0001,
        service_match=1.0,
        service_mismatch=0.0,
        top1_top2_dense_margin=0.12,
    )
    dec = arb.route(np.zeros(0, dtype=np.float32), ru_sig, top_source="nginx_504_gateway_timeout.md", detected_service="nginx")
    assert dec.agreement_passed is True
    assert dec.route == "FAST_PATH"


def test_orchestrator_accepts_dense_rank1_for_cyrillic_queries() -> None:
    """Non-ASCII tickets retain dense_rank==1 + service_match; ASCII tickets still require bm25_rank==1."""
    orch = object.__new__(AgentOrchestrator)
    ru_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Ошибка таймаута Nginx"}]
    en_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Nginx gateway timeout"}]
    cand = [
        {
            "source_file": "nginx_504_gateway_timeout.md",
            "formatted_source": "nginx_504_gateway_timeout.md",
            "runbook_content": "# Nginx 504",
            "remediation_content": "Increase proxy_read_timeout",
            "bm25_rank": None,
            "dense_rank": 1,
        }
    ]
    ru_steps: list[str] = []
    ru_rb, _, _ = orch._attach_slow_path_context(
        ru_msgs,
        telemetry=None,
        telemetry_loc=None,
        probe_facts=None,
        initial_matches=cand,
        resolved_service="nginx",
        jev_route="SLOW_PATH",
        jev_confidence=0.5,
        agent_steps=ru_steps,
    )
    assert ru_rb == "nginx_504_gateway_timeout.md"

    en_steps: list[str] = []
    en_rb, _, _ = orch._attach_slow_path_context(
        en_msgs,
        telemetry=None,
        telemetry_loc=None,
        probe_facts=None,
        initial_matches=cand,
        resolved_service="nginx",
        jev_route="SLOW_PATH",
        jev_confidence=0.5,
        agent_steps=en_steps,
    )
    assert en_rb is None


def test_orchestrator_try_fast_path_decouples_exemplar_from_mlp(monkeypatch, tmp_path) -> None:
    """_try_fast_path requests top-5, computes rerank_score, and feeds cold (0,0,0) exemplar features to MLP."""
    from types import SimpleNamespace

    import src.agent.orchestrator as orch_mod
    import src.agent.tools as tools_mod
    from src.jev.features import V4_RERANK_FEATURE_COUNT

    seen: dict[str, object] = {}

    def _fake_search(query: str, n_results: int = 2, preferred_service: str | None = None):
        seen["n_results"] = n_results
        return {
            "matches": [
                {
                    "source_file": "nginx_504_gateway_timeout.md",
                    "title": "Nginx 504",
                    "matched_content": "proxy_read_timeout expired",
                    "rrf_score": 0.03,
                    "relevance_distance": 0.25,
                    "bm25_rank": None,
                },
                {
                    "source_file": "nginx_502_bad_gateway.md",
                    "title": "Nginx 502",
                    "matched_content": "upstream refused",
                    "rrf_score": 0.02,
                    "relevance_distance": 0.45,
                    "bm25_rank": 1,
                },
            ]
        }

    class _FakeMem:
        def __len__(self) -> int:
            return 1

        def lookup(self, emb, detected_service=None):
            return SimpleNamespace(
                best_pos_sim=0.55,
                best_pos_source="nginx_504_gateway_timeout.md",
                best_neg_sim=0.0,
            )

    class _FakeArbiter:
        def __init__(self) -> None:
            self.exemplar_memory = _FakeMem()
            self.active_model = JevModelArtifact(
                version="v5.1-test",
                model_type="linear",
                coef=[0.0] * V4_RERANK_FEATURE_COUNT,
                intercept=0.0,
                feature_dim=V4_RERANK_FEATURE_COUNT,
                uses_reranker=True,
                tau_hi=0.95,
                tau_lo=0.10,
            )

        def route(self, embedding, signals, top_source=None, detected_service=None):
            seen["signals"] = signals
            return SimpleNamespace(route="SLOW_PATH", confidence=0.5)

    monkeypatch.setattr(orch_mod, "search_knowledge_base", _fake_search)
    monkeypatch.setattr(orch_mod.runbook_reranker, "_get_scores", lambda q, docs: [2.5])
    monkeypatch.setattr(
        tools_mod,
        "get_vector_store",
        lambda: SimpleNamespace(generate_embeddings=lambda xs, is_query=False: [np.ones(4, dtype=np.float32)]),
    )
    monkeypatch.setattr(orch_mod.settings, "jev_enabled", True)
    monkeypatch.setattr(orch_mod.settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(orch_mod.settings, "jev_exemplar_sim_threshold", 0.80)

    orch = object.__new__(AgentOrchestrator)
    orch.arbiter = _FakeArbiter()
    _, _, _, route = orch._try_fast_path("Таймаут на прокси Nginx", "nginx", 0.0)
    assert route == "SLOW_PATH"
    assert seen["n_results"] == 5
    sig = seen["signals"]
    assert isinstance(sig, RetrievalSignals)
    assert abs(sig.top1_top2_dense_margin - 0.20) < 1e-6
    assert sig.exemplar_pos_sim == 0.0
    assert sig.exemplar_neg_sim == 0.0
    assert sig.exemplar_margin == 0.0
    assert abs(sig.rerank_score - 2.5) < 1e-6


def test_decoupled_v5_1_blocks_weak_pos_only_ood_shortcut(monkeypatch, tmp_path) -> None:
    """Weak pos-only exemplar (sim=0.55, neg=0.0) must NOT trigger FAST_PATH in decoupled orchestrator + arbiter."""
    import json
    from pathlib import Path
    from types import SimpleNamespace

    import src.agent.orchestrator as orch_mod
    import src.agent.tools as tools_mod
    from src.core.config import settings
    from src.jev.arbiter import SREJevArbiter
    from src.jev.exemplar_memory import ExemplarMemory, ExemplarRecord

    model_path = Path(settings.jev_model_path)
    if not model_path.exists():
        return
    art = JevModelArtifact.from_dict(json.loads(model_path.read_text(encoding="utf-8")))
    dim = int(art.embedding_dim or 1024)
    rng = np.random.default_rng(7)
    base = rng.normal(size=dim).astype(np.float32)
    base /= np.linalg.norm(base)
    orth = rng.normal(size=dim).astype(np.float32)
    orth -= np.dot(orth, base) * base
    orth /= np.linalg.norm(orth)
    # Construct query vectors with exact cosine sim 0.55 (weak) and 0.85 (strong) to base exemplar.
    q_weak = 0.55 * base + float(np.sqrt(1.0 - 0.55**2)) * orth
    q_strong = 0.85 * base + float(np.sqrt(1.0 - 0.85**2)) * orth

    mem = ExemplarMemory(path=tmp_path / "mem.json", embedding_model=art.embedding_model, embedding_dim=dim)
    mem._records = [
        ExemplarRecord(
            id="e1",
            service="nginx",
            runbook_source="nginx_504_gateway_timeout.md",
            label=1,
            sanitized_signature="upstream timed out",
            embedding=base.tolist(),
            timestamp="",
            source="test",
            verified_for_fast_path=True,
        )
    ]
    mem._rebuild_matrix()

    arb = SREJevArbiter(model_path=model_path, exemplar_memory=mem)
    orch = object.__new__(AgentOrchestrator)
    orch.arbiter = arb

    monkeypatch.setattr(
        orch_mod,
        "search_knowledge_base",
        lambda query, n_results=2, preferred_service=None: {
            "matches": [
                {
                    "source_file": "nginx_504_gateway_timeout.md",
                    "title": "Nginx 504",
                    "matched_content": (
                        "proxy timeout\n\n```incident-fingerprint\n"
                        '{"service": "nginx", "error_class": "timeout", "http_code": 504, '
                        '"log_template": "nginx 504 gateway time-out"}\n```'
                    ),
                    "rrf_score": 0.016,
                    "relevance_distance": 0.55,
                    "bm25_rank": None,
                },
                {
                    "source_file": "nginx_502_bad_gateway.md",
                    "title": "Nginx 502",
                    "matched_content": (
                        "upstream refused\n\n```incident-fingerprint\n"
                        '{"service": "nginx", "error_class": "connection_refused", "http_code": 502, '
                        '"log_template": "nginx 502 bad gateway"}\n```'
                    ),
                    "rrf_score": 0.015,
                    "relevance_distance": 0.58,
                    "bm25_rank": 1,
                },
            ]
        },
    )
    monkeypatch.setattr(orch_mod.runbook_reranker, "_get_scores", lambda q, docs: [-3.0])
    monkeypatch.setattr(orch_mod.settings, "jev_enabled", True)
    monkeypatch.setattr(orch_mod.settings, "jev_exemplar_enabled", True)
    monkeypatch.setattr(orch_mod.settings, "jev_exemplar_sim_threshold", 0.80)

    monkeypatch.setattr(
        tools_mod,
        "get_vector_store",
        lambda: SimpleNamespace(
            generate_embeddings=lambda xs, is_query=False: [q_weak],
            get_best_embedding_for_source=lambda src, q: orth,
        ),
    )
    _, _, _, weak_route = orch._try_fast_path("unrelated nginx config question", "nginx", 0.0)
    assert weak_route != "FAST_PATH"

    monkeypatch.setattr(
        tools_mod,
        "get_vector_store",
        lambda: SimpleNamespace(
            generate_embeddings=lambda xs, is_query=False: [q_strong],
            get_best_embedding_for_source=lambda src, q: base,
        ),
    )
    monkeypatch.setattr(orch_mod, "check_service_health", lambda svc: {"status": "unknown"})
    _, _, _, strong_route = orch._try_fast_path("upstream read timeout nginx", "nginx", 0.0)
    assert strong_route == "FAST_PATH"


def test_v7_pair_feature_vector_and_no_reranker_contract() -> None:
    """v7 pair_mode builds 3084d vector, disables MiniLM reranker, and fails safe if doc_embedding missing."""
    import json
    from pathlib import Path

    from src.core.config import settings
    from src.jev.arbiter import SREJevArbiter
    from src.jev.features import build_pair_feature_vector

    q = np.ones(1024, dtype=np.float32)
    d = np.ones(1024, dtype=np.float32)
    vec = build_pair_feature_vector(q, d, RetrievalSignals(), "full_q_no_rr")
    assert vec.shape == (3084,)

    model_path = Path(settings.jev_model_path)
    if not model_path.exists():
        return
    art = JevModelArtifact.from_dict(json.loads(model_path.read_text(encoding="utf-8")))
    assert art.pair_mode == "full_q_no_rr"
    assert art.requires_reranker is False
    arb = SREJevArbiter(model_path=model_path, exemplar_memory=None)
    missing = arb.route(q, RetrievalSignals(bm25_hit=1.0), top_source="nginx_504_gateway_timeout.md", detected_service="nginx")
    assert missing.route == "SLOW_PATH"
    assert missing.reason == "missing_doc_embedding"


def test_vector_store_applies_qwen3_instruction_prefix_to_queries_only() -> None:
    """Qwen3-Embedding prefixes queries with Instruct task prompt while leaving documents raw."""
    from src.rag.vector_store import VectorStoreManager

    vs = object.__new__(VectorStoreManager)
    vs._uses_e5_prefix = False
    vs._uses_qwen3_prefix = True
    q_out = vs._prepare_texts(["Postgres connection refused"], is_query=True)
    d_out = vs._prepare_texts(["# Postgres Pool Exhaustion"], is_query=False)
    assert q_out[0].startswith("Instruct: ")
    assert "Postgres connection refused" in q_out[0]
    assert d_out[0] == "# Postgres Pool Exhaustion"


def test_v9_lora_artifact_embedding_and_onnx_safety_lock(monkeypatch) -> None:
    """v9 LoRA artifact fails safe to SLOW_PATH unless both embedding_model and EMBEDDING_ONNX_PATH match."""
    import json
    from pathlib import Path

    import src.core.config as cfg_mod

    v9_path = Path("data/jev_models/router_model_v9_lora.json")
    assert v9_path.exists()
    art = JevModelArtifact.from_dict(json.loads(v9_path.read_text(encoding="utf-8")))
    assert art.embedding_model == "Qwen/Qwen3-Embedding-0.6B-LoRA-v1"
    assert art.requires_onnx is True
    assert art.requires_reranker is False
    assert art.pair_mode == "full_q_no_rr"
    assert art.version.startswith(("v10_lora_v1_clean_cal", "v10_2_lora_v1_sym_dense"))
    assert art.runbook_bg_stats is not None and "__global__" in art.runbook_bg_stats
    assert art.zcol_gate is not None
    assert art.tau_hi == 0.73
    # Regression guard against dense-only RRF train/serve skew (mean must reflect hybrid sum_rrf > 0.018).
    assert art.scaler_mean is not None and art.scaler_scale is not None
    assert 0.018 <= art.scaler_mean[-12] <= 0.034, f"Unexpected rrf_top1 mean={art.scaler_mean[-12]}"
    assert art.scaler_scale[-12] >= 0.0005, f"Collapsed rrf_top1 scale={art.scaler_scale[-12]} (unmerged BM25/dense RRF?)"

    q = np.ones(1024, dtype=np.float32)
    sig = RetrievalSignals(bm25_hit=1.0, service_match=1.0, top1_top2_dense_margin=0.2)
    arb = SREJevArbiter(model_path=v9_path, exemplar_memory=None)

    # 1. Default base Qwen3 model -> blocked.
    monkeypatch.setattr(cfg_mod.settings, "embedding_model", "Qwen/Qwen3-Embedding-0.6B-Q")
    monkeypatch.setattr(cfg_mod.settings, "embedding_onnx_path", "")
    d1 = arb.route(q, sig, top_source="nginx_504_gateway_timeout.md", detected_service="nginx", doc_embedding=q)
    assert d1.route == "SLOW_PATH"
    assert d1.reason == "embedding_model_mismatch"

    # 2. Matching embedding_model but missing EMBEDDING_ONNX_PATH -> still blocked.
    monkeypatch.setattr(cfg_mod.settings, "embedding_model", "Qwen/Qwen3-Embedding-0.6B-LoRA-v1")
    monkeypatch.setattr(cfg_mod.settings, "embedding_onnx_path", "")
    d2 = arb.route(q, sig, top_source="nginx_504_gateway_timeout.md", detected_service="nginx", doc_embedding=q)
    assert d2.route == "SLOW_PATH"
    assert d2.reason == "embedding_model_mismatch"

    # 3. Both set -> lock cleared, model executes without error.
    monkeypatch.setattr(cfg_mod.settings, "embedding_onnx_path", "data/external/lora_v1/model_fp16.onnx")
    d3 = arb.route(q, sig, top_source="nginx_504_gateway_timeout.md", detected_service="nginx", doc_embedding=q)
    assert d3.reason != "embedding_model_mismatch"


def test_shipped_pair_models_have_hybrid_rrf_scale() -> None:
    """Every shipped pair-mode router artifact must be scaled on hybrid sum_rrf, not dense-only 1/(60+rank)."""
    import json
    from pathlib import Path

    for rel in ("data/jev_models/router_model.json", "data/jev_models/router_model_v9_lora.json"):
        path = Path(rel)
        art = JevModelArtifact.from_dict(json.loads(path.read_text(encoding="utf-8")))
        assert art.scaler_mean is not None and art.scaler_scale is not None
        rrf_mean = art.scaler_mean[-12]
        rrf_scale = art.scaler_scale[-12]
        assert 0.018 <= rrf_mean <= 0.034, f"{rel}: rrf_top1 mean={rrf_mean} looks dense-only"
        assert rrf_scale >= 0.0005, f"{rel}: rrf_top1 scale={rrf_scale} collapsed"


def test_last_token_pool_left_and_right_padding() -> None:
    """_last_token_pool matches Qwen3-Embedding pooling for both left- and right-padded batches."""
    from src.rag.vector_store import _last_token_pool

    hidden = np.arange(2 * 4 * 3, dtype=np.float32).reshape(2, 4, 3)
    left_mask = np.asarray([[0, 0, 1, 1], [0, 1, 1, 1]], dtype=np.int64)
    np.testing.assert_array_equal(_last_token_pool(hidden, left_mask), hidden[:, -1])

    right_mask = np.asarray([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=np.int64)
    expected = np.stack([hidden[0, 1], hidden[1, 2]], axis=0)
    np.testing.assert_array_equal(_last_token_pool(hidden, right_mask), expected)


def test_fast_path_shadow_mode_logs_and_forces_slow_path(tmp_path) -> None:
    """When jev_shadow_mode=True, run_fast_path logs sanitized decision but never skips LLM."""
    import json
    from types import SimpleNamespace

    from src.agent.fast_path import run_fast_path

    shadow_file = tmp_path / "shadow.jsonl"
    arb = SREJevArbiter(model_path=tmp_path / "m.json", exemplar_memory=None)
    arb.swap_model(
        JevModelArtifact(
            version="shadow-test-v1",
            coef=[0.0] * V4_SCALAR_FEATURE_COUNT,
            intercept=5.0,
            feature_dim=V4_SCALAR_FEATURE_COUNT,
            tau_hi=0.50,
            tau_lo=0.10,
            min_dense_margin=0.03,
        )
    )
    fake_settings = SimpleNamespace(
        jev_enabled=True,
        jev_exemplar_enabled=False,
        jev_shadow_mode=True,
        jev_shadow_log_path=str(shadow_file),
    )
    report, conf, matches, route = run_fast_path(
        arb,
        "FATAL: nginx upstream timeout Authorization: Bearer secret_tok_1234567890",
        "nginx",
        0.0,
        search_fn=lambda **kw: {
            "matches": [
                {
                    "source_file": "nginx_504_gateway_timeout.md",
                    "title": "Nginx 504",
                    "matched_content": "upstream timed out",
                    "rrf_score": 0.03,
                    "relevance_distance": 0.15,
                    "bm25_rank": 1,
                }
            ]
        },
        health_fn=lambda svc: {"status": "unknown"},
        reranker=SimpleNamespace(_get_scores=lambda q, docs: [0.0]),
        settings_obj=fake_settings,
    )
    assert report is None
    assert route == "SLOW_PATH"
    assert conf >= 0.50
    assert len(matches) == 1
    lines = shadow_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["would_route"] == "FAST_PATH"
    assert rec["model_version"] == "shadow-test-v1"
    assert rec["top_source"] == "nginx_504_gateway_timeout.md"
    assert "secret_tok_1234567890" not in rec["query_excerpt"]
