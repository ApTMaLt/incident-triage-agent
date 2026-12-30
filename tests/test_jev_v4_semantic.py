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


def test_orchestrator_try_fast_path_wires_live_v4_1_features(monkeypatch, tmp_path) -> None:
    """_try_fast_path requests top-5, scopes exemplar_pos_sim to top_source, and computes rerank_score."""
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
            # Matching top_source -> exemplar_pos_sim must populate!
            return SimpleNamespace(
                best_pos_sim=0.73,
                best_pos_source="nginx_504_gateway_timeout.md",
                best_neg_sim=0.22,
            )

    class _FakeArbiter:
        def __init__(self) -> None:
            self.exemplar_memory = _FakeMem()
            self.active_model = JevModelArtifact(
                version="v4.1-test",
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

    orch = object.__new__(AgentOrchestrator)
    orch.arbiter = _FakeArbiter()
    _, _, _, route = orch._try_fast_path("Таймаут на прокси Nginx", "nginx", 0.0)
    assert route == "SLOW_PATH"
    assert seen["n_results"] == 5
    sig = seen["signals"]
    assert isinstance(sig, RetrievalSignals)
    assert abs(sig.top1_top2_dense_margin - 0.20) < 1e-6
    assert abs(sig.exemplar_pos_sim - 0.73) < 1e-6
    assert abs(sig.exemplar_neg_sim - 0.22) < 1e-6
    assert abs(sig.rerank_score - 2.5) < 1e-6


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
