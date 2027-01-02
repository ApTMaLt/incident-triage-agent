"""Centralized application settings using Pydantic Settings."""

from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Base directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"
CONFIG_DIR = PROJECT_ROOT / "config"


class Settings(BaseSettings):
    """Application configuration with environment variable override support."""

    # Application Metadata
    app_name: str = "AIOps Incident Triage Agent"
    app_version: str = "4.3.0"
    debug: bool = False
    log_level: str = "INFO"

    # Project Paths
    project_root: Path = PROJECT_ROOT
    system_prompt_path: Path = PROMPTS_DIR / "system_prompt.txt"
    tool_definitions_path: Path = PROMPTS_DIR / "tool_definitions.json"
    report_prompt_path: Path = PROMPTS_DIR / "report_prompt.txt"
    services_config_path: Path = CONFIG_DIR / "services.json"
    runbook_rules_path: Path = CONFIG_DIR / "runbook_rules.json"
    log_parser_rules_path: Path = CONFIG_DIR / "log_parser_rules.json"

    # LLM Inference Configuration (OpenAI-compatible / Ollama / llama.cpp / vLLM)
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: str = Field(default="", repr=False)
    llm_temperature: float = 0.2
    ollama_host: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5-coder:7b"
    ollama_timeout_seconds: float = 120.0
    inference_queue_timeout_seconds: float = 5.0
    max_concurrent_inferences: int = 1
    max_react_turns: int = 5
    # "single_turn" gathers evidence deterministically then runs 1 LLM synthesis call; "react" uses multi-turn tool calling.
    agent_mode: str = "single_turn"
    # Equivalent public DeepSeek API reference rates (USD per 1M tokens, off-peak).
    # Used only to estimate what the same tokens would cost on a paid public endpoint;
    # a corporate/free endpoint still reports $0.00 actual spend.
    llm_input_cost_per_1m_usd: float = 0.15
    llm_output_cost_per_1m_usd: float = 0.60

    # ChromaDB & RAG Configuration
    runbooks_dir: Path = PROJECT_ROOT / "data" / "runbooks"
    runbooks_drafts_dir: Path = PROJECT_ROOT / "data" / "runbooks_drafts"
    chroma_db_path: str = str(PROJECT_ROOT / "data" / "chroma_db")
    chroma_collection_name: str = "incident_runbooks"
    fastembed_cache_dir: Path = PROJECT_ROOT / "data" / "fastembed_cache"
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B-Q"
    # Optional local ONNX embedding model (e.g. merged LoRA model_fp16.onnx with sibling tokenizer.json).
    embedding_onnx_path: str = ""
    embedding_onnx_max_len: int = 512
    # Opt-in whole-runbook indexing (1 document per runbook truncated to embedding_whole_max_chars).
    embedding_whole_runbook: bool = False
    embedding_whole_max_chars: int = 1600
    cosine_threshold: float | None = None
    rrf_k: int = 60
    reranker_enabled: bool = False
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_top_k: int = 10
    default_top_k: int = 2
    chunk_max_chars: int = 1200
    chunk_overlap_chars: int = 150
    max_context_runbook_chars: int = 5000
    max_context_raw_log_chars: int = 6000

    # Network Diagnostic Socket & Telemetry SLO Configuration
    default_service_host: str = "127.0.0.1"
    socket_timeout: float = 0.5
    demo_mode: bool = False
    slo_latency_threshold_ms: float = 1000.0
    slo_latency_baseline_multiplier: float = 5.0

    # Read-Only Infrastructure Connectors (optional; return not_configured when unset)
    prometheus_url: str = ""
    prometheus_token: str = Field(default="", repr=False)
    loki_url: str = ""
    loki_token: str = Field(default="", repr=False)
    loki_service_label: str = "service"
    loki_alert_enrichment_enabled: bool = True
    jaeger_url: str = ""
    jaeger_token: str = Field(default="", repr=False)
    k8s_api_url: str = ""
    k8s_bearer_token: str = Field(default="", repr=False)
    k8s_ca_cert: str = ""
    connector_timeout_seconds: float = 5.0
    # Opt-in live Loki log-anomaly fusion (honors Wave 5 opt-in verdict).
    multimodal_live_logs_enabled: bool = False
    # Opt-in HA backend (PostgreSQL + pgvector). Leave empty for default single-replica SQLite + ChromaDB.
    postgres_dsn: str = Field(default="", repr=False)
    pgvector_table: str = "runbook_embeddings"

    # Security, Webhooks, Persistence & Upload Limits (secrets masked in logs)
    api_key: str = Field(default="", repr=False)
    allow_unauthenticated: bool = True
    telegram_bot_token: str = Field(default="", repr=False)
    allowed_telegram_chat_ids: str = ""
    max_upload_bytes: int = 1_048_576
    alert_dedup_ttl_seconds: float = 300.0
    state_db_path: str = str(PROJECT_ROOT / "data" / "state.db")
    event_logs_path: str = str(PROJECT_ROOT / "data" / "event_logs" / "historical_traces.csv")

    # SRE-Jev Cascade Router & Continual Learning
    # Optional preset profile: default | lora | shadow | strict (explicit env vars always take precedence).
    jev_profile: str = "default"
    jev_enabled: bool = True
    jev_model_path: str = str(PROJECT_ROOT / "data" / "jev_models" / "router_model.json")
    jev_feedback_path: str = str(PROJECT_ROOT / "data" / "jev_models" / "feedback_dataset.jsonl")
    # Shadow mode: evaluate and log every SRE-Jev / ExemplarMemory decision, but always route to SLOW_PATH.
    jev_shadow_mode: bool = False
    jev_shadow_log_path: str = str(PROJECT_ROOT / "data" / "jev_models" / "shadow_decisions.jsonl")
    jev_timeout_seconds: float = 2.0
    jev_confidence_threshold: float = 0.90
    # 0.0 => derive theoretical single-rank RRF gap 1/(rrf_k+1) - 1/(rrf_k+2) dynamically.
    jev_min_rrf_margin: float = 0.0
    # Non-parametric Exemplar Memory (cosine kNN over verified feedback embeddings).
    jev_exemplar_enabled: bool = True
    jev_exemplar_path: str = str(PROJECT_ROOT / "data" / "jev_models" / "exemplar_memory.db")
    jev_exemplar_sim_threshold: float = 0.90
    jev_exemplar_margin: float = 0.05
    jev_exemplar_ttl_days: int = Field(default=90, ge=0)
    jev_exemplar_min_approvals: int = Field(default=2, ge=1)
    jev_exemplar_normalize_entities: bool = False
    # Risk-tiered gray-zone routing (SAFE_READONLY diagnostics + escalation CTA).
    jev_assist_enabled: bool = False
    jev_assist_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    # Opt-in Stage-1.5 single-pair CPU cross-encoder verifier for gray-zone candidates
    # (only multilingual model supported out of the box by fastembed 0.8.x).
    jev_stage15_enabled: bool = False
    jev_stage15_model: str = "jinaai/jina-reranker-v2-base-multilingual"
    jev_stage15_min_p: float = Field(default=0.30, ge=0.0, le=1.0)
    jev_stage15_fast_threshold: float = 0.85
    jev_stage15_abstain_threshold: float = 0.15
    jev_stage15_timeout_seconds: float = Field(default=0.8, gt=0.0)
    # Opt-in bounded Teacher-LLM exemplar cluster expansion (shorter TTL, never overrides human_verified).
    jev_teacher_expansion_ttl_days: int = Field(default=30, ge=0)
    # Fraction of live FAST_PATH decisions sampled into jev_shadow_log_path for blind-spot auditing.
    jev_audit_sample_rate: float = Field(default=0.05, ge=0.0, le=1.0)

    # Structural incident fingerprint gate before FAST_PATH.
    # incomplete_to_assist: default — match -> FAST_PATH, incomplete (no conflict) -> read-only FAST_ASSIST,
    #   mismatch/ambiguous/invalid -> SAFE_ABSTAIN;
    # strict: any incomplete fingerprint blocks FAST_PATH;
    # veto: allow incomplete when paired with a calibrated router/exemplar hit (use only with clean L1);
    # lenient: allow incomplete only when both sides are incomplete;
    # off: disable gate.
    jev_fingerprint_policy: str = "incomplete_to_assist"

    # Verification-probe gate before FAST_PATH.
    # abstain: unavailable/timeout/error probe blocks FAST_PATH (fail-closed default);
    # allow_unavailable: only an unavailable probe may pass without confirmation;
    # timeout/error/contradicted/invalid always block.
    jev_probe_policy: str = "abstain"
    # allow: runbooks without a verification-probe block remain eligible for FAST_PATH.
    jev_probe_missing_policy: str = "allow"
    jev_probe_enabled: bool = True
    jev_probe_timeout_seconds: float = 3.0
    # Comma-separated service=container mapping, e.g. "postgresql=pg-main,redis=cache-main".
    jev_probe_docker_containers: str = ""
    jev_probe_pg_dsn: str = Field(default="", repr=False)
    jev_probe_pg_user: str = "app"
    jev_probe_pg_database: str = "shop"
    jev_probe_redis_url: str = Field(default="", repr=False)
    jev_probe_k8s_namespace: str = "default"
    jev_probe_prometheus_url: str = ""

    # API CORS Origins & Bot HTTP Client Target
    api_base_url: str = ""
    cors_origins: list[str] = [
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:3000",
    ]

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def _apply_jev_profile(self) -> "Settings":
        """Apply cohesive JEV_PROFILE presets without overriding explicitly supplied fields."""
        profile = (self.jev_profile or "default").strip().lower()
        presets: dict[str, dict[str, object]] = {
            "lora": {
                "embedding_model": "Qwen/Qwen3-Embedding-0.6B-LoRA-v1",
                "embedding_onnx_path": str(PROJECT_ROOT / "data" / "external" / "lora_v1" / "model_fp16.onnx"),
                "embedding_whole_runbook": True,
                "jev_model_path": str(PROJECT_ROOT / "data" / "jev_models" / "router_model_v9_lora.json"),
                "jev_assist_enabled": True,
                "jev_exemplar_sim_threshold": 0.90,
            },
            "shadow": {
                "jev_enabled": True,
                "jev_shadow_mode": True,
                "jev_audit_sample_rate": 1.0,
            },
            "strict": {
                "jev_fingerprint_policy": "strict",
                "jev_probe_policy": "abstain",
                "jev_exemplar_min_approvals": 2,
                "jev_exemplar_sim_threshold": 0.92,
            },
        }
        for field_name, value in presets.get(profile, {}).items():
            if field_name not in self.model_fields_set:
                setattr(self, field_name, value)
        return self

    @property
    def effective_llm_base_url(self) -> str:
        """Return configured OpenAI-compatible base URL or derive from OLLAMA_HOST/v1."""
        explicit = self.llm_base_url.strip().rstrip("/")
        if explicit:
            return explicit
        return f"{self.ollama_host.rstrip('/')}/v1"

    @property
    def effective_llm_model(self) -> str:
        """Return configured LLM model name or fall back to OLLAMA_MODEL."""
        explicit = self.llm_model.strip()
        return explicit if explicit else self.ollama_model

    def estimate_llm_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Estimate equivalent public API cost in USD from token counts."""
        cost = (
            max(0, prompt_tokens) / 1_000_000 * self.llm_input_cost_per_1m_usd
            + max(0, completion_tokens) / 1_000_000 * self.llm_output_cost_per_1m_usd
        )
        return round(cost, 8)

    @property
    def effective_min_rrf_margin(self) -> float:
        """Return explicit RRF margin override or theoretical single-rank gap for active rrf_k."""
        if self.jev_min_rrf_margin > 0:
            return self.jev_min_rrf_margin
        return (1.0 / (self.rrf_k + 1)) - (1.0 / (self.rrf_k + 2))

    @property
    def parsed_allowed_chat_ids(self) -> set[int]:
        """Parse comma-separated Telegram chat IDs into a set of integers."""
        result: set[int] = set()
        for raw_item in self.allowed_telegram_chat_ids.split(","):
            token = raw_item.strip()
            if not token:
                continue
            try:
                result.add(int(token))
            except ValueError:
                continue
        return result


settings = Settings()
