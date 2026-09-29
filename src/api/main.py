"""FastAPI REST API for AI SRE Incident Triage Agent."""

import logging
from contextlib import asynccontextmanager
from typing import Dict, Any, List
import ollama
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from src.schemas.incident import (
    IncidentReport,
    AnalyzeRequest,
    RunbookCreateRequest,
)
from src.agent.orchestrator import AgentOrchestrator
from src.agent.tools import get_vector_store

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("incident_api")

# Global instances
orchestrator: AgentOrchestrator = None
vector_store = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize singleton components on API startup."""
    global orchestrator, vector_store
    logger.info("Initializing SRE Agent Orchestrator and Vector Store...")
    vector_store = get_vector_store()
    orchestrator = AgentOrchestrator(model_name="qwen2.5-devops:7b")
    logger.info("AIOps Triage API is ready.")
    yield
    logger.info("Shutting down AIOps Triage API.")


app = FastAPI(
    title="AIOps Incident Triage Agent API",
    description="Automated SRE incident analysis using local Ollama (GPU) and ChromaDB RAG (CPU).",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", summary="Health check for GPU/Ollama and ChromaDB")
def health_check() -> Dict[str, Any]:
    """Check GPU Ollama connectivity, active model availability, and ChromaDB vector count."""
    ollama_status = "unreachable"
    model_found = False

    try:
        client = ollama.Client(host="http://localhost:11434")
        models_info = client.list()
        # Parse model list
        model_names = [m.model for m in models_info.models] if hasattr(models_info, "models") else []
        model_found = any("qwen2.5-devops" in m for m in model_names)
        ollama_status = "healthy"
    except Exception as exc:
        logger.error(f"Ollama health check error: {exc}")

    vs_count = 0
    vs_status = "offline"
    try:
        store = get_vector_store()
        vs_count = store.count()
        vs_status = "healthy"
    except Exception as exc:
        logger.error(f"ChromaDB health check error: {exc}")

    is_overall_healthy = (ollama_status == "healthy") and (vs_status == "healthy")

    return {
        "status": "healthy" if is_overall_healthy else "degraded",
        "ollama": {
            "status": ollama_status,
            "target_model": "qwen2.5-devops:7b",
            "model_present": model_found,
        },
        "chromadb": {
            "status": vs_status,
            "indexed_runbooks_count": vs_count,
        },
    }


@app.post(
    "/api/v1/analyze",
    response_model=IncidentReport,
    summary="Analyze incident log using agentic ReAct loop",
)
def analyze_log(payload: AnalyzeRequest) -> IncidentReport:
    """Analyze raw error log or stacktrace, query RAG runbooks, and generate structured IncidentReport."""
    if not payload.raw_log.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The 'raw_log' field cannot be empty.",
        )

    try:
        report = orchestrator.analyze_incident(
            raw_log=payload.raw_log,
            service=payload.service,
        )
        return report
    except Exception as exc:
        logger.exception("Incident analysis failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Analysis pipeline error: {str(exc)}",
        )


@app.post(
    "/api/v1/runbooks",
    summary="Add new runbook to knowledge base on the fly",
    status_code=status.HTTP_201_CREATED,
)
def create_runbook(payload: RunbookCreateRequest) -> Dict[str, Any]:
    """Dynamically embed and persist a new incident runbook in ChromaDB."""
    try:
        store = get_vector_store()
        doc_id = f"runbook_{payload.error_type}"
        store.add_documents(
            ids=[doc_id],
            documents=[payload.content],
            metadatas=[{
                "source_file": f"{payload.error_type}.md",
                "title": payload.title,
                "error_type": payload.error_type,
            }],
        )
        return {
            "status": "created",
            "id": doc_id,
            "title": payload.title,
            "total_runbooks": store.count(),
        }
    except Exception as exc:
        logger.exception("Failed to insert runbook")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Runbook creation failed: {str(exc)}",
        )
