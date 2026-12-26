"""Health check DTO schemas for LLM inference and vector store."""

from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field


class OllamaHealthDTO(BaseModel):
    """Health status and model availability of local GPU Ollama inference engine."""

    model_config = ConfigDict(str_strip_whitespace=True)

    status: str = Field(
        ...,
        description="Ollama connectivity status ('healthy', 'unreachable', or 'degraded')",
        examples=["healthy"],
    )
    target_model: str = Field(
        ...,
        description="Configured LLM model name used for incident triage",
        examples=["qwen2.5-devops:7b"],
    )
    model_present: bool = Field(
        ...,
        description="Whether target model is pulled and ready in local Ollama storage",
        examples=[True],
    )


class ChromaDBHealthDTO(BaseModel):
    """Health status and indexed document count of ChromaDB vector store."""

    model_config = ConfigDict(str_strip_whitespace=True)

    status: str = Field(
        ...,
        description="ChromaDB persistent client status ('healthy' or 'offline')",
        examples=["healthy"],
    )
    indexed_runbooks_count: int = Field(
        ...,
        ge=0,
        description="Total number of embedded runbooks currently indexed in vector store",
        examples=[20],
    )


class SystemHealthResponse(BaseModel):
    """Overall system operational health response schema."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra=cast(
            dict[str, Any],
            {
                "example": {
                    "status": "healthy",
                    "ollama": {
                        "status": "healthy",
                        "target_model": "qwen2.5-devops:7b",
                        "model_present": True,
                    },
                    "chromadb": {
                        "status": "healthy",
                        "indexed_runbooks_count": 20,
                    },
                }
            },
        ),
    )

    status: str = Field(
        ...,
        description="Aggregated operational status ('healthy' or 'degraded')",
        examples=["healthy"],
    )
    ollama: OllamaHealthDTO = Field(
        ...,
        description="GPU LLM inference engine connectivity and model state",
    )
    chromadb: ChromaDBHealthDTO = Field(
        ...,
        description="ChromaDB vector store connectivity and collection status",
    )
