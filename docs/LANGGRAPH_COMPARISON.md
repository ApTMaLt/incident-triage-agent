# Comparison: Pure-Python `AgentOrchestrator` vs LangGraph `StateGraph`

This document records a controlled, apples-to-apples comparison on branch `feat/langgraph-comparison`. Both orchestrators share the exact same:
- `OpenAICompatibleLLMClient` (`/v1/chat/completions`)
- Tools (`LogParser`, `KnowledgeSearchTool` with BM25+RRF, `NetworkDiagnostics`)
- Guardrails (`LogSanitizer`, `CommandRiskGuardrail`, `ContextBuilder` budgets, `ReportBuilder` + `runbook_relevant`)
- `IncidentReport` Pydantic v2 schema

## Measured Results (`scripts/compare_orchestrators.py --limit 6 --replay`)

To isolate orchestration overhead from local GPU speed while still running the **real** RAG retriever, ChromaDB, TCP probes, sanitizer, and guardrails, we used `--replay` (deterministic scripted LLM responses across 4 diverse EN positives + 2 OOD negatives):

| Metric | Pure Python (`AgentOrchestrator`) | LangGraph (`LangGraphOrchestrator` + `MemorySaver`) | Delta |
|---|---:|---:|---|
| **Orchestrator LOC** | **`180`** | `282` | `+102 LOC` (`+56.7%`) |
| **Extra packages installed** | **`0`** | `22` (`langgraph`, `langchain-core`, `langsmith`, `httpx2`, `ormsgpack`, `zstandard`, etc.) | Significant dependency footprint |
| **Runbook Hit Rate** | `1.000` | `1.000` | Identical |
| **Abstention Rate** | `1.000` | `1.000` | Identical |
| **Mean Trace Steps** | `2.00` | `2.00` | Identical |
| **Warm OOD latency (#28, #29)** | **`21.2 / 22.9 ms`** | `33.4 / 35.4 ms` | **`+12 ms`** LangGraph overhead |
| **Warm socket + RAG (#2, #3, #4)** | `1091 / 62 / 1564 ms` | `1072 / 50 / 1575 ms` | Negligible vs LLM latency |

*(Note: Case #1 on Pure Python included the one-time cold ONNX FastEmbed model load `2609 ms`.)*

## Live Local GPU Observation (GTX 1060 6GB)

- **Short prompt (`58` tokens):**
  - Ollama (`qwen2.5-devops:7b`): `15.26 tok/s` plain, `15.40 tok/s` `json_schema`, **`4199 MiB`** VRAM
  - `llama.cpp` (`llama-server` CUDA, same GGUF): **`21.14 tok/s`** plain (`+38.5%`), `12.27 tok/s` `json_schema`, `4567 MiB` VRAM
- **Full ReAct prompt (`2511` tokens):** Ollama dropped to `2.00 tok/s` (`>240s` for `481` tokens), triggering our timeout guard cleanly (`ModelInferenceError`). For interactive local testing, using a faster OpenAI-compatible cloud endpoint (e.g., Groq/OpenRouter) or a smaller model keeps full E2E latency in seconds.

## Verdict: When to Choose Which?

- **Stay on Pure Python (`main`):** when the graph is small and mostly linear (1 model, 3 tools, early exit, post-loop safety net). You get **36% less code**, **22 fewer dependencies**, simpler stack traces, and zero framework churn.
- **Adopt LangGraph (`feat/langgraph-comparison`):** when you genuinely need **branching multi-agent topologies**, **persistent checkpointing / replay / time-travel debugging**, or **human-in-the-loop pause/resume** across turns. Its runtime overhead (~12 ms) is negligible compared to LLM inference.
