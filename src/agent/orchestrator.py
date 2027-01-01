"""Agent Orchestrator implementing autonomous ReAct tool-calling loop with Ollama and ChromaDB RAG."""

import inspect
import json
import logging
import threading
import time
import uuid
from typing import Any

import numpy as np

from src.agent.context_builder import (
    ensure_missing_context,
    format_socket_badge,
    format_tool_step,
    prepare_initial_messages,
    truncate_runbook_context,
)
from src.agent.incident_fingerprint import (
    IncidentFingerprint,
    apply_fingerprint_policy,
    compare_fingerprints,
    extract_incident_fingerprint,
    find_sibling_fingerprints,
    fingerprint_from_runbook_metadata,
)
from src.agent.prompts import (
    get_report_prompt,
    get_single_turn_system_prompt,
    get_system_prompt,
    get_tool_definitions,
)
from src.agent.readonly_probes import ProbeResult, format_probe_context
from src.agent.report_builder import finalize_report
from src.agent.service_detector import detect_target_service
from src.agent.telemetry_localizer import (
    format_telemetry_context,
    localize_from_telemetry,
)
from src.agent.tool_parser import extract_tool_calls, normalize_tool_arguments
from src.agent.tools import (
    check_service_health,
    discover_process_trace,
    parse_log_stacktrace,
    search_knowledge_base,
)
from src.agent.tools.log_parser import (
    extract_high_signal_query,
    is_healthy_telemetry_only,
    strip_transport_wrappers,
)
from src.agent.verification_probe import (
    VerificationProbeGate,
    apply_probe_policy,
    parse_runbook_metadata,
)
from src.connectors import k8s_inspect_pod, query_loki_logs, query_prometheus
from src.core.config import settings
from src.core.exceptions import ModelBusyError, ModelInferenceError
from src.core.metrics import metrics_registry
from src.core.observability import log_stage_duration
from src.core.ollama_client import get_llm_client
from src.core.sanitizer import sanitize_log
from src.jev.arbiter import SREJevArbiter, jev_arbiter
from src.jev.features import (
    SCALAR_FEATURE_COUNT,
    V3_SCALAR_FEATURE_COUNT,
    V4_NO_EXEMPLAR_FEATURE_COUNT,
    V4_RERANK_FEATURE_COUNT,
    V4_SCALAR_FEATURE_COUNT,
    extract_retrieval_signals,
)
from src.rag.reranker import runbook_reranker
from src.rag.runbook_service import runbook_service
from src.schemas.incident import ExecutionRoute, IncidentReport

logger = logging.getLogger(__name__)
_inference_semaphore = threading.Semaphore(max(1, settings.max_concurrent_inferences))


def _load_runbook_metadata_content(source_file: str, fallback_content: str) -> str:
    """Load full runbook text for metadata parsing, falling back to retrieved content.

    Metadata blocks (``incident-fingerprint`` / ``verification-probe``) are appended
    to the end of a runbook and may live in a chunk that is not part of the
    retrieved ``runbook_content`` (matched section + remediation). Reading the
    runbook file by ``source_file`` keeps the gate independent of chunk layout.
    """
    if source_file:
        try:
            path = runbook_service.runbooks_dir / source_file
            if path.is_file():
                return path.read_text(encoding="utf-8")
        except OSError:
            pass
    return fallback_content


class AgentOrchestrator:
    """Orchestrates incident triage reasoning and tool execution loop."""

    def __init__(
        self,
        model_name: str | None = None,
        ollama_host: str | None = None,
        arbiter: SREJevArbiter | None = None,
    ):
        self.model_name = model_name or settings.effective_llm_model
        self.ollama_host = ollama_host or settings.effective_llm_base_url
        self.llm_client = get_llm_client(host=self.ollama_host)
        self.ollama_client = self.llm_client
        self.arbiter = arbiter or jev_arbiter
        self.tool_map = {
            "search_knowledge_base": search_knowledge_base,
            "parse_log_stacktrace": parse_log_stacktrace,
            "check_service_health": check_service_health,
            "discover_process_trace": discover_process_trace,
            "query_prometheus": query_prometheus,
            "query_loki_logs": query_loki_logs,
            "k8s_inspect_pod": k8s_inspect_pod,
        }

    def _execute_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute a local python tool function safely."""
        handler = self.tool_map.get(tool_name)
        if not handler:
            return {"error": f"Tool '{tool_name}' is not recognized"}
        try:
            result = handler(**arguments)
            return result if isinstance(result, dict) else {"result": result}
        except (RuntimeError, ValueError, KeyError, OSError, TypeError) as exc:
            return {"error": f"Execution of '{tool_name}' failed: {exc!s}"}

    @staticmethod
    def _matches_service(match: dict[str, Any], service: str | None) -> bool:
        """Return True if the hinted service name appears in the runbook source_file or title."""
        if not service or not service.strip():
            return False
        token = service.strip().lower()
        haystack = f"{match.get('source_file', '')} {match.get('title', '')}".lower()
        return token in haystack

    @staticmethod
    def _accumulate_usage(accumulator: dict[str, int], response: dict[str, Any]) -> None:
        """Add token usage from one LLM response into the per-incident accumulator."""
        usage = response.get("usage") or {}
        if not isinstance(usage, dict):
            return
        for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
            try:
                accumulator[key] = accumulator.get(key, 0) + max(0, int(usage.get(key) or 0))
            except (TypeError, ValueError):
                continue

    def _run_tool_calling_loop(
        self,
        messages: list[dict[str, Any]],
        max_turns: int,
        agent_steps: list[str],
        service: str | None = None,
        initial_matched_runbook: str | None = None,
        initial_service_match: bool = False,
        usage_accumulator: dict[str, int] | None = None,
    ) -> tuple[str | None, str | None, str | None]:
        """Execute iterative ReAct tool calling turns with Ollama."""
        matched_runbook: str | None = initial_matched_runbook
        service_health: str | None = None
        process_trace: str | None = None
        tool_cache: dict[tuple[str, str], dict[str, Any]] = {}

        for turn in range(1, max_turns + 1):
            response = self.ollama_client.chat(
                model=self.model_name,
                messages=messages,
                tools=get_tool_definitions(),
            )
            if usage_accumulator is not None:
                self._accumulate_usage(usage_accumulator, response)
            assistant_msg = response["message"]
            messages.append(assistant_msg)

            tool_calls = extract_tool_calls(assistant_msg)
            if not tool_calls:
                break

            # Strict OpenAI-compatible endpoints require every tool result to carry
            # the matching tool_call_id and every assistant tool call to have an id.
            native_tool_calls = assistant_msg.get("tool_calls")
            if not native_tool_calls:
                native_tool_calls = []
                assistant_msg["tool_calls"] = native_tool_calls
            for tool_call in tool_calls:
                if not tool_call.get("id"):
                    tool_call["id"] = f"call_{uuid.uuid4().hex[:24]}"
                if tool_call not in native_tool_calls:
                    native_tool_calls.append(
                        {
                            "id": tool_call["id"],
                            "type": "function",
                            "function": tool_call.get("function", {}),
                        }
                    )

            for tool_call in tool_calls:
                func_name = tool_call["function"]["name"]
                args = normalize_tool_arguments(tool_call["function"].get("arguments", {}))
                cache_key = (func_name, json.dumps(args, sort_keys=True, ensure_ascii=False))
                if cache_key in tool_cache:
                    tool_result = tool_cache[cache_key]
                    logger.info("ReAct turn %d: reusing cached result for '%s'", turn, func_name)
                else:
                    logger.info("ReAct turn %d: invoking tool '%s' with args=%s", turn, func_name, args)
                    tool_result = self._execute_tool(func_name, args)
                    tool_cache[cache_key] = tool_result
                agent_steps.append(format_tool_step(turn, func_name, args, tool_result))

                if func_name == "search_knowledge_base" and tool_result.get("matches"):
                    top = tool_result["matches"][0]
                    match_source = str(top.get("source_file") or "runbook.md")
                    candidate_source = str(
                        top.get("formatted_source")
                        or runbook_service.format_source(match_source, top.get("runbook_content", ""))
                    )
                    if initial_service_match and initial_matched_runbook and not self._matches_service(top, service):
                        agent_steps.append(
                            f"Guardrail: kept initial service-matched runbook '{initial_matched_runbook}' "
                            f"over unrelated query match '{match_source}'"
                        )
                    else:
                        matched_runbook = candidate_source
                    for match_item in tool_result["matches"]:
                        match_item["runbook_content"] = truncate_runbook_context(
                            str(match_item.get("runbook_content", "")),
                            remediation_content=str(match_item.get("remediation_content", "")),
                        )
                elif func_name == "check_service_health" and "status" in tool_result:
                    service_health = format_socket_badge(tool_result)
                elif func_name == "discover_process_trace" and tool_result.get("summary"):
                    process_trace = str(tool_result["summary"])

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "name": func_name,
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    }
                )

            if (matched_runbook or process_trace) and service_health:
                break

        return matched_runbook, service_health, process_trace

    def _request_structured_report(
        self,
        messages: list[dict[str, Any]],
        usage_accumulator: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Request constrained JSON report output using IncidentReport schema."""
        messages.append({"role": "user", "content": get_report_prompt()})
        final_response = self.ollama_client.chat(
            model=self.model_name,
            messages=messages,
            format=IncidentReport.model_json_schema(),
        )
        if usage_accumulator is not None:
            self._accumulate_usage(usage_accumulator, final_response)
        return json.loads(final_response["message"]["content"])

    def _try_fast_path(
        self,
        sanitized_log: str,
        service: str | None,
        started_at: float,
        *,
        telemetry_grounded: bool = False,
        env_context: dict[str, Any] | None = None,
        probe_facts: ProbeResult | dict[str, Any] | None = None,
        telemetry: dict[str, Any] | None = None,
        incident_fingerprint: IncidentFingerprint | None = None,
        gate_info: dict[str, Any] | None = None,
    ) -> tuple[IncidentReport | None, float, list[dict[str, Any]], str]:
        """Attempt System-1 SRE-Jev FAST_PATH routing before acquiring GPU semaphore."""
        has_exemplars = (
            settings.jev_exemplar_enabled
            and self.arbiter.exemplar_memory is not None
            and len(self.arbiter.exemplar_memory) > 0
        )
        active_model = self.arbiter.active_model
        if not settings.jev_enabled or (active_model is None and not has_exemplars):
            return None, 0.0, [], "SLOW_PATH"
        try:
            incident_fp = incident_fingerprint or extract_incident_fingerprint(
                sanitized_log,
                service=service,
                telemetry=telemetry,
                probe_facts=probe_facts,
            )
            if gate_info is not None:
                gate_info["incident_fingerprint"] = incident_fp.to_dict()
            retrieval_query = strip_transport_wrappers(extract_high_signal_query(sanitized_log))
            is_v4_model = active_model is not None and active_model.feature_dim >= V4_NO_EXEMPLAR_FEATURE_COUNT
            search_res = search_knowledge_base(
                query=retrieval_query,
                n_results=5 if is_v4_model else 2,
                preferred_service=service,
            )
            matches = list(search_res.get("matches") or [])
            if not matches:
                return None, 0.0, [], "SLOW_PATH"
            # Strictly decouple 1-shot ExemplarMemory kNN from the parametric MLP:
            # always feed cold (0, 0, 0) exemplar features into the MLP to prevent
            # train/serve skew (e.g. ex_pos=0.50, ex_neg=0.0 -> p=0.942 on OOD posts).
            need_pair_emb = active_model is not None and bool(active_model.pair_mode)
            need_embedding = has_exemplars or need_pair_emb or (
                active_model is not None
                and active_model.feature_dim not in {
                    SCALAR_FEATURE_COUNT,
                    V3_SCALAR_FEATURE_COUNT,
                    V4_NO_EXEMPLAR_FEATURE_COUNT,
                    V4_SCALAR_FEATURE_COUNT,
                    V4_RERANK_FEATURE_COUNT,
                }
            )
            store = None
            if need_embedding:
                from src.agent.tools import get_vector_store

                store = get_vector_store()
                embedding = store.generate_embeddings([retrieval_query], is_query=True)[0]
            else:
                embedding = np.zeros(0, dtype=np.float32)
            top_source = str(matches[0].get("source_file") or "")
            doc_embedding: np.ndarray | None = None
            if need_pair_emb and store is not None and top_source and len(embedding) > 0:
                try:
                    got = store.collection.get(where={"source_file": top_source}, include=["embeddings"])
                    raw_embs = got.get("embeddings")
                    if raw_embs is not None and len(raw_embs) > 0:
                        chunk_mat = np.asarray(raw_embs, dtype=np.float32)
                        chunk_mat = chunk_mat / np.maximum(np.linalg.norm(chunk_mat, axis=1, keepdims=True), 1e-8)
                        q_arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
                        q_norm = q_arr / max(float(np.linalg.norm(q_arr)), 1e-8)
                        doc_embedding = chunk_mat[int(np.argmax(chunk_mat @ q_norm))]
                except (RuntimeError, ValueError, OSError, KeyError) as doc_exc:
                    logger.debug("Skipping live top-1 doc embedding lookup: %s", doc_exc)
            rerank_score = 0.0
            if active_model is not None and active_model.requires_reranker:
                top_doc = (
                    f"{matches[0].get('title') or ''} "
                    f"{matches[0].get('matched_content') or matches[0].get('runbook_content') or ''}"
                ).strip()[:400]
                if top_doc:
                    try:
                        scores = runbook_reranker._get_scores(retrieval_query, [top_doc])
                        if scores:
                            rerank_score = float(scores[0])
                    except (ImportError, OSError, RuntimeError, ValueError) as rr_exc:
                        logger.debug("Skipping live rerank_score feature: %s", rr_exc)
            signals = extract_retrieval_signals(
                retrieval_query,
                matches,
                detected_service=service,
                telemetry_grounded=telemetry_grounded,
                exemplar_pos_sim=0.0,
                exemplar_neg_sim=0.0,
                rerank_score=rerank_score,
            )
            route_kwargs: dict[str, Any] = {
                "top_source": top_source,
                "detected_service": service,
            }
            if doc_embedding is not None:
                route_kwargs["doc_embedding"] = doc_embedding
            try:
                route_params = inspect.signature(self.arbiter.route).parameters
            except (TypeError, ValueError):
                route_params = {}
            if "fingerprint" in route_params:
                route_kwargs["fingerprint"] = incident_fp.to_dict()
            decision = self.arbiter.route(
                embedding,
                signals,
                **route_kwargs,
            )
            if decision.route != "FAST_PATH":
                return None, decision.confidence, matches, decision.route

            top_match = matches[0]
            candidate_content = str(
                top_match.get("runbook_content")
                or top_match.get("matched_content")
                or ""
            )
            metadata_content = _load_runbook_metadata_content(top_source, candidate_content)
            metadata = parse_runbook_metadata(metadata_content)
            candidate_fp = fingerprint_from_runbook_metadata(
                metadata.fingerprint,
                metadata_content,
                source_file=top_source,
                title=str(top_match.get("title") or ""),
            )
            other_fingerprints: list[IncidentFingerprint] = []
            seen_sources = {top_source}
            for other_match in matches[1:]:
                other_source = str(other_match.get("source_file") or "")
                if not other_source or other_source in seen_sources:
                    continue
                seen_sources.add(other_source)
                other_content = str(
                    other_match.get("runbook_content")
                    or other_match.get("matched_content")
                    or ""
                )
                if not other_content:
                    continue
                other_metadata_content = _load_runbook_metadata_content(other_source, other_content)
                other_metadata = parse_runbook_metadata(other_metadata_content)
                other_fingerprints.append(
                    fingerprint_from_runbook_metadata(
                        other_metadata.fingerprint,
                        other_metadata_content,
                        source_file=other_source,
                        title=str(other_match.get("title") or ""),
                    )
                )
            sibling_fps = find_sibling_fingerprints(candidate_fp, other_fingerprints)
            comparison = compare_fingerprints(
                incident_fp,
                candidate_fp,
                sibling_fingerprints=sibling_fps,
            )
            fp_allowed, fp_status, fp_reason = apply_fingerprint_policy(
                comparison,
                settings.jev_fingerprint_policy,
            )
            if metadata.errors and any("incident-fingerprint" in err for err in metadata.errors):
                fp_allowed = False
                fp_status = "invalid"
                fp_reason = "; ".join(err for err in metadata.errors if "incident-fingerprint" in err)
            metrics_registry.record_fingerprint_status(fp_status)
            if gate_info is not None:
                gate_info["fingerprint_status"] = fp_status
                gate_info["fingerprint_reason"] = fp_reason
            if not fp_allowed:
                blocked = f"fingerprint gate blocked FAST_PATH ({fp_status}): {fp_reason}"
                if gate_info is not None:
                    gate_info["blocked_reason"] = blocked
                logger.info("SRE-Jev fast path blocked: %s", blocked)
                return None, decision.confidence, matches, "SAFE_ABSTAIN"

            probe_gate = VerificationProbeGate()
            probe_result = probe_gate.evaluate(
                metadata.verification_probe,
                facts=probe_facts,
                probe_declared=metadata.probe_declared,
                metadata_errors=metadata.errors,
            )
            probe_allowed, probe_status, probe_reason = apply_probe_policy(
                probe_result,
                policy=settings.jev_probe_policy,
                missing_policy=settings.jev_probe_missing_policy,
            )
            metrics_registry.record_probe_status(probe_status)
            if gate_info is not None:
                gate_info["probe_status"] = probe_status
                gate_info["probe_reason"] = probe_reason
            if not probe_allowed:
                blocked = f"verification probe blocked FAST_PATH ({probe_status}): {probe_reason}"
                if gate_info is not None:
                    gate_info["blocked_reason"] = blocked
                logger.info("SRE-Jev fast path blocked: %s", blocked)
                # A contradicted/invalid probe rejects the hypothesis (hard abstain).
                # Unavailable/timeout/error/not_declared probes leave the candidate
                # unconfirmed: degrade to the normal slow path instead of discarding it.
                if probe_status in {"contradicted", "invalid"}:
                    return None, decision.confidence, matches, "SAFE_ABSTAIN"
                return None, decision.confidence, matches, "SLOW_PATH"

            target_service = service or str(top_match.get("source_file", "unknown")).split("_")[0]
            health_badge = None
            if not telemetry_grounded:
                try:
                    health_badge = format_socket_badge(check_service_health(target_service))
                except (RuntimeError, ValueError, OSError):
                    health_badge = None
            elapsed = time.perf_counter() - started_at
            extra_steps = [
                f"Fingerprint gate: {fp_status} ({fp_reason})",
                f"Verification probe: {probe_status} ({probe_reason})",
            ]
            report = self.arbiter.build_fast_path_report(
                service_name=target_service,
                error_signature=sanitized_log.splitlines()[0],
                top_match=top_match,
                confidence=decision.confidence,
                processing_time_sec=elapsed,
                service_health=health_badge,
                raw_log=sanitized_log[:2000],
                env_context=env_context,
                probe_facts=probe_facts,
                incident_fingerprint=incident_fp.to_dict(),
                fingerprint_status=fp_status,
                probe_status=probe_status,
                probe_reason=probe_reason,
                extra_steps=extra_steps,
            )
            return report, decision.confidence, matches, "FAST_PATH"
        except (RuntimeError, ValueError, KeyError, OSError) as exc:
            logger.debug("SRE-Jev fast path skipped: %s", exc)
            return None, 0.0, [], "SLOW_PATH"

    def _attach_slow_path_context(
        self,
        messages: list[dict[str, Any]],
        *,
        telemetry: dict[str, Any] | None,
        telemetry_loc: Any,
        probe_facts: ProbeResult | dict[str, Any] | None,
        initial_matches: list[dict[str, Any]],
        resolved_service: str | None,
        jev_route: str,
        jev_confidence: float,
        agent_steps: list[str],
    ) -> tuple[str | None, str | None, bool]:
        """Inject telemetry/probe context and apply the structural SLOW_PATH pre-fetch gate."""
        telemetry_ctx = format_telemetry_context(telemetry, telemetry_loc)
        if telemetry_ctx and len(messages) > 1 and messages[1].get("role") == "user":
            messages[1]["content"] = f"{messages[1]['content']}\n\n{telemetry_ctx}"
            agent_steps.append(
                f"Telemetry L1 localizer: {telemetry_loc.root_service or 'unknown'} ({telemetry_loc.reason})"
            )
        probe_ctx = format_probe_context(probe_facts)
        if probe_ctx and len(messages) > 1 and messages[1].get("role") == "user":
            messages[1]["content"] = f"{messages[1]['content']}\n\n{probe_ctx}"
            agent_steps.append("Read-only diagnostic probe facts attached")

        if jev_route == "SAFE_ABSTAIN":
            agent_steps.append(f"SRE-Jev Safety Net: SAFE_ABSTAIN (confidence={jev_confidence:.3f})")
        if not initial_matches or jev_route == "SAFE_ABSTAIN":
            return None, None, False

        top = initial_matches[0]
        top_service_match = self._matches_service(top, resolved_service)
        bm25_rank = top.get("bm25_rank")
        dense_rank = top.get("dense_rank")
        raw_user_text = str(messages[1].get("content") or "") if len(messages) > 1 else ""
        has_non_ascii = any(ord(ch) > 127 for ch in raw_user_text)
        has_rank_match = (bm25_rank == 1) or (has_non_ascii and dense_rank == 1)
        if not (top_service_match and has_rank_match):
            reason = (
                "no service match"
                if not top_service_match
                else f"weak lexical match bm25_rank={bm25_rank}, dense_rank={dense_rank}"
            )
            agent_steps.append(f"Pre-fetched RAG candidate skipped on SLOW_PATH ({reason})")
            return None, None, False

        top_source = str(top.get("source_file") or "runbook.md")
        matched_runbook = str(
            top.get("formatted_source")
            or runbook_service.format_source(top_source, top.get("runbook_content", ""))
        )
        matched_runbook_remediation = str(
            top.get("remediation_content") or top.get("runbook_content") or ""
        )
        truncated = truncate_runbook_context(
            str(top.get("runbook_content", "")),
            remediation_content=str(top.get("remediation_content", "")),
        )
        guidance = (
            "Evaluate whether it matches the incident. Only call search_knowledge_base if you need "
            "a different runbook, and keep exact service name and error signature tokens."
            if settings.agent_mode == "react"
            else "Evaluate whether this candidate matches the incident based on the evidence below."
        )
        prefetched_block = (
            f"\n\nPre-fetched runbook candidate from raw log ({matched_runbook}):\n{truncated}\n{guidance}"
        )
        if len(messages) > 1 and messages[1].get("role") == "user":
            messages[1]["content"] = f"{messages[1]['content']}{prefetched_block}"
        else:
            messages.append({"role": "user", "content": prefetched_block.strip()})
        agent_steps.append(
            f"Pre-fetched RAG candidate reused on SLOW_PATH: {matched_runbook} "
            f"(service_match={top_service_match}, bm25_rank={bm25_rank})"
        )
        return matched_runbook, matched_runbook_remediation, top_service_match

    def _gather_single_turn_evidence(
        self,
        messages: list[dict[str, Any]],
        *,
        sanitized_log: str,
        resolved_service: str | None,
        telemetry: dict[str, Any] | None,
        telemetry_loc: Any,
        initial_matches: list[dict[str, Any]],
        matched_runbook: str | None,
        matched_runbook_remediation: str | None,
        agent_steps: list[str],
    ) -> tuple[str | None, str | None, str | None, str | None]:
        """Gather deterministic RAG, socket health, and process-trace evidence for single-turn synthesis."""
        service_health: str | None = None
        process_trace: str | None = None
        retrieval_query = strip_transport_wrappers(extract_high_signal_query(sanitized_log))
        parsed = parse_log_stacktrace(retrieval_query)
        if matched_runbook is None and not initial_matches:
            search_query = (
                f"{resolved_service} {retrieval_query}"
                if resolved_service and resolved_service.lower() not in retrieval_query.lower()
                else retrieval_query
            )
            search_res = search_knowledge_base(
                query=search_query,
                n_results=2,
                preferred_service=resolved_service,
            )
            cand_list = list(search_res.get("matches") or [])
            if (
                cand_list
                and self._matches_service(cand_list[0], resolved_service)
                and (cand_list[0].get("bm25_rank") == 1 or cand_list[0].get("dense_rank") == 1)
            ):
                top_src = str(cand_list[0].get("source_file") or "runbook.md")
                matched_runbook = str(
                    cand_list[0].get("formatted_source")
                    or runbook_service.format_source(top_src, cand_list[0].get("runbook_content", ""))
                )
                matched_runbook_remediation = str(
                    cand_list[0].get("remediation_content") or cand_list[0].get("runbook_content") or ""
                )
                truncated = truncate_runbook_context(
                    str(cand_list[0].get("runbook_content", "")),
                    remediation_content=str(cand_list[0].get("remediation_content", "")),
                )
                messages[1]["content"] = (
                    f"{messages[1]['content']}\n\nMatched runbook candidate ({matched_runbook}):\n{truncated}"
                )
                agent_steps.append(f"Deterministic RAG (service-matched): {matched_runbook}")
        telemetry_active = telemetry is not None and telemetry_loc.reason != "no_telemetry"
        if resolved_service:
            if not telemetry_active:
                try:
                    service_health = format_socket_badge(check_service_health(resolved_service))
                except (RuntimeError, ValueError, OSError):
                    service_health = None
            try:
                trace_res = discover_process_trace(resolved_service)
                process_trace = str(trace_res.get("summary") or "") or None
            except (RuntimeError, ValueError, OSError):
                process_trace = None
        health_note = service_health or (
            "skipped (telemetry active; host TCP unreliable for containers)" if telemetry_active else "not checked"
        )
        messages[1]["content"] = (
            f"{messages[1]['content']}\n\n"
            f"Extracted error lines:\n{retrieval_query}\n"
            f"Parsed exception: {parsed.get('detected_exception')} — {parsed.get('root_cause_summary')}\n"
            f"Detected service: {resolved_service or 'unknown'}\n"
            f"Service health: {health_note}"
        )
        agent_steps.append(f"Single-turn evidence gathered (service={resolved_service or 'unknown'})")
        return matched_runbook, matched_runbook_remediation, service_health, process_trace

    def analyze_incident(
        self,
        raw_log: str,
        service: str | None = None,
        max_turns: int | None = None,
        telemetry: dict[str, Any] | None = None,
        probe_facts: ProbeResult | dict[str, Any] | None = None,
        env_context: dict[str, Any] | None = None,
    ) -> IncidentReport:
        """Run System-1 two-stage cascade (ExemplarMemory + SRE-Jev) -> System-2 LLM -> IncidentReport."""
        started_at = time.perf_counter()
        turns_limit = max_turns or settings.max_react_turns
        sanitized_log = sanitize_log(raw_log)
        text_service = detect_target_service(sanitized_log, service)
        telemetry_loc = localize_from_telemetry(telemetry, fallback_service=text_service)
        resolved_service = service or (telemetry_loc.root_service if telemetry else text_service)

        if settings.agent_mode == "single_turn" and is_healthy_telemetry_only(sanitized_log):
            duration = time.perf_counter() - started_at
            metrics_registry.record_inference_duration(duration, route="FAST_NO_INCIDENT")
            return IncidentReport(
                service_name=resolved_service or "none",
                error_signature="No error or 4xx/5xx failure signal detected",
                root_cause="All observed log/HTTP lines appear healthy (no failure signals detected).",
                severity="LOW",
                remediation_steps=["No action needed; system appears within SLO."],
                fix_commands=[],
                runbook_source="Не найден в базе знаний (эвристический анализ)",
                runbook_relevant=False,
                execution_route=ExecutionRoute.FAST_NO_INCIDENT,
                jev_confidence=0.0,
                processing_time_sec=round(duration, 4),
                agent_steps=["Deterministic gate: all lines are healthy telemetry (no failure signal)"],
            )

        telemetry_active_early = telemetry is not None and telemetry_loc.reason != "no_telemetry"
        incident_fp = extract_incident_fingerprint(
            sanitized_log,
            service=resolved_service,
            telemetry=telemetry,
            probe_facts=probe_facts,
        )
        gate_info: dict[str, Any] = {"incident_fingerprint": incident_fp.to_dict()}
        fast_report, jev_confidence, initial_matches, jev_route = self._try_fast_path(
            sanitized_log,
            resolved_service,
            started_at,
            telemetry_grounded=telemetry_active_early,
            env_context=env_context,
            probe_facts=probe_facts,
            telemetry=telemetry,
            incident_fingerprint=incident_fp,
            gate_info=gate_info,
        )
        if fast_report is not None:
            metrics_registry.record_inference_duration(time.perf_counter() - started_at, route="FAST_JEV")
            return fast_report

        system_prompt = (
            get_single_turn_system_prompt() if settings.agent_mode == "single_turn" else get_system_prompt()
        )
        messages = prepare_initial_messages(sanitized_log, service, system_prompt)
        agent_steps: list[str] = []
        if gate_info.get("blocked_reason"):
            agent_steps.append(str(gate_info["blocked_reason"]))
        matched_runbook, matched_runbook_remediation, initial_service_match = self._attach_slow_path_context(
            messages,
            telemetry=telemetry,
            telemetry_loc=telemetry_loc,
            probe_facts=probe_facts,
            initial_matches=initial_matches,
            resolved_service=resolved_service,
            jev_route=jev_route,
            jev_confidence=jev_confidence,
            agent_steps=agent_steps,
        )
        service_health: str | None = None
        process_trace: str | None = None
        usage_accumulator: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
        acquired = _inference_semaphore.acquire(timeout=settings.inference_queue_timeout_seconds)
        if not acquired:
            raise ModelBusyError(
                message="LLM inference queue is busy. Please retry shortly.",
                details={"queue_timeout_seconds": settings.inference_queue_timeout_seconds},
            )
        try:
            if settings.agent_mode == "single_turn":
                with log_stage_duration(logger, "deterministic_gather"):
                    matched_runbook, matched_runbook_remediation, service_health, process_trace = (
                        self._gather_single_turn_evidence(
                            messages,
                            sanitized_log=sanitized_log,
                            resolved_service=resolved_service,
                            telemetry=telemetry,
                            telemetry_loc=telemetry_loc,
                            initial_matches=initial_matches,
                            matched_runbook=matched_runbook,
                            matched_runbook_remediation=matched_runbook_remediation,
                            agent_steps=agent_steps,
                        )
                    )
            else:
                with log_stage_duration(logger, "react_loop"):
                    matched_runbook, service_health, process_trace = self._run_tool_calling_loop(
                        messages,
                        turns_limit,
                        agent_steps,
                        service=resolved_service,
                        initial_matched_runbook=matched_runbook,
                        initial_service_match=initial_service_match,
                        usage_accumulator=usage_accumulator,
                    )
                with log_stage_duration(logger, "ensure_missing_context"):
                    matched_runbook, service_health = ensure_missing_context(
                        messages, sanitized_log, service, matched_runbook, service_health, agent_steps
                    )
            with log_stage_duration(logger, "structured_report"):
                report_data = self._request_structured_report(messages, usage_accumulator=usage_accumulator)
            authoritative_svc = (
                telemetry_loc.root_service
                if telemetry and telemetry_loc.reason not in {"healthy_telemetry", "no_telemetry"}
                else None
            )
            report = finalize_report(
                report_data,
                matched_runbook,
                service_health,
                agent_steps,
                process_mining_insight=process_trace,
                detected_service=resolved_service,
                authoritative_service=authoritative_svc,
                matched_runbook_content=matched_runbook_remediation,
                env_context=env_context,
                probe_facts=probe_facts,
            )
            duration = time.perf_counter() - started_at
            metrics_registry.record_inference_duration(duration, route="SLOW_REACT_PM")
            prompt_tokens = usage_accumulator["prompt_tokens"]
            completion_tokens = usage_accumulator["completion_tokens"]
            return report.model_copy(
                update={
                    "execution_route": ExecutionRoute.SLOW_REACT_PM,
                    "jev_confidence": round(jev_confidence, 4),
                    "processing_time_sec": round(duration, 4),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "reasoning_tokens": usage_accumulator["reasoning_tokens"],
                    "estimated_llm_cost_usd": settings.estimate_llm_cost_usd(prompt_tokens, completion_tokens),
                    "llm_model_used": self.model_name,
                    "incident_fingerprint": gate_info.get("incident_fingerprint"),
                    "fingerprint_status": gate_info.get("fingerprint_status"),
                    "probe_status": gate_info.get("probe_status"),
                    "probe_reason": gate_info.get("probe_reason"),
                }
            )
        except (RuntimeError, ValueError, KeyError, json.JSONDecodeError, OSError, TimeoutError) as exc:
            logger.error("LLM ReAct orchestration failed: %s", exc)
            raise ModelInferenceError(
                message="LLM inference service failed or timed out.",
                details={"model": self.model_name},
            ) from exc
        finally:
            _inference_semaphore.release()
