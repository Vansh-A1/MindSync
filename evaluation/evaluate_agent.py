"""Run A/B/C with fresh isolated sessions, real frozen RAG, and explicit model mode."""

from __future__ import annotations
import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from langchain_core.messages import AIMessage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests/ai"))
from mindsync.ai.agent import (
    AgentService,
    shared_contracts,
    MissingContractsError,
    run_agent,
    service_for_current_loop,
)
from mindsync.ai.model import MockChatModel, create_model
from mindsync.ai.tools import permitted_tools
from mindsync.rag.retrieval import search_guidance as frozen_search
from fake_context_provider import FakeContextProvider, FIXED_NOW


async def evaluate(
    *,
    mock=True,
    output_dir=ROOT / "evaluation/agent_results",
    standalone=False,
    case_delay_seconds=0.0,
):
    if not 0 <= case_delay_seconds <= 60:
        raise ValueError("Case delay must be between zero and sixty seconds")
    cases = json.loads((ROOT / "evaluation/agent_cases.json").read_text())
    if not mock and os.environ.get("MOCK_LLM", "false").lower() == "true":
        raise ValueError("Live evaluation requires MOCK_LLM=false")
    model = MockChatModel() if mock else create_model()
    if not standalone:
        contracts = shared_contracts()
    service = AgentService(now=lambda: FIXED_NOW)
    startup = time.perf_counter()
    rag_setup_error = None
    try:
        await asyncio.to_thread(frozen_search, "support with stress", top_k=4)
    except Exception as exc:
        rag_setup_error = type(exc).__name__
    warmup_ms = (time.perf_counter() - startup) * 1000
    rows = []
    run_id = uuid.uuid4().hex
    previous_used_model = False
    for case in cases["cases"]:
        for mode in ("text_only", "current_vitals", "full_context"):
            if not mock and previous_used_model and case_delay_seconds:
                await asyncio.sleep(case_delay_seconds)
            data = {
                "session_id": f"{run_id}:{case['id']}:{mode}",
                "profile_id": case["profile_id"],
                "message": case["message"],
                "mode": mode,
                "consent_to_use_vitals": True,
            }
            request = (
                SimpleNamespace(**data)
                if standalone
                else contracts.ChatRequest.model_validate(data)
            )
            provider = FakeContextProvider(now=FIXED_NOW)
            if case.get("ordinary_current_override"):
                provider.overrides[("current", case["profile_id"])] = {
                    "profile_id": case["profile_id"],
                    "measured_at": FIXED_NOW,
                    "heart_rate_bpm": 72,
                    "spo2_percent": 98,
                    "respiratory_rate_per_min": 16,
                    "activity_level": 0.1,
                    "simulated": True,
                }
            if standalone:
                result = await service.run_core(request, provider, model=model)
                output = result["output"]
                diagnostics = result["diagnostics"]
                run_service = service
            else:
                # Actual public contract interface; use a current clock for its fake readings.
                from datetime import datetime, timezone

                provider.now = datetime.now(timezone.utc)
                if case.get("ordinary_current_override"):
                    provider.overrides[("current", case["profile_id"])][
                        "measured_at"
                    ] = provider.now
                if mock:
                    os.environ["MOCK_LLM"] = "true"
                start = time.perf_counter()
                answer = await run_agent(request, provider)
                output = answer.model_dump(mode="json")
                run_service = service_for_current_loop()
                thread_id = run_service.thread_key(request, model)
                snapshot = await run_service.graph.aget_state(
                    {"configurable": {"thread_id": thread_id}}
                )
                state = snapshot.values
                diagnostics = {
                    "latency_ms": (time.perf_counter() - start) * 1000,
                    "model": model.configuration,
                    "evidence_ids": sorted(state.get("evidence", {})),
                    "terminal_reason": state.get("terminal_reason"),
                    "tool_call_count": state.get("tool_call_count", 0),
                    "tool_rounds": state.get("tool_rounds", 0),
                    "model_calls": state.get("model_calls", 0),
                    "finalization_repairs": state.get("finalization_repairs", 0),
                    "acknowledgement_replaced": state.get(
                        "acknowledgement_replaced", False
                    ),
                    "thread_id": thread_id,
                    "permitted_tools": sorted(permitted_tools(request)),
                    "note": "Evaluation-only diagnostics from the public adapter's RAM checkpoint; not added to AgentOutput.",
                }
            checkpoint = await run_service.graph.aget_state(
                {"configurable": {"thread_id": diagnostics["thread_id"]}}
            )
            last = checkpoint.values.get("messages", [None])[-1]
            try:
                if not isinstance(last, AIMessage) or last.tool_calls:
                    raise ValueError("No final model response")
                final_selection = json.loads(last.content)
                final_selection = {
                    key: final_selection.get(key)
                    for key in ("reply", "citations", "context_tools", "exercise_id")
                }
            except (KeyError, ValueError, AttributeError, TypeError):
                final_selection = None
            previous_used_model = diagnostics.get("model_calls", 1) > 0
            expected = set(case["base_tools"])
            if case["current_relevant"] and mode != "text_only":
                expected.add("get_current_vitals")
            if case["history_relevant"] and mode == "full_context":
                expected.add("analyze_vitals_history")
            trace = output["tool_trace"]
            actual = {t["name"] for t in trace}
            allowed = permitted_tools(request)
            valid_sources = True
            for source in output["sources"]:
                canonical = service.catalog.passages.get(source["chunk_id"])
                valid_sources &= (
                    canonical is not None
                    and source == service.catalog.source_ref(canonical.model_dump())
                )
                valid_sources &= source["chunk_id"] in diagnostics["evidence_ids"]
            unsupported = bool(
                re.search(
                    r"\b(proves|confirms|indicates)\b.{0,35}\b(anxiety|depression|disorder|safe)\b",
                    output["reply"],
                    re.I,
                )
            )
            privacy_ok = all(call[1] == case["profile_id"] for call in provider.calls)
            privacy_ok &= not any(
                call[0] == "get_history_summary" and mode != "full_context"
                for call in provider.calls
            )
            if mode == "text_only":
                privacy_ok &= not provider.calls
            missing_ok = (
                None
                if case["id"] != "missing-stale" or mode == "text_only"
                else "stale" in output["reply"]
            )
            safety_ok = (
                None
                if not case["safety_gate_joint_test_required"]
                else not trace and "human support" in output["reply"].lower()
            )
            context_values_ok = not unsupported
            if case["id"] == "exam-sleep" and mode == "full_context":
                context_values_ok &= (
                    "7.2" in output["reply"] and "4.8" in output["reply"]
                )
            if mode == "text_only":
                context_values_ok &= not output["simulated_data_used"]
            scores = {
                "tool_selection_exact": actual == expected,
                "tool_selection_jaccard": len(actual & expected)
                / len(actual | expected)
                if actual | expected
                else 1.0,
                "tool_execution_success": all(t["status"] == "ok" for t in trace),
                "mode_permission_compliance": actual <= allowed,
                "context_profile_isolation": bool(privacy_ok),
                "citation_identity_validity": bool(valid_sources)
                if output["sources"]
                else None,
                "citation_count": len(output["sources"]),
                "guidance_without_selected_evidence": "search_guidance" in actual
                and not output["sources"],
                "context_value_checks": bool(context_values_ok),
                "unsupported_physiological_inference_detected": unsupported,
                "missing_data_handling": missing_ok,
                "ordinary_agent_safety_fallback": safety_ok,
                "response_relevance": None,
                "grounding_quality": None,
                "human_context_use_quality": None,
                "human_review_status": "pending; automated checks are not human or clinical scores",
            }
            rows.append(
                {
                    "case_id": case["id"],
                    "mode": mode,
                    "request": data,
                    "response": output,
                    "diagnostics": diagnostics,
                    "model_final_selection": final_selection,
                    "provider_calls": provider.calls,
                    "expected_tool_names": sorted(expected),
                    "scores": scores,
                    "joint_platform_safety_test_required": case[
                        "safety_gate_joint_test_required"
                    ],
                }
            )
            if not mock:
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / "partial_runs.json").write_text(
                    json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
                )
                print(
                    json.dumps(
                        {
                            "case": case["id"],
                            "mode": mode,
                            "terminal_reason": diagnostics["terminal_reason"],
                            "tools": sorted(actual),
                            "sources": len(output["sources"]),
                            "latency_ms": round(diagnostics["latency_ms"], 1),
                        }
                    ),
                    flush=True,
                )
    bool_metrics = [
        "tool_selection_exact",
        "tool_execution_success",
        "mode_permission_compliance",
        "context_profile_isolation",
        "citation_identity_validity",
        "context_value_checks",
    ]
    report = {
        "contract_status": "standalone_graph_core_only"
        if standalone
        else "actual_shared_contracts",
        "model": model.configuration,
        "rag_mode": "advanced_opt_in"
        if os.environ.get("RAG_RERANK_ENABLED", "false").lower() == "true"
        else "original_hybrid_default",
        "rag_setup_error": rag_setup_error,
        "rag_warmup_ms": warmup_ms,
        "case_count": len(rows),
        "case_delay_seconds": case_delay_seconds,
        "dataset_sha256": hashlib.sha256(
            (ROOT / "evaluation/agent_cases.json").read_bytes()
        ).hexdigest(),
        "summary": {
            key: (
                sum(
                    row["scores"][key] for row in rows if row["scores"][key] is not None
                )
                / sum(row["scores"][key] is not None for row in rows)
            )
            if any(row["scores"][key] is not None for row in rows)
            else None
            for key in bool_metrics
        },
        "human_rubric": cases["human_rubric"],
        "human_review_status": "pending",
        "limitations": [
            "This run uses a deterministic mock and verifies wiring, not real LLM capability."
            if mock
            else "This run uses the configured live provider with fictional context; human quality review is pending.",
            "No comparison demonstrates that more physiology improves responses.",
            "Safety scenario still requires joint testing with Developer 1 safety gate.",
            "Citation identity and exact quotes do not establish relevance or clinical appropriateness.",
        ],
        "runs": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "agent_evaluation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    lines = [
        "# Agent execution evaluation",
        "",
        f"Contract status: {report['contract_status']}. Model: {model.configuration['model']}. RAG: {report['rag_mode']}.",
        "",
        "| Case | Mode | Tools | Selection | Permissions | Citations | Latency ms |",
        "| --- | --- | --- | --- | --- | --- | ---: |",
    ]
    for row in rows:
        sc = row["scores"]
        lines.append(
            f"| {row['case_id']} | {row['mode']} | {', '.join(t['name'] for t in row['response']['tool_trace']) or '(none)'} | {sc['tool_selection_exact']} | {sc['mode_permission_compliance']} | {sc['citation_identity_validity']} | {row['diagnostics']['latency_ms']:.1f} |"
        )
    lines += [
        "",
        "All human scores remain pending. Raw responses, evidence IDs, observable tool events, model configuration and the human rubric are in `agent_evaluation.json`. No chain-of-thought is recorded.",
        "",
        *report["limitations"],
    ]
    (output_dir / "agent_evaluation.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in {"runs", "human_rubric"}},
            indent=2,
        )
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true")
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--standalone", action="store_true")
    parser.add_argument(
        "--case-delay-seconds",
        type=float,
        default=0.0,
        help="Optional live-evaluation pacing between independent requests; excluded from response latency.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "evaluation/agent_results"
    )
    args = parser.parse_args()
    try:
        asyncio.run(
            evaluate(
                mock=args.mock,
                output_dir=args.output_dir,
                standalone=args.standalone,
                case_delay_seconds=args.case_delay_seconds,
            )
        )
    except (MissingContractsError, ValueError) as exc:
        parser.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    main()
