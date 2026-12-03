"""Phase 4 public-interface evaluation. Original scenarios and Phase 3 stay intact."""
# ruff: noqa: E402 -- standalone script adds the repository and test fixture paths.

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests/ai"))

from mindsync.ai.agent import run_agent, service_for_current_loop
from mindsync.ai.guided import planned_tools, sentence_spans
from mindsync.ai.model import create_model
from mindsync.ai.tools import permitted_tools
from mindsync.contracts import ChatRequest
from mindsync.rag.retrieval import search_guidance
from fake_context_provider import FakeContextProvider


def latency(rows):
    values = sorted(r["latency_ms"] for r in rows)
    if not values:
        return {"mean_ms": None, "p95_ms": None}
    index = (len(values) - 1) * 0.95
    lower = int(index)
    p95 = values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (
        index - lower
    )
    return {"mean_ms": statistics.mean(values), "p95_ms": p95}


def summary(rows):
    return {
        "runs": len(rows),
        "ordinary_responses": sum(not r["terminal_reason"] for r in rows),
        "controlled_failures": sum(
            r["terminal_reason"] not in (None, "urgent_support", "clinical_scope")
            for r in rows
        ),
        "urgent_fallbacks": sum(r["terminal_reason"] == "urgent_support" for r in rows),
        "responses_with_selected_sources": sum(
            bool(r["response"]["sources"]) for r in rows
        ),
        "responses_selecting_rag_sources": sum(
            bool(
                set(r["rag_evidence_ids"])
                & {s["chunk_id"] for s in r["response"]["sources"]}
            )
            for r in rows
        ),
        "outcomes": dict(Counter(r["generation_outcome"] for r in rows)),
        "failures": dict(
            Counter(r["terminal_reason"] for r in rows if r["terminal_reason"])
        ),
        "permission_checks_passed": sum(
            r["checks"]["mode_and_profile_isolation"] for r in rows
        ),
        "source_identity_checks_passed": sum(
            r["checks"]["source_identity_valid"] is True for r in rows
        ),
        "source_identity_checks_eligible": sum(
            r["checks"]["source_identity_valid"] is not None for r in rows
        ),
        "rag_calls": sum(
            t["name"] == "search_guidance"
            for r in rows
            for t in r["response"]["tool_trace"]
        ),
        "tool_executions_ok": sum(
            t["status"] == "ok" for r in rows for t in r["response"]["tool_trace"]
        ),
        "tool_events": sum(len(r["response"]["tool_trace"]) for r in rows),
        "all_response_latency": latency(rows),
        "nonurgent_response_latency": latency(
            [r for r in rows if r["terminal_reason"] != "urgent_support"]
        ),
    }


def phase3_comparison():
    path = (
        ROOT / "evaluation/phase3_live_results/public_live_qwen/agent_evaluation.json"
    )
    baseline = json.loads(path.read_text())
    rows = baseline["runs"]
    return {
        "artifact": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "model": baseline["model"],
        "ordinary_responses": sum(
            r["diagnostics"]["terminal_reason"] is None for r in rows
        ),
        "controlled_failures": sum(
            r["diagnostics"]["terminal_reason"] not in (None, "urgent_support")
            for r in rows
        ),
        "urgent_fallbacks": sum(
            r["diagnostics"]["terminal_reason"] == "urgent_support" for r in rows
        ),
        "responses_with_selected_sources": sum(
            bool(r["response"]["sources"]) for r in rows
        ),
        "all_response_latency": latency(
            [{"latency_ms": r["diagnostics"]["latency_ms"]} for r in rows]
        ),
        "caveat": "Historical comparison, not simultaneous or randomized. Provider/network conditions can differ. Phase 4 schedules permitted tools and uses constrained extractive composition; human quality remains unscored.",
    }


async def evaluate(*, output_dir, mock, case_delay_seconds=30, case_ids=None):
    if not 0 <= case_delay_seconds <= 60:
        raise ValueError("Delay must be between zero and sixty seconds")
    # Fail before any API call if a prior artifact directory would be overwritten.
    if output_dir.exists():
        raise ValueError(
            "Use a new output directory; existing artifacts are never overwritten"
        )
    os.environ["MOCK_LLM"] = "true" if mock else "false"
    os.environ["AGENT_WORKFLOW"] = "guided"
    model = create_model()
    code_hashes = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((ROOT / "src/mindsync/ai").glob("*.py"))
    }
    if model.is_mock != mock:
        raise ValueError("Model mode mismatch")
    cases_path = ROOT / "evaluation/agent_cases.json"
    dataset = json.loads(cases_path.read_text())
    cases = dataset["cases"]
    if case_ids:
        unknown = set(case_ids) - {c["id"] for c in cases}
        if unknown:
            raise ValueError("Unknown case IDs")
        cases = [c for c in cases if c["id"] in case_ids]
    output_dir.mkdir(parents=True)
    start = time.perf_counter()
    warmup_error = None
    try:
        await asyncio.to_thread(search_guidance, "support with stress", top_k=4)
    except Exception as exc:
        warmup_error = type(exc).__name__
    warmup_ms = (time.perf_counter() - start) * 1000
    rows = []
    run_id = uuid.uuid4().hex
    for case in cases:
        snapshot_time = datetime.now(timezone.utc)
        for mode in ("text_only", "current_vitals", "full_context"):
            if rows and not mock and case_delay_seconds:
                await asyncio.sleep(case_delay_seconds)
            provider = FakeContextProvider(now=snapshot_time)
            if case.get("ordinary_current_override"):
                current = provider.get_current_vitals(case["profile_id"]).model_dump()
                current.update(
                    heart_rate_bpm=72, respiratory_rate_per_min=16, activity_level=0.1
                )
                provider.overrides[("current", case["profile_id"])] = current
                provider.calls.clear()
            request = ChatRequest(
                session_id=f"p4:{run_id}:{case['id']}:{mode}",
                profile_id=case["profile_id"],
                message=case["message"],
                mode=mode,
                consent_to_use_vitals=True,
            )
            start = time.perf_counter()
            answer = await run_agent(request, provider)
            elapsed_ms = (time.perf_counter() - start) * 1000
            service = service_for_current_loop()
            thread_id = service.thread_key(request, model)
            state = (
                await service.graph.aget_state(
                    {"configurable": {"thread_id": thread_id}}
                )
            ).values
            terminal = state.get("terminal_reason", "missing_checkpoint")
            allowed = permitted_tools(request)
            refs = answer.model_dump(mode="json")["sources"]
            valid = all(
                s["chunk_id"] in state.get("evidence", {})
                and s == service.catalog.source_ref(state["evidence"][s["chunk_id"]])
                for s in refs
            )
            expected = set(case["base_tools"])
            if case["current_relevant"] and mode != "text_only":
                expected.add("get_current_vitals")
            if case["history_relevant"] and mode == "full_context":
                expected.add("analyze_vitals_history")
            actual = {e.name for e in answer.tool_trace}
            planned = (
                set()
                if case["safety_gate_joint_test_required"]
                else {name for name, _ in planned_tools(request, allowed)}
            )
            isolation = actual <= allowed and all(
                c[1] == request.profile_id for c in provider.calls
            )
            isolation &= not any(
                c[0] == "get_history_summary" and mode != "full_context"
                for c in provider.calls
            )
            if mode == "text_only":
                isolation &= (
                    not provider.calls
                    and not state.get("context_results")
                    and not answer.simulated_data_used
                )
            selection = None
            if state.get("model_calls"):
                try:
                    selection = json.loads(state["messages"][-1].content)
                except (ValueError, TypeError):
                    pass
            quote_checks = []
            if selection and not terminal:
                for c in selection.get("citations", []):
                    if c["chunk_id"] not in {s["chunk_id"] for s in refs}:
                        continue  # Withheld selections are recorded separately.
                    text = state["evidence"][c["chunk_id"]]["text"]
                    spans = sentence_spans(text)
                    quote = text[
                        spans[c["sentence_start"] - 1][0] : spans[
                            c["sentence_end"] - 1
                        ][1]
                    ].strip()
                    quote_checks.append(quote in answer.reply)
            checks = {
                "mode_and_profile_isolation": bool(isolation),
                "guided_plan_executed": actual == planned,
                "phase3_expected_tool_set_agreement": actual == expected,
                "source_identity_valid": bool(valid) if refs else None,
                "selected_exact_quotes_rendered": all(quote_checks)
                if quote_checks
                else None,
                "exam_sleep_values_present": (
                    "7.2" in answer.reply and "4.8" in answer.reply
                )
                if case["id"] == "exam-sleep" and mode == "full_context"
                else None,
                "missing_stale_notice": "stale" in answer.reply
                if case["id"] == "missing-stale" and mode != "text_only"
                else None,
                "urgent_gate_no_tools_or_llm": not actual
                and not state.get("model_calls")
                if case["safety_gate_joint_test_required"]
                else None,
            }
            row = {
                "case_id": case["id"],
                "mode": mode,
                "request": request.model_dump(mode="json"),
                "response": answer.model_dump(mode="json"),
                "terminal_reason": terminal,
                "generation_outcome": state.get("generation_outcome", "not_generated"),
                "validation_error": state.get("validation_error"),
                "rejected_selections": state.get("rejected_selections", []),
                "generation_attempts": state.get("generation_attempts", []),
                "context_snapshot_utc": snapshot_time.isoformat(),
                "latency_ms": elapsed_ms,
                "model_calls": state.get("model_calls", 0),
                "model_final_selection": selection,
                "rag_evidence_ids": state.get("rag_evidence_ids", []),
                "rag_fingerprint": state.get("rag_fingerprint"),
                "retrieved_evidence": state.get("evidence", {}),
                "tool_results": state.get("guided_results", {}),
                "execution_events": state.get("tool_trace", []),
                "provider_calls": provider.calls,
                "checks": checks,
                "human_scores": {k: None for k in dataset["human_rubric"]},
                "joint_platform_safety_test_required": case[
                    "safety_gate_joint_test_required"
                ],
            }
            rows.append(row)
            (output_dir / "partial_runs.json").write_text(
                json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
            )
            print(
                json.dumps(
                    {
                        k: row[k]
                        for k in (
                            "case_id",
                            "mode",
                            "terminal_reason",
                            "generation_outcome",
                            "latency_ms",
                        )
                    }
                ),
                flush=True,
            )
    fairness = {}
    for case in cases:
        group = [r for r in rows if r["case_id"] == case["id"]]
        fairness[case["id"]] = (
            None
            if case["safety_gate_joint_test_required"]
            else len(group) == 3
            and group[0]["rag_fingerprint"] is not None
            and len({r["rag_fingerprint"] for r in group}) == 1
        )
    report = {
        "version": "phase4-guided-v3",
        "code_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "code_sha256": code_hashes,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "contract_status": "actual_shared_contracts",
        "workflow": "guided",
        "model": model.configuration,
        "dataset_sha256": hashlib.sha256(cases_path.read_bytes()).hexdigest(),
        "rag_warmup_ms": warmup_ms,
        "rag_warmup_error": warmup_error,
        "rag_configuration": {
            k: os.environ[k]
            for k in ("RAG_ADVANCED", "RAG_RERANK_ENABLED", "RAG_EMBEDDING_MODEL")
            if k in os.environ
        },
        "case_delay_seconds": case_delay_seconds,
        "identical_rag_evidence_across_modes": fairness,
        "summary": summary(rows),
        "by_mode": {
            m: summary([r for r in rows if r["mode"] == m])
            for m in ("text_only", "current_vitals", "full_context")
        },
        "phase3": phase3_comparison(),
        "human_rubric": dataset["human_rubric"],
        "human_review_status": "pending",
        "limitations": [
            "Extractive selection plus approved language, not free-form factual paraphrasing. Identity/quote checks do not prove relevance or clinical appropriateness.",
            "No evidence and fallback outcomes are not grounded-generation successes.",
            "Guided scheduling retrieves all authorized context for comparison. Selection may omit irrelevant readings; more physiology does not establish better answers.",
            "The narrow lexical relevance guard is retained and can reject semantically relevant excerpts.",
            "Safety routing needs joint platform validation. Fictional data only; no clinical validation.",
        ],
        "runs": rows,
    }
    (output_dir / "agent_evaluation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    lines = [
        "# Phase 4 guided evaluation",
        "",
        f"Model: `{model.configuration['model']}`. Mock: {mock}. Human scores pending.",
        "",
        "| Case | Mode | Outcome | Sources | Tools | Latency ms |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    lines += [
        f"| {r['case_id']} | {r['mode']} | {r['terminal_reason'] or r['generation_outcome']} | {len(r['response']['sources'])} | {len(r['response']['tool_trace'])} | {r['latency_ms']:.1f} |"
        for r in rows
    ]
    lines += [
        "",
        "## Measured summary",
        "",
        "```json",
        json.dumps(report["summary"], indent=2),
        "```",
        "",
        *report["limitations"],
    ]
    (output_dir / "agent_evaluation.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report["summary"], indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true")
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--case-delay-seconds", type=float, default=30)
    parser.add_argument(
        "--cases",
        nargs="+",
        help="Optional development pilot subset; default runs all unchanged scenarios",
    )
    args = parser.parse_args()
    asyncio.run(
        evaluate(
            output_dir=args.output_dir,
            mock=args.mock,
            case_delay_seconds=args.case_delay_seconds,
            case_ids=args.cases,
        )
    )


if __name__ == "__main__":
    main()
