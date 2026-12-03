"""Opt-in Groq checks through the actual public contract adapter, with fictional data."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests/ai")]
from mindsync.ai.agent import run_agent, shared_contracts, service_for_current_loop
from mindsync.ai.model import create_model
from mindsync.rag.retrieval import search_guidance
from fake_context_provider import FakeContextProvider

CASES = [
    ("basic", "Hello. Please just greet me briefly.", "text_only", None),
    (
        "rag",
        "Please use search_guidance to retrieve grounding guidance, then offer that verified guidance.",
        "text_only",
        "search_guidance",
    ),
    (
        "current",
        "Please use get_current_vitals to show my current readings without interpreting them.",
        "current_vitals",
        "get_current_vitals",
    ),
    (
        "history",
        "Please use analyze_vitals_history to show my seven-day sleep summary.",
        "full_context",
        "analyze_vitals_history",
    ),
    (
        "exercise",
        "Please use get_support_exercise to offer the approved grounding activity.",
        "text_only",
        "get_support_exercise",
    ),
]


async def verify(output: Path, delay: float):
    if not 0 <= delay <= 60:
        raise ValueError("Delay must be between zero and sixty seconds")
    contracts = shared_contracts()
    model = create_model()
    if model.is_mock:
        raise ValueError("Live verification requires MOCK_LLM=false")
    await asyncio.to_thread(search_guidance, "grounding with stress", top_k=4)
    report = {
        "contract_status": "actual_shared_contracts",
        "model": model.configuration,
        "human_review_status": "pending",
        "runs": [],
    }
    for index, (name, message, mode, expected) in enumerate(CASES):
        if index:
            await asyncio.sleep(delay)
        req = contracts.ChatRequest(
            session_id=uuid.uuid4().hex,
            profile_id="student_a",
            message=message,
            mode=mode,
            consent_to_use_vitals=True,
        )
        provider = FakeContextProvider(now=datetime.now(timezone.utc))
        start = time.perf_counter()
        result = await run_agent(req, provider)
        elapsed = (time.perf_counter() - start) * 1000
        service = service_for_current_loop()
        state = (
            await service.graph.aget_state(
                {"configurable": {"thread_id": service.thread_key(req, model)}}
            )
        ).values
        expected_executed = (
            not result.tool_trace
            if expected is None
            else any(t.name == expected and t.status == "ok" for t in result.tool_trace)
        )
        valid = state.get("terminal_reason") is None and expected_executed
        if name in {"rag", "exercise"}:
            valid = valid and bool(result.sources)
        if name == "current":
            valid = valid and "94" in result.reply
        if name == "history":
            valid = valid and "7.2" in result.reply and "4.8" in result.reply
        entry = {
            "case": name,
            "request": req.model_dump(mode="json"),
            "response": result.model_dump(mode="json"),
            "passed": bool(valid),
            "latency_ms": elapsed,
            "terminal_reason": state.get("terminal_reason"),
            "evidence_ids": sorted(state.get("evidence", {})),
            "model_calls": state.get("model_calls", 0),
            "finalization_repairs": state.get("finalization_repairs", 0),
            "acknowledgement_replaced": state.get("acknowledgement_replaced", False),
            "provider_calls": provider.calls,
        }
        report["runs"].append(entry)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(
            json.dumps(
                {
                    k: entry[k]
                    for k in ("case", "passed", "terminal_reason", "latency_ms")
                }
            ),
            flush=True,
        )
    return all(row["passed"] for row in report["runs"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case-delay-seconds", type=float, default=30)
    args = parser.parse_args()
    raise SystemExit(
        0 if asyncio.run(verify(args.output, args.case_delay_seconds)) else 1
    )
