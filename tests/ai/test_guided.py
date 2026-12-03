import asyncio
import json
import os

import pytest
from langchain_core.messages import AIMessage

from mindsync.ai import agent
from mindsync.ai.guided import build_guided_graph, sentence_spans
from mindsync.ai.model import (
    GuidedMockModel,
    MockChatModel,
    ProviderError,
    create_model,
)
from agent_fixtures import request, service
from fake_context_provider import FakeContextProvider


class RecordingModel(GuidedMockModel):
    def __init__(self, mutate=None, error=None):
        self.packets = []
        self.schemas = []
        self.mutate = mutate
        self.error = error

    async def afinalize(self, messages, schema):
        self.packets.append(json.loads(messages[-1].content))
        self.schemas.append(schema)
        if self.error:
            raise self.error
        response = await super().afinalize(messages, schema)
        data = json.loads(response.content)
        if self.mutate:
            self.mutate(data)
        return AIMessage(content=json.dumps(data))


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", [True, False])
async def test_provider_json_failure_gets_one_logged_format_repair(recover):
    class RepairModel(RecordingModel):
        attempts = 0

        async def afinalize(self, messages, schema):
            self.attempts += 1
            if self.attempts == 1 or not recover:
                raise ProviderError("invalid_structured_generation")
            assert "failed JSON validation" in messages[0].content
            return await super().afinalize(messages, schema)

    model = RepairModel()
    result = await service(workflow="guided").run_core(
        request(), FakeContextProvider(), model=model
    )
    d = result["diagnostics"]
    assert model.attempts == 2 and d["model_calls"] == 2
    assert d["finalization_repairs"] == 1
    assert d["generation_attempts"][0]["error"] == "invalid_structured_generation"
    assert bool(result["output"]["sources"]) == recover
    assert d["terminal_reason"] == (
        None if recover else "invalid_structured_generation"
    )


def test_guided_numeric_display_is_derived_and_rounding_disclosed():
    from mindsync.ai.guided import render_guided_context

    data = {
        "available": True,
        "simulated": True,
        "data_stale": False,
        "sample_count": 167,
        "missing_fraction": 0.005952380952380931,
        "mean_heart_rate_bpm": 80.1688622754491,
        "earlier_sleep_avg_hours": 7.090087443844759,
        "recent_sleep_avg_hours": 5.62820975637765,
    }
    original = dict(data)
    text = render_guided_context("analyze_vitals_history", data)
    assert "80.17" in text and "7.09" in text and "5.63" in text
    assert "rounded" in text and data == original


@pytest.mark.asyncio
async def test_graph_real_execution_precedes_generation_and_exact_citation():
    s, model = service(workflow="guided"), RecordingModel()
    assert {
        "gather",
        "compose",
        "finish",
    } <= build_guided_graph().get_graph().nodes.keys()
    r = await s.run_core(request(), FakeContextProvider(), model=model)
    assert r["diagnostics"]["terminal_reason"] is None
    assert r["diagnostics"]["model_calls"] == 1
    assert r["diagnostics"]["tool_call_count"] == 1
    ref = r["output"]["sources"][0]
    passage = model.packets[0]["evidence"][ref["chunk_id"]]
    original = s.catalog.passages[ref["chunk_id"]].model_dump()
    assert " ".join(s["text"] for s in passage["sentences"]) == original["text"]
    assert ref == s.catalog.source_ref(original)
    assert ref["chunk_id"] in r["output"]["tool_trace"][0]["summary"]
    assert r["diagnostics"]["generation_outcome"] == "grounded_selection"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,consent,expected",
    [
        ("text_only", True, []),
        ("text_only", False, []),
        ("current_vitals", False, []),
        ("full_context", False, []),
        ("current_vitals", True, ["get_current_vitals"]),
        ("full_context", True, ["get_current_vitals", "analyze_vitals_history"]),
    ],
)
async def test_permissions_in_execution_and_generation_packet(mode, consent, expected):
    model, provider = RecordingModel(), FakeContextProvider()
    r = await service(workflow="guided").run_core(
        request(mode=mode, consent=consent), provider, model=model
    )
    assert list(model.packets[0]["context"]) == expected
    assert len(provider.calls) == len(expected)
    assert all(c[1] == "student_a" for c in provider.calls)
    if "analyze_vitals_history" not in expected:
        assert "earlier_sleep_avg_hours" not in json.dumps(model.packets)
    if not expected:
        assert "heart_rate_bpm" not in json.dumps(model.packets)
        assert not r["output"]["simulated_data_used"]
    assert r["diagnostics"]["terminal_reason"] is None


@pytest.mark.asyncio
async def test_exact_same_rag_query_evidence_and_order_across_modes():
    s = service(workflow="guided")
    lookup, calls, packets, fingerprints = s.lookup, [], [], []

    def spy(query, top_k):
        calls.append((query, top_k))
        return lookup(query, top_k)

    s.lookup = spy
    for mode in ("text_only", "current_vitals", "full_context"):
        m = RecordingModel()
        r = await s.run_core(
            request(mode=mode, consent=True), FakeContextProvider(), model=m
        )
        packets.append(m.packets[0]["evidence"])
        fingerprints.append(r["diagnostics"]["rag_fingerprint"])
    assert calls == [(request().message, 4)] * 3
    assert packets[0] == packets[1] == packets[2]
    assert len(set(fingerprints)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["empty", "failure", "corrupt"])
async def test_unavailable_evidence_is_not_fabricated(kind):
    def lookup(query, top_k):
        if kind == "failure":
            raise RuntimeError("private implementation detail")
        return [] if kind == "empty" else [{"chunk_id": "invented"}]

    r = await service(workflow="guided", lookup=lookup).run_core(
        request(), FakeContextProvider(), model=RecordingModel()
    )
    assert not r["output"]["sources"]
    assert "couldn't select verified evidence" in r["output"]["reply"]
    assert r["diagnostics"]["generation_outcome"] == "no_evidence"
    assert r["output"]["tool_trace"][0]["status"] == (
        "ok" if kind == "empty" else "error"
    )
    assert "private implementation" not in json.dumps(r)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code",
    ["rate_limited", "authentication_failed", "network_failure", "provider_timeout"],
)
async def test_provider_failure_keeps_actual_tool_trace_without_fake_success(code):
    r = await service(workflow="guided").run_core(
        request(),
        FakeContextProvider(),
        model=RecordingModel(error=ProviderError(code)),
    )
    assert r["diagnostics"]["terminal_reason"] == code
    assert r["diagnostics"]["generation_outcome"] == "fallback"
    assert r["output"]["tool_trace"][0]["status"] == "ok"
    assert not r["output"]["sources"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d["citations"][0].update(chunk_id="invented"),
        lambda d: d["citations"][0].update(sentence_end=9999),
        lambda d: d["citations"][0].update(sentence_start=True),
        lambda d: d.update(context_tools=["get_current_vitals"]),
        lambda d: d.update(exercise_id="grounding"),
        lambda d: d.update(reply="Your pulse is 999; that proves anxiety"),
        lambda d: d.update(opening="Your pulse is normal, so you are safe"),
    ],
)
async def test_invalid_citations_unobserved_context_and_factual_prose_fail_closed(
    mutation,
):
    r = await service(workflow="guided").run_core(
        request(), FakeContextProvider(), model=RecordingModel(mutate=mutation)
    )
    assert r["diagnostics"]["terminal_reason"] == "final_validation_failed"
    assert not r["output"]["sources"]
    assert "999" not in r["output"]["reply"]


@pytest.mark.asyncio
async def test_unselected_sources_are_never_attached():
    r = await service(workflow="guided").run_core(
        request(),
        FakeContextProvider(),
        model=RecordingModel(mutate=lambda d: d.update(citations=[])),
    )
    assert r["diagnostics"]["evidence_ids"]
    assert not r["output"]["sources"]
    assert r["diagnostics"]["generation_outcome"] == "evidence_not_selected"


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", ["student_c", "unknown"])
async def test_stale_or_missing_data_not_hidden_when_model_omits_context(profile):
    r = await service(workflow="guided").run_core(
        request(mode="full_context", consent=True, profile=profile),
        FakeContextProvider(),
        model=RecordingModel(mutate=lambda d: d.update(context_tools=[])),
    )
    assert ("stale" if profile == "student_c" else "No current reading") in r["output"][
        "reply"
    ]
    assert "4.8" not in r["output"]["reply"]


@pytest.mark.asyncio
async def test_context_failure_and_cross_profile_result_rejected():
    provider = FakeContextProvider()
    provider.overrides[("current", "student_a")] = provider.get_current_vitals(
        "student_b"
    )
    provider.calls.clear()
    r = await service(workflow="guided").run_core(
        request(mode="current_vitals", consent=True), provider, model=RecordingModel()
    )
    assert r["output"]["tool_trace"][1]["status"] == "error"
    assert "126" not in r["output"]["reply"]
    assert provider.calls == [("get_current_vitals", "student_a")]


@pytest.mark.asyncio
async def test_sessions_profiles_modes_and_concurrent_providers_isolated():
    s = service(workflow="guided")
    models = [RecordingModel(), RecordingModel(), RecordingModel()]
    requests = [
        request(mode="full_context", consent=True, profile="student_a"),
        request(mode="current_vitals", consent=True, profile="student_b"),
        request(mode="text_only", consent=True),
    ]
    results = await asyncio.gather(
        *[
            s.run_core(r, FakeContextProvider(), model=m)
            for r, m in zip(requests, models)
        ]
    )
    assert len({r["diagnostics"]["thread_id"] for r in results}) == 3
    assert models[0].packets[0]["context"]["get_current_vitals"]["heart_rate_bpm"] == 94
    assert (
        models[1].packets[0]["context"]["get_current_vitals"]["heart_rate_bpm"] == 126
    )
    assert models[2].packets[0]["context"] == {}
    provider = FakeContextProvider()
    provider.overrides[("current", "student_a")] = None
    await s.run_core(requests[0], provider, model=models[0])
    assert not models[0].packets[1]["context"]["get_current_vitals"]["available"]
    assert "94" not in json.dumps(models[0].packets[1]["context"]["get_current_vitals"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message,reason",
    [
        ("I cannot stay safe", "urgent_support"),
        ("Do I have anxiety?", "clinical_scope"),
    ],
)
async def test_safety_and_scope_before_any_tool_or_model(message, reason):
    model, provider = RecordingModel(), FakeContextProvider()
    r = await service(workflow="guided").run_core(
        request(mode="full_context", consent=True, message=message),
        provider,
        model=model,
    )
    assert r["diagnostics"]["terminal_reason"] == reason
    assert not provider.calls and not model.packets and not r["output"]["tool_trace"]


@pytest.mark.asyncio
async def test_exercise_four_tool_bound_and_approved_source():
    r = await service(workflow="guided").run_core(
        request(
            mode="full_context",
            consent=True,
            message="Could I choose a grounding exercise to help with stress?",
        ),
        FakeContextProvider(),
        model=RecordingModel(),
    )
    assert r["diagnostics"]["tool_call_count"] == 4
    assert r["diagnostics"]["model_calls"] == 1
    assert "optional activity" in r["output"]["reply"]
    assert "adapted from the source.\n\n1." in r["output"]["reply"]
    assert "\n2." in r["output"]["reply"]
    assert any(s["source_id"] == "who-stress-guide" for s in r["output"]["sources"])


@pytest.mark.asyncio
async def test_local_selector_prefers_concern_specific_excerpt_over_generic_opening():
    from mindsync.ai.model import LocalGuidanceModel

    packet = {
        "user_message": "I'm stressed about exams and sleeping poorly. Could we look at recent patterns?",
        "evidence": {
            "generic": {
                "sentences": [
                    {
                        "number": 1,
                        "text": "Make a note of what helps so you can look back.",
                    }
                ],
                "selectable_ranges": [{"sentence_start": 1, "sentence_end": 1}],
            },
            "specific": {
                "sentences": [
                    {
                        "number": 1,
                        "text": "This approach can help with stress and sleep.",
                    }
                ],
                "selectable_ranges": [{"sentence_start": 1, "sentence_end": 1}],
            },
        },
        "context": {},
        "exercises": {},
    }
    from langchain_core.messages import HumanMessage

    response = await LocalGuidanceModel().afinalize(
        [HumanMessage(content=json.dumps(packet))], {}
    )
    assert json.loads(response.content)["citations"][0]["chunk_id"] == "specific"


@pytest.mark.asyncio
async def test_public_contract_and_workflow_cache_isolation(monkeypatch):
    from mindsync.contracts import ChatRequest, AgentOutput

    monkeypatch.setenv("MOCK_LLM", "true")
    monkeypatch.setenv("AGENT_WORKFLOW", "guided")
    guided_service = agent.service_for_current_loop()
    guided_service.lookup = service().lookup
    result = await agent.run_agent(
        ChatRequest(**vars(request())), FakeContextProvider()
    )
    assert isinstance(result, AgentOutput) and result.sources
    assert isinstance(create_model(), GuidedMockModel)
    monkeypatch.setenv("AGENT_WORKFLOW", "autonomous")
    assert agent.service_for_current_loop() is not guided_service
    assert type(create_model()) is MockChatModel


def test_sentence_offsets_preserve_source_text():
    text = "A complete sentence.  Another one!\nThird? Fourth."
    spans = sentence_spans(text)
    assert "".join(text[a:b] for a, b in spans) == text


@pytest.mark.asyncio
async def test_guided_conversation_uses_only_scoped_user_history():
    s, model = service(workflow="guided"), RecordingModel()
    await s.run_core(
        request(mode="full_context", consent=True, message="I worry about exams"),
        FakeContextProvider(),
        model=model,
    )
    await s.run_core(
        request(mode="full_context", consent=True, message="Can we talk about worry?"),
        FakeContextProvider(),
        model=model,
    )
    assert model.packets[1]["recent_user_messages"] == [
        {"text": "I worry about exams", "truncated": False}
    ]
    assert "94" not in json.dumps(model.packets[1]["recent_user_messages"])
    # Revoking consent, moving C to A, switching profile, or starting a session
    # must not reuse that conversation, even if the caller reuses the session ID.
    for changes in (
        {"consent": False, "mode": "full_context"},
        {"mode": "text_only", "consent": True},
        {"profile": "student_b", "mode": "full_context", "consent": True},
        {"session": "fresh", "mode": "full_context", "consent": True},
    ):
        await s.run_core(
            request(message="Can we continue?", **changes),
            FakeContextProvider(),
            model=model,
        )
        assert model.packets[-1]["recent_user_messages"] == []


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.getenv("MINDSYNC_AGENT_REAL_RAG") != "1", reason="Opt-in cached frozen RAG"
)
async def test_guided_invokes_real_frozen_search():
    s = agent.AgentService(workflow="guided")
    r = await s.run_core(
        request(message="How can grounding help during stress?"),
        FakeContextProvider(),
        model=RecordingModel(),
    )
    assert r["diagnostics"]["terminal_reason"] is None
    assert r["diagnostics"]["rag_evidence_ids"]
    assert r["output"]["sources"]
