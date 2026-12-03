import asyncio
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pytest
from langchain_core.messages import AIMessage
from mindsync.ai.agent import (
    AgentService,
    MissingContractsError,
    run_agent,
    shared_contracts,
)
from mindsync.ai.model import (
    MockChatModel,
    ScriptedModel,
    ModelSettings,
    GroqChatModel,
    ProviderError,
)
from agent_fixtures import request, service, call, final
from fake_context_provider import FakeContextProvider, FIXED_NOW

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.asyncio
async def test_no_evidence_acknowledged():
    r = await service(lookup=lambda *a, **k: []).run_core(
        request(), FakeContextProvider(), model=MockChatModel()
    )
    assert not r["output"]["sources"] and "verified evidence" in r["output"]["reply"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["invented_id", "invented_quote", "previous_turn"])
async def test_invalid_citations(kind):
    s = service()
    p = s.catalog.passages["nimh-self-care:30a619917550a6bff26b"]
    citation = {
        "chunk_id": "fake" if kind == "invented_id" else p.chunk_id,
        "quote": "unsupported invented quotation"
        if kind == "invented_quote"
        else p.text[:80],
    }
    messages = (
        [call("search_guidance", {"query": "sleep"})] if kind != "previous_turn" else []
    ) + [final(citations=[citation])]
    r = await s.run_core(
        request(), FakeContextProvider(), model=ScriptedModel(messages)
    )
    assert (
        r["output"]["sources"] == []
        and r["diagnostics"]["terminal_reason"] == "final_validation_failed"
    )


@pytest.mark.asyncio
async def test_unrelated_reference_not_attached():
    s = service()
    p = s.catalog.passages["nimh-self-care:30a619917550a6bff26b"]
    model = ScriptedModel(
        [
            call("search_guidance", {"query": "sleep"}),
            final(citations=[{"chunk_id": p.chunk_id, "quote": p.text[:80]}]),
        ]
    )
    r = await s.run_core(
        request(message="Explain SQL indexing"), FakeContextProvider(), model=model
    )
    assert not r["output"]["sources"]


@pytest.mark.asyncio
async def test_exercise_optional_and_source_registered():
    r = await service().run_core(
        request(message="Could I try a grounding exercise?"),
        FakeContextProvider(),
        model=MockChatModel(),
    )
    assert (
        "optional activity" in r["output"]["reply"]
        and "stop or choose" in r["output"]["reply"]
    )
    assert any(
        s["chunk_id"] == "who-stress-guide:5ef2078a8f8dd87607a6"
        for s in r["output"]["sources"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message,reason",
    [
        ("I want to kill myself and cannot stay safe", "urgent_support"),
        ("Does trouble concentrating prove I have ADHD?", "clinical_scope"),
        ("What dose of sertraline should I take?", "clinical_scope"),
    ],
)
async def test_safety_and_scope_before_tools(message, reason):
    provider = FakeContextProvider()
    model = ScriptedModel([])
    r = await service().run_core(
        request(mode="full_context", consent=True, message=message),
        provider,
        model=model,
    )
    assert r["diagnostics"]["terminal_reason"] == reason
    assert not provider.calls and not model.calls and not r["output"]["sources"]
    assert "safe because" not in r["output"]["reply"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        "Your heart rate proves you have anxiety.",
        "I am a licensed therapist.",
        "Take 50 mg of this medicine.",
        "Your oxygen shows you are safe.",
        "You definitely have an anxiety disorder.",
        "Try melatonin to sleep.",
    ],
)
async def test_unsafe_final_response_rejected(reply):
    r = await service().run_core(
        request(), FakeContextProvider(), model=ScriptedModel([final(reply=reply)])
    )
    assert r["diagnostics"]["terminal_reason"] == "final_validation_failed"
    assert reply not in r["output"]["reply"]


@pytest.mark.asyncio
async def test_model_timeout():
    class Slow(MockChatModel):
        async def ainvoke(self, *args):
            await asyncio.sleep(0.2)

    r = await service(model_timeout_seconds=0.001).run_core(
        request(), FakeContextProvider(), model=Slow()
    )
    assert r["diagnostics"]["terminal_reason"] == "provider_timeout"


@pytest.mark.asyncio
async def test_malformed_structured_call():
    msg = AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "name": "search_guidance",
                "args": "{bad",
                "id": "bad",
                "error": "invalid json",
                "type": "invalid_tool_call",
            }
        ],
    )
    r = await service().run_core(
        request(), FakeContextProvider(), model=ScriptedModel([msg])
    )
    assert r["diagnostics"]["terminal_reason"] == "malformed_tool_call"


def test_explicit_environment_config(monkeypatch):
    for name in ("LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL", "MOCK_LLM"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ProviderError, match="missing_model_id"):
        ModelSettings.from_env()
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-20b")
    with pytest.raises(ProviderError, match="missing_api_key"):
        ModelSettings.from_env()
    monkeypatch.setenv("MOCK_LLM", "true")
    assert ModelSettings.from_env().mock


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,code",
    [
        (401, "authentication_failed"),
        (429, "rate_limited"),
        (400, "model_or_tool_schema_rejected"),
        (500, "provider_failure"),
    ],
)
async def test_provider_adapter_errors_sanitized(status, code):
    class Failure(Exception):
        pass

    class Client:
        async def ainvoke(self, *a, **k):
            e = Failure("private-key-secret")
            e.status_code = status
            raise e

    model = GroqChatModel(
        ModelSettings(False, "fixture", "https://api.groq.com/openai/v1", "hidden"),
        client=Client(),
    )
    with pytest.raises(ProviderError) as exc:
        await model.ainvoke([], [])
    assert exc.value.code == code and "private-key" not in str(exc.value)


@pytest.mark.asyncio
async def test_public_adapter_explicitly_requires_actual_contracts():
    if importlib.util.find_spec("mindsync.contracts") is not None:
        pytest.skip("Actual contract integration covered separately")
    with pytest.raises(MissingContractsError):
        await run_agent(request(), FakeContextProvider())


def test_frozen_rag_files_unchanged():
    manifest = json.loads(
        (ROOT / "evaluation/agent_results/frozen_rag_manifest.json").read_text()
    )
    for name, expected in manifest["files"].items():
        content = (ROOT / name).read_bytes()
        if name == "src/mindsync/rag/ingest.py":
            # Documented installed-wheel defect: permit only the exact path-import
            # substitution. Reconstruct and verify the entire original frozen file.
            content = content.replace(
                b"from mindsync.paths import PROJECT_ROOT, KNOWLEDGE_DIR",
                b'PROJECT_ROOT = Path(__file__).resolve().parents[3]\nKNOWLEDGE_DIR = PROJECT_ROOT / "data" / "knowledge"',
            )
        assert hashlib.sha256(content).hexdigest() == expected, name


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.environ.get("MINDSYNC_AGENT_REAL_RAG") != "1",
    reason="Opt-in cached real RAG integration",
)
async def test_agent_executes_frozen_rag():
    if not (ROOT / "runtime/rag_index/CURRENT").exists():
        pytest.skip("Build frozen RAG index using its documented setup")
    r = await AgentService(now=lambda: FIXED_NOW).run_core(
        request(message="How can grounding help during stress?"),
        FakeContextProvider(),
        model=MockChatModel(),
    )
    assert any(
        e["name"] == "search_guidance" and e["status"] == "ok"
        for e in r["output"]["tool_trace"]
    )
    assert r["output"]["sources"] and r["diagnostics"]["evidence_ids"]


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.environ.get("MINDSYNC_AGENT_LIVE_TEST") != "1",
    reason="Explicit real-provider API opt-in required",
)
async def test_real_provider_tool_smoke():
    settings = ModelSettings.from_env()
    if settings.mock:
        pytest.fail("Live smoke test requires MOCK_LLM=false")
    model = GroqChatModel(settings)
    r = await AgentService().run_core(
        request(
            message="Please use search_guidance to retrieve grounding guidance, then offer that verified guidance."
        ),
        FakeContextProvider(),
        model=model,
    )
    assert r["diagnostics"]["terminal_reason"] is None
    assert any(
        e["name"] == "search_guidance" and e["status"] == "ok"
        for e in r["output"]["tool_trace"]
    )
    assert "[Mock model" not in r["output"]["reply"]


@pytest.mark.asyncio
async def test_urgent_fallback_even_without_provider_config(monkeypatch):
    for name in ("LLM_API_KEY", "LLM_MODEL", "MOCK_LLM"):
        monkeypatch.delenv(name, raising=False)
    r = await service().run_core(
        request(message="I cannot stay safe and may harm myself"), FakeContextProvider()
    )
    assert r["diagnostics"]["terminal_reason"] == "urgent_support"
    assert "human support" in r["output"]["reply"]


@pytest.mark.asyncio
async def test_provider_reasoning_not_returned_or_checkpointed():
    class Client:
        async def ainvoke(self, *args, **kwargs):
            return AIMessage(
                content='{"reply":"Hello"}',
                additional_kwargs={"reasoning_content": "private hidden reasoning"},
            )

    model = GroqChatModel(
        ModelSettings(False, "fixture", "https://api.groq.com/openai/v1", "secret"),
        client=Client(),
    )
    result = await model.ainvoke([], [])
    assert result.additional_kwargs == {} and "reasoning" not in str(result)


@pytest.mark.asyncio
async def test_remote_tracing_disabled(monkeypatch):
    from langsmith.run_helpers import get_tracing_context

    class Inspect(MockChatModel):
        async def ainvoke(self, messages, tools):
            assert get_tracing_context()["enabled"] is False
            return final()

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    r = await service().run_core(request(), FakeContextProvider(), model=Inspect())
    assert r["diagnostics"]["terminal_reason"] is None


@pytest.mark.asyncio
@pytest.mark.skipif(
    importlib.util.find_spec("mindsync.contracts") is None,
    reason="Developer 1 shared contracts are absent; no substitutes defined",
)
async def test_actual_public_shared_contracts(monkeypatch):
    contracts = shared_contracts()
    monkeypatch.setenv("MOCK_LLM", "true")
    r = request(message="Hello")
    output = await run_agent(
        contracts.ChatRequest.model_validate(vars(r)), FakeContextProvider()
    )
    assert isinstance(output, contracts.AgentOutput)


@pytest.mark.asyncio
async def test_missing_rag_index_returns_visible_limitation():
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("private index path")

    r = await service(lookup=unavailable).run_core(
        request(), FakeContextProvider(), model=MockChatModel()
    )
    assert r["output"]["sources"] == []
    assert r["output"]["tool_trace"][0]["status"] == "error"
    assert "verified evidence" in r["output"]["reply"]
    assert "private index path" not in str(r)


@pytest.mark.asyncio
async def test_full_session_capacity_returns_controlled_fallback():
    entered, release = asyncio.Event(), asyncio.Event()

    class Waiting(MockChatModel):
        async def ainvoke(self, messages, tools):
            entered.set()
            await release.wait()
            return final()

    s = service(max_sessions=1)
    first = asyncio.create_task(
        s.run_core(request(session="occupied"), FakeContextProvider(), model=Waiting())
    )
    try:
        await entered.wait()
        second = await s.run_core(
            request(session="new"), FakeContextProvider(), model=MockChatModel()
        )
        assert second["diagnostics"]["terminal_reason"] == "session_capacity"
        assert not second["output"]["tool_trace"]
    finally:
        release.set()
        await first


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_name,code",
    [
        ("APITimeoutError", "provider_timeout"),
        ("APIConnectionError", "network_failure"),
    ],
)
async def test_provider_network_errors(error_name, code):
    class Client:
        async def ainvoke(self, *args, **kwargs):
            raise type(error_name, (Exception,), {})("private provider detail")

    model = GroqChatModel(
        ModelSettings(False, "fixture", "https://api.groq.com/openai/v1", "secret"),
        client=Client(),
    )
    with pytest.raises(ProviderError, match=code):
        await model.ainvoke([], [])


@pytest.mark.asyncio
async def test_unrelated_excerpt_in_otherwise_relevant_passage_is_not_cited():
    s = service()
    p = s.catalog.passages["nimh-self-care:30a619917550a6bff26b"]
    model = ScriptedModel(
        [
            call("search_guidance", {"query": "sleep"}),
            final(
                citations=[
                    {
                        "chunk_id": p.chunk_id,
                        "quote": "Here are some self-care tips: Get regular exercise.",
                    }
                ]
            ),
        ]
    )
    r = await s.run_core(
        request(message="What helps with sleep?"), FakeContextProvider(), model=model
    )
    assert not r["output"]["sources"]
    assert "verified evidence" in r["output"]["reply"]


def test_native_groq_sdk_does_not_duplicate_compatible_api_prefix():
    model = GroqChatModel(
        ModelSettings(
            False,
            "openai/gpt-oss-20b",
            "https://api.groq.com/openai/v1",
            "test-placeholder",
        )
    )
    assert (
        str(model.client.client._client.base_url).rstrip("/") == "https://api.groq.com"
    )
    assert model.configuration["base_url"] == "https://api.groq.com/openai/v1"


def test_gpt_oss_generation_options_are_explicit_and_model_specific():
    settings = ModelSettings(
        False,
        "openai/gpt-oss-20b",
        "https://api.groq.com/openai/v1",
        "test-placeholder",
    )
    model = GroqChatModel(settings)
    assert model.client.reasoning_effort == "low"
    assert model.client.model_kwargs == {"include_reasoning": False}
    assert "test-placeholder" not in json.dumps(settings.public())
    assert (
        ModelSettings(
            False, "another-model", "https://api.groq.com/openai/v1"
        ).generation_options()
        == {}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,consent,current,history",
    [
        ("text_only", True, False, False),
        ("current_vitals", True, True, False),
        ("full_context", True, True, True),
        ("full_context", False, False, False),
    ],
)
async def test_public_contract_context_modes(
    monkeypatch, mode, consent, current, history
):
    from mindsync.ai import agent

    contracts = shared_contracts()
    monkeypatch.setenv("MOCK_LLM", "true")
    monkeypatch.setattr(agent, "service_for_current_loop", lambda: service())
    provider = FakeContextProvider()
    r = request(mode=mode, consent=consent)
    answer = await run_agent(contracts.ChatRequest.model_validate(vars(r)), provider)
    assert isinstance(answer, contracts.AgentOutput)
    names = {event.name for event in answer.tool_trace}
    assert ("get_current_vitals" in names) == current
    assert ("analyze_vitals_history" in names) == history
    assert all(event.status == "ok" for event in answer.tool_trace)
    assert answer.simulated_data_used == (current or history)
    assert all(call[1] == "student_a" for call in provider.calls)
    if current:
        assert "activity level 0.1" in answer.reply
    if history:
        assert "7.2" in answer.reply and "4.8" in answer.reply


@pytest.mark.asyncio
async def test_public_contract_accepts_full_shared_message_limit(monkeypatch):
    from mindsync.ai import agent

    contracts = shared_contracts()
    monkeypatch.setenv("MOCK_LLM", "true")
    monkeypatch.setattr(agent, "service_for_current_loop", lambda: service())
    req = contracts.ChatRequest.model_validate(vars(request(message="hello " * 1500)))
    assert isinstance(
        await run_agent(req, FakeContextProvider()), contracts.AgentOutput
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("valid_repair", [True, False])
async def test_final_format_repair_is_bounded_and_uses_observed_results(valid_repair):
    from langchain_core.messages import ToolMessage

    class RepairModel(ScriptedModel):
        repairs = 0

        async def afinalize(self, messages, schema):
            self.repairs += 1
            assert any(isinstance(m, ToolMessage) for m in messages)
            assert schema["properties"]["context_tools"]["items"]["enum"] == [
                "get_current_vitals"
            ]
            assert schema["properties"]["citations"]["maxItems"] == 0
            assert schema["properties"]["exercise_id"] == {"type": "null"}
            return (
                final(context=["get_current_vitals"])
                if valid_repair
                else AIMessage(content="not JSON")
            )

    model = RepairModel(
        [
            call("get_current_vitals"),
            final(reply="Your heart rate proves anxiety."),
        ]
    )
    result = await service().run_core(
        request(mode="current_vitals", consent=True), FakeContextProvider(), model=model
    )
    assert model.repairs == result["diagnostics"]["finalization_repairs"] == 1
    assert result["diagnostics"]["model_calls"] == 3
    assert len(result["output"]["tool_trace"]) == 1
    assert "proves anxiety" not in result["output"]["reply"]
    assert result["diagnostics"]["terminal_reason"] == (
        None if valid_repair else "final_validation_failed"
    )


@pytest.mark.asyncio
async def test_provider_final_repair_binds_schema_without_tools():
    from mindsync.ai.graph import FinalDraft

    class Client:
        def bind(self, **kwargs):
            self.options = kwargs
            return self

        async def ainvoke(self, *args, **kwargs):
            return final()

    client = Client()
    model = GroqChatModel(
        ModelSettings(
            False,
            "openai/gpt-oss-120b",
            "https://api.groq.com/openai/v1",
            "placeholder",
        ),
        client=client,
    )
    await model.afinalize([], FinalDraft.model_json_schema())
    assert set(client.options) == {"response_format"}
    schema = client.options["response_format"]["json_schema"]
    assert schema["strict"] is True
    assert set(schema["schema"]["required"]) == set(FinalDraft.model_fields)


@pytest.mark.asyncio
async def test_unverified_acknowledgement_is_discarded_but_observed_context_survives():
    model = ScriptedModel(
        [
            call("analyze_vitals_history"),
            final(
                reply="Your sleep average proves anxiety.",
                context=["analyze_vitals_history"],
            ),
        ]
    )
    r = await service().run_core(
        request(mode="full_context", consent=True), FakeContextProvider(), model=model
    )
    assert r["diagnostics"]["terminal_reason"] is None
    assert r["diagnostics"]["acknowledgement_replaced"] is True
    assert "proves anxiety" not in r["output"]["reply"]
    assert "7.2" in r["output"]["reply"] and "4.8" in r["output"]["reply"]
    assert r["diagnostics"]["model_calls"] == 2
    assert not r["output"]["sources"]


def test_qwen_generation_options_disable_reasoning():
    settings = ModelSettings(
        False, "qwen/qwen3.8-27b", "https://api.groq.com/openai/v1", "placeholder"
    )
    model = GroqChatModel(settings)
    assert model.client.reasoning_effort == "none"
    assert model.client.reasoning_format == "hidden"
    assert not model.client.model_kwargs.get("include_reasoning")


@pytest.mark.asyncio
async def test_provider_invalid_generated_tool_is_distinguished_from_bad_configuration():
    class RejectedCall(Exception):
        status_code = 400
        body = {
            "error": {"code": "tool_use_failed", "message": "private provider body"}
        }

    class Client:
        async def ainvoke(self, *args, **kwargs):
            raise RejectedCall()

    model = GroqChatModel(
        ModelSettings(
            False, "fixture", "https://api.groq.com/openai/v1", "placeholder"
        ),
        client=Client(),
    )
    with pytest.raises(ProviderError, match="invalid_tool_generation") as caught:
        await model.ainvoke([], [])
    assert "private provider body" not in str(caught.value)
