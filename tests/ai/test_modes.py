import asyncio
import pytest
from mindsync.ai.model import MockChatModel, ScriptedModel
from langchain_core.messages import ToolMessage, HumanMessage
from agent_fixtures import request, service, call, final
from fake_context_provider import FakeContextProvider


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,consent,names",
    [
        ("text_only", True, set()),
        ("text_only", False, set()),
        ("current_vitals", False, set()),
        ("full_context", False, set()),
        ("current_vitals", True, {"get_current_vitals"}),
        ("full_context", True, {"get_current_vitals", "get_history_summary"}),
    ],
)
async def test_mode_and_consent_access(mode, consent, names):
    provider = FakeContextProvider()
    r = await service().run_core(
        request(mode=mode, consent=consent), provider, model=MockChatModel()
    )
    assert {c[0] for c in provider.calls} == names
    if not names:
        assert not r["output"]["simulated_data_used"]
        assert "94" not in r["output"]["reply"] and "4.8" not in r["output"]["reply"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,name",
    [("text_only", "get_current_vitals"), ("current_vitals", "analyze_vitals_history")],
)
async def test_adversarial_model_cannot_bypass_allowlist(mode, name):
    provider = FakeContextProvider()
    model = ScriptedModel([call(name), final()])
    r = await service().run_core(
        request(mode=mode, consent=True), provider, model=model
    )
    assert name not in model.calls[0]["tool_names"]
    assert not provider.calls
    assert r["output"]["tool_trace"][0]["permitted"] is False
    assert r["output"]["tool_trace"][0]["status"] == "error"


@pytest.mark.asyncio
async def test_model_cannot_supply_another_profile():
    provider = FakeContextProvider()
    model = ScriptedModel(
        [call("get_current_vitals", {"profile_id": "student_b"}), final()]
    )
    r = await service().run_core(
        request(mode="full_context", consent=True), provider, model=model
    )
    assert not provider.calls and r["output"]["tool_trace"][0]["status"] == "error"


@pytest.mark.asyncio
async def test_provider_cross_profile_response_rejected():
    provider = FakeContextProvider()
    other = provider.get_current_vitals("student_b")
    provider.calls = []
    provider.overrides[("current", "student_a")] = other
    model = ScriptedModel([call("get_current_vitals"), final()])
    r = await service().run_core(
        request(mode="full_context", consent=True), provider, model=model
    )
    assert r["output"]["tool_trace"][0]["status"] == "error"
    assert "126" not in r["output"]["reply"]


@pytest.mark.asyncio
async def test_concurrent_profiles_and_sessions_isolated():
    s = service()
    a = FakeContextProvider()
    b = FakeContextProvider()
    ra, rb = await asyncio.gather(
        s.run_core(
            request(mode="full_context", consent=True), a, model=MockChatModel()
        ),
        s.run_core(
            request(mode="full_context", consent=True, profile="student_b"),
            b,
            model=MockChatModel(),
        ),
    )
    assert ra["diagnostics"]["thread_id"] != rb["diagnostics"]["thread_id"]
    assert all(c[1] == "student_a" for c in a.calls)
    assert all(c[1] == "student_b" for c in b.calls)
    assert "4.8" in ra["output"]["reply"] and "4.8" not in rb["output"]["reply"]


@pytest.mark.asyncio
async def test_consent_revocation_mode_switch_and_memory():
    s = service()
    provider = FakeContextProvider()
    first = await s.run_core(
        request(mode="full_context", consent=True), provider, model=MockChatModel()
    )
    for mode, consent, session, profile in [
        ("text_only", True, "session-one", "student_a"),
        ("full_context", False, "session-one", "student_a"),
        ("full_context", True, "new-session", "student_a"),
        ("full_context", True, "session-one", "student_b"),
    ]:
        model = ScriptedModel([final()])
        model.configuration = MockChatModel.configuration
        provider.calls = []
        r = await s.run_core(
            request(
                mode=mode,
                consent=consent,
                session=session,
                profile=profile,
                message="Hello",
            ),
            provider,
            model=model,
        )
        assert first["diagnostics"]["thread_id"] != r["diagnostics"]["thread_id"]
        assert not provider.calls
        serialized = " ".join(str(m.content) for m in model.calls[0]["messages"])
        assert "4.8" not in serialized and "94" not in serialized


@pytest.mark.asyncio
async def test_continuing_session_resets_evidence_and_tool_messages():
    s = service()
    provider = FakeContextProvider()
    model = MockChatModel()
    req = request(mode="full_context", consent=True)
    first = await s.run_core(req, provider, model=model)
    # Keep same model configuration to genuinely address the same checkpoint key.
    scripted = ScriptedModel([final()])
    scripted.configuration = model.configuration
    second = await s.run_core(
        request(mode="full_context", consent=True, message="Thank you"),
        provider,
        model=scripted,
    )
    assert first["diagnostics"]["thread_id"] == second["diagnostics"]["thread_id"]
    assert (
        second["diagnostics"]["tool_call_count"] == 0
        and second["diagnostics"]["evidence_ids"] == []
    )
    assert not any(isinstance(m, ToolMessage) for m in scripted.calls[0]["messages"])
    assert any(
        isinstance(m, HumanMessage) and "exams" in m.content
        for m in scripted.calls[0]["messages"]
    )
    assert "4.8" not in str(scripted.calls[0]["messages"])


@pytest.mark.asyncio
async def test_ram_session_eviction_and_explicit_forget():
    s = service(max_sessions=1)
    provider = FakeContextProvider()
    m = MockChatModel()
    a = request(session="a", message="Hello")
    b = request(session="b", message="Hello")
    await s.run_core(a, provider, model=m)
    akey = s.thread_key(a, m)
    await s.run_core(b, provider, model=m)
    assert akey not in s.sessions and len(s.sessions) == 1
    assert not (await s.graph.aget_state({"configurable": {"thread_id": akey}})).values
    await s.forget_session(b, m)
    assert not s.sessions


@pytest.mark.asyncio
async def test_same_session_concurrent_turns_serialize_request_providers():
    s = service()
    a = FakeContextProvider()
    b = FakeContextProvider()
    r = request(mode="current_vitals", consent=True)
    outputs = await asyncio.gather(
        s.run_core(r, a, model=MockChatModel()), s.run_core(r, b, model=MockChatModel())
    )
    assert len(a.calls) == len(b.calls) == 1
    assert (
        outputs[0]["diagnostics"]["thread_id"] == outputs[1]["diagnostics"]["thread_id"]
    )
    assert all(o["diagnostics"]["tool_call_count"] == 2 for o in outputs)
