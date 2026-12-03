import asyncio
import json
from datetime import timedelta
import pytest
from mindsync.ai.model import MockChatModel
from mindsync.ai.tools import validate_current, validate_history, ToolDataError, as_data
from mindsync.activities.exercises import get_support_exercise
from agent_fixtures import request, service
from fake_context_provider import FakeContextProvider, FIXED_NOW


@pytest.mark.asyncio
async def test_stale_and_incomplete_context():
    r = await service().run_core(
        request(mode="full_context", consent=True, profile="student_c"),
        FakeContextProvider(),
        model=MockChatModel(),
    )
    assert "stale" in r["output"]["reply"] and "incomplete" in r["output"]["reply"]
    assert "heart rate None" not in r["output"]["reply"]
    assert r["output"]["simulated_data_used"]


@pytest.mark.asyncio
async def test_missing_context():
    provider = FakeContextProvider()
    provider.overrides[("current", "student_a")] = None
    provider.overrides[("history", "student_a")] = None
    r = await service().run_core(
        request(mode="full_context", consent=True), provider, model=MockChatModel()
    )
    assert (
        "No current reading" in r["output"]["reply"]
        and "No history summary" in r["output"]["reply"]
    )
    assert not r["output"]["simulated_data_used"]


@pytest.mark.asyncio
async def test_provider_exception_not_exposed():
    provider = FakeContextProvider()
    provider.error = RuntimeError("secret-token-other-profile-private-health")
    r = await service().run_core(
        request(mode="full_context", consent=True), provider, model=MockChatModel()
    )
    assert "secret-token" not in json.dumps(r)
    assert any(t["status"] == "error" for t in r["output"]["tool_trace"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value",
    [
        ("heart_rate_bpm", -20),
        ("spo2_percent", 120),
        ("respiratory_rate_per_min", float("nan")),
        ("simulated", "true"),
        ("measured_at", "bad date"),
        ("measured_at", FIXED_NOW + timedelta(days=1)),
        ("activity_level", "resting"),
        ("activity_level", 1.1),
        ("activity_level", True),
        ("heart_rate_bpm", 251),
    ],
)
async def test_invalid_current_data(field, value):
    provider = FakeContextProvider()
    data = as_data(provider.get_current_vitals("student_a"))
    data[field] = value
    with pytest.raises(ToolDataError):
        validate_current(data, "student_a", FIXED_NOW)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value",
    [
        ("window_days", 14),
        ("sample_count", -1),
        ("missing_fraction", 1.5),
        ("recent_sleep_avg_hours", 25),
        ("simulated", None),
    ],
)
async def test_invalid_history_data(field, value):
    data = as_data(FakeContextProvider().get_history_summary("student_a"))
    data[field] = value
    with pytest.raises(ToolDataError):
        validate_history(data, "student_a")


@pytest.mark.asyncio
async def test_tool_timeout():
    class Slow(FakeContextProvider):
        async def get_current_vitals(self, *args):
            await asyncio.sleep(0.2)

    r = await service(tool_timeout_seconds=0.001).run_core(
        request(mode="current_vitals", consent=True), Slow(), model=MockChatModel()
    )
    assert any("timed out" in e["summary"] for e in r["output"]["tool_trace"])


@pytest.mark.asyncio
async def test_unverified_evidence_rejected():
    s = service()
    p = s.catalog.passages["nimh-self-care:30a619917550a6bff26b"]

    def forged(query, top_k):
        return [p.model_copy(update={"url": "https://evil.example/"})]

    r = await service(lookup=forged).run_core(
        request(), FakeContextProvider(), model=MockChatModel()
    )
    assert (
        r["output"]["sources"] == []
        and r["output"]["tool_trace"][0]["status"] == "error"
    )


@pytest.mark.parametrize("name", ["grounding", "mindful_attention", "worry_reflection"])
def test_approved_exercises_source_identity(name):
    result = get_support_exercise(name)
    assert result["id"] == name and result["steps"]
    assert result["source"]["chunk_id"] == result["evidence"]["chunk_id"]
    assert result["source"]["url"] == result["evidence"]["url"]


def test_unapproved_exercise_rejected():
    with pytest.raises(ValueError):
        get_support_exercise("invented_clinical_treatment")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [{"query": ""}, {"query": "   "}, {"query": "sleep", "profile_id": "student_b"}],
)
async def test_search_argument_validation_before_execution(arguments):
    from mindsync.ai.model import ScriptedModel
    from agent_fixtures import call, final

    calls = []

    def lookup(*args, **kwargs):
        calls.append(args)
        return []

    r = await service(lookup=lookup).run_core(
        request(),
        FakeContextProvider(),
        model=ScriptedModel([call("search_guidance", arguments), final()]),
    )
    assert calls == []
    assert r["output"]["tool_trace"][0]["status"] == "error"


@pytest.mark.asyncio
async def test_synchronous_context_provider_supported():
    class SyncProvider:
        def __init__(self, current):
            self.current = current
            self.profile = None

        def get_current_vitals(self, profile_id):
            self.profile = profile_id
            return self.current

    provider = SyncProvider(FakeContextProvider().get_current_vitals("student_a"))
    r = await service().run_core(
        request(mode="current_vitals", consent=True), provider, model=MockChatModel()
    )
    assert provider.profile == "student_a"
    assert r["output"]["simulated_data_used"]
    assert all(e["status"] == "ok" for e in r["output"]["tool_trace"])


@pytest.mark.asyncio
async def test_exercise_model_receives_original_source_separately_from_adapted_steps():
    from mindsync.ai.model import ScriptedModel
    from langchain_core.messages import ToolMessage
    from agent_fixtures import call, final

    s = service()
    model = ScriptedModel(
        [
            call("get_support_exercise", {"exercise_type": "grounding"}),
            final(exercise="grounding"),
        ]
    )
    result = await s.run_core(
        request(message="Could I try grounding?"), FakeContextProvider(), model=model
    )
    message = next(m for m in model.calls[1]["messages"] if isinstance(m, ToolMessage))
    data = json.loads(message.content)["data"]
    canonical = s.catalog.passages[data["chunk_id"]]
    assert data["source_passage"] == canonical.text
    assert data["source_passage"] != " ".join(data["steps"])
    assert result["output"]["sources"][0]["chunk_id"] == canonical.chunk_id
    assert result["diagnostics"]["terminal_reason"] is None
