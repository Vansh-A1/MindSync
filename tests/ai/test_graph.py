import pytest
from langchain_core.messages import AIMessage, ToolMessage
from mindsync.ai.model import ScriptedModel, ProviderError
from mindsync.ai.graph import build_graph
from agent_fixtures import request, call, final, service
from fake_context_provider import FakeContextProvider


@pytest.mark.asyncio
async def test_graph_construction_and_model_node():
    graph = build_graph()
    assert {"llm_agent", "tool_execution", "finalize"} <= graph.get_graph().nodes.keys()
    model = ScriptedModel([final()])
    result = await service().run_core(
        request(message="Hello"), FakeContextProvider(), model=model
    )
    assert result["diagnostics"]["model_calls"] == 1
    assert result["diagnostics"]["tool_call_count"] == 0
    assert not result["output"]["tool_trace"]


@pytest.mark.asyncio
async def test_tool_result_propagates_to_model_and_citation():
    s = service()
    p = s.catalog.passages["nimh-self-care:30a619917550a6bff26b"]
    quote = "Make sleep a priority . Stick to a schedule, and make sure you’re getting enough sleep."
    model = ScriptedModel(
        [
            call("search_guidance", {"query": "sleep"}),
            final(citations=[{"chunk_id": p.chunk_id, "quote": quote}]),
        ]
    )
    r = await s.run_core(request(), FakeContextProvider(), model=model)
    messages = model.calls[1]["messages"]
    result = next(m for m in messages if isinstance(m, ToolMessage))
    assert result.tool_call_id == "call1"
    assert p.text in result.content
    assert r["output"]["sources"][0]["chunk_id"] == p.chunk_id
    assert r["output"]["sources"][0]["url"] == p.url
    assert r["output"]["tool_trace"][0]["status"] == "ok"
    assert r["diagnostics"]["model_calls"] == 2


@pytest.mark.asyncio
async def test_text_mention_is_not_a_tool_call():
    model = ScriptedModel([AIMessage(content="I will call get_current_vitals now")])
    provider = FakeContextProvider()
    r = await service().run_core(
        request(mode="full_context", consent=True), provider, model=model
    )
    assert not provider.calls and not r["output"]["tool_trace"]
    assert r["diagnostics"]["terminal_reason"] == "final_validation_failed"


@pytest.mark.asyncio
async def test_four_call_budget():
    calls = [
        {"name": "get_current_vitals", "args": {}, "id": f"c{i}", "type": "tool_call"}
        for i in range(6)
    ]
    model = ScriptedModel([AIMessage(content="", tool_calls=calls)])
    provider = FakeContextProvider()
    r = await service().run_core(
        request(mode="full_context", consent=True), provider, model=model
    )
    assert len(provider.calls) == 4
    assert r["diagnostics"]["tool_call_count"] == 4
    assert r["diagnostics"]["terminal_reason"] == "tool_limit_reached"
    assert all(e["status"] == "error" for e in r["output"]["tool_trace"][4:])


@pytest.mark.asyncio
async def test_three_tool_round_limit():
    model = ScriptedModel([call("get_current_vitals", id=f"r{i}") for i in range(4)])
    provider = FakeContextProvider()
    r = await service().run_core(
        request(mode="full_context", consent=True), provider, model=model
    )
    assert len(provider.calls) == 3
    assert r["diagnostics"]["tool_rounds"] == 3
    assert model.calls[-1]["tool_names"] == []
    assert r["diagnostics"]["terminal_reason"] == "tool_limit_reached"


@pytest.mark.asyncio
async def test_provider_failure_sanitized():
    model = ScriptedModel([ProviderError("rate_limited")])
    r = await service().run_core(request(), FakeContextProvider(), model=model)
    assert r["diagnostics"]["terminal_reason"] == "rate_limited"
    assert not r["output"]["sources"]
    assert "[Mock model" in r["output"]["reply"]


@pytest.mark.asyncio
async def test_missing_results_fail_closed(monkeypatch):
    import mindsync.ai.agent as module
    from langchain_core.tools import StructuredTool
    from mindsync.ai.tools import SearchArgs

    async def broken(query: str):
        return None

    tool = StructuredTool.from_function(
        coroutine=broken,
        name="search_guidance",
        description="fixture",
        args_schema=SearchArgs,
    )
    monkeypatch.setattr(
        module, "build_tools", lambda *a, **k: {"search_guidance": tool}
    )
    model = ScriptedModel([call("search_guidance", {"query": "sleep"}), final()])
    r = await service().run_core(request(), FakeContextProvider(), model=model)
    assert r["output"]["tool_trace"][0]["status"] == "error"
    assert "verified evidence" in r["output"]["reply"]
