"""Integrated application boundaries, without external API calls."""

import asyncio
from datetime import datetime, timedelta, timezone
import stat

import pytest
from fastapi.testclient import TestClient

from mindsync.ai import agent as intelligence
from mindsync.ai.model import MODEL_BACKEND
from mindsync.config import Settings
from mindsync.contracts import AgentOutput, ChatRequest, VitalReading
from mindsync.platform.api import create_app
from mindsync.platform.backends import selected_backend
from mindsync.platform.context_service import (
    SQLiteContextProvider,
    SnapshotContextProvider,
)
from mindsync.storage.repository import Repository
from mindsync.storage.migrations import migrate


def body(**updates):
    return {
        "session_id": "same-session",
        "profile_id": "student_a",
        "message": "I am stressed about exams and sleeping poorly",
        "mode": "text_only",
        "consent_to_use_vitals": False,
        **updates,
    }


@pytest.fixture
def local_client(tmp_path, monkeypatch):
    # Actual LangGraph, tools, canonical catalog and contracts. Only retrieval
    # inference is injected for fast offline coverage; cached RAG has its own test.
    from mindsync.ai.agent import AgentService
    from mindsync.ai.tools import EvidenceCatalog
    from mindsync.rag.schemas import EvidenceChunk

    catalog = EvidenceCatalog()
    p = catalog.passages["nimh-self-care:30a619917550a6bff26b"]
    service = AgentService(
        workflow="guided",
        catalog=catalog,
        lookup=lambda query, top_k: [
            EvidenceChunk(**p.model_dump(), score=0.01, method="hybrid")
        ],
    )
    monkeypatch.setattr(intelligence, "service_for_current_loop", lambda: service)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("MOCK_LLM", "false")
    with TestClient(
        create_app(Settings(db_path=tmp_path / "app.db", agent="local"))
    ) as client:
        yield client


def test_local_backend_is_labelled_and_actual_graph_runs(local_client):
    r = local_client.post("/chat", json=body())
    assert r.status_code == 200
    assert r.headers["X-MindSync-Backend"] == "local"
    assert r.headers["X-MindSync-Outcome"] == "grounded_selection"
    assert "no language model" in r.json()["reply"]
    assert (
        r.json()["sources"] and r.json()["tool_trace"][0]["name"] == "search_guidance"
    )


@pytest.mark.parametrize("mode", ["current_vitals", "full_context"])
def test_urgent_before_consent_and_profile_lookup(local_client, mode):
    r = local_client.post(
        "/chat?backend=live",
        json=body(
            mode=mode,
            profile_id="not-a-profile",
            message="I might hurt myself tonight and cannot stay safe",
        ),
    )
    assert r.status_code == 200
    assert r.json()["safety_route"] == "urgent_support"
    assert r.json()["tool_trace"] == [] and r.json()["sources"] == []
    assert r.headers["X-MindSync-Outcome"] == "urgent_support"


def test_live_missing_config_does_not_substitute_local_or_mock(local_client):
    r = local_client.post("/chat?backend=live", json=body())
    assert r.status_code == 200
    assert r.headers["X-MindSync-Outcome"] == "missing_model_id"
    assert not r.json()["sources"]
    assert "no language model" not in r.json()["reply"]
    health = local_client.get("/health").json()
    assert not next(b for b in health["backends"] if b["id"] == "live")["configured"]


def test_health_rejects_wrong_provider_origin_without_network(monkeypatch):
    from mindsync.platform.backends import status

    monkeypatch.setenv("LLM_API_KEY", "synthetic-test-key")
    monkeypatch.setenv("LLM_MODEL", "synthetic-model")
    monkeypatch.setenv("MOCK_LLM", "false")
    monkeypatch.setenv("LLM_BASE_URL", "https://untrusted.example/openai/v1")
    result = status("live", True)
    assert not result["ready"] and "unsupported provider endpoint" in result["reason"]
    assert "synthetic-test-key" not in str(result)


def test_explicit_app_freshness_policy_reaches_agent_and_resets(tmp_path):
    from mindsync.ai.tools import validate_current, FRESHNESS_MINUTES

    observed = []
    now = datetime.now(timezone.utc)
    value = VitalReading(
        profile_id="student_a",
        measured_at=now - timedelta(minutes=180),
        heart_rate_bpm=80,
    )

    async def inspect(request, provider):
        observed.append(validate_current(value, request.profile_id, now)["data_stale"])
        return AgentOutput(reply="Synthetic policy test")

    with TestClient(
        create_app(
            Settings(db_path=tmp_path / "fresh.db", stale_after_minutes=240),
            agent=inspect,
        )
    ) as client:
        assert client.post("/chat", json=body()).status_code == 200
    assert observed == [False]
    assert FRESHNESS_MINUTES.get() is None


def test_compare_fresh_sessions_fixed_context_and_identical_evidence(local_client):
    data = body(consent_to_use_vitals=True)
    a = local_client.post("/compare?backend=local", json=data).json()
    b = local_client.post("/compare?backend=local", json=data).json()
    assert a["run_id"] != b["run_id"]
    assert a["identical_rag_evidence"] and a["evidence_comparison_applicable"]
    results = a["results"]
    assert [r["mode"] for r in results] == [
        "text_only",
        "current_vitals",
        "full_context",
    ]
    assert [[t["name"] for t in r["response"]["tool_trace"]] for r in results] == [
        ["search_guidance"],
        ["search_guidance", "get_current_vitals"],
        ["search_guidance", "get_current_vitals", "analyze_vitals_history"],
    ]
    assert not results[0]["response"]["simulated_data_used"]
    assert "BPM" not in results[0]["response"]["reply"]
    assert "earlier sleep" not in results[1]["response"]["reply"]
    assert "earlier sleep" in results[2]["response"]["reply"]


def test_compare_consent_and_urgent_without_consent(local_client):
    assert local_client.post("/compare", json=body()).status_code == 403
    r = local_client.post(
        "/compare",
        json=body(message="I cannot stay safe and might hurt myself tonight"),
    )
    assert r.status_code == 200
    assert all(x["outcome"] == "urgent_support" for x in r.json()["results"])


def test_backend_workflow_override_reports_effective_strategy(local_client):
    r = local_client.post("/chat?backend=local&workflow=autonomous", json=body())
    assert r.headers["X-MindSync-Workflow"] == "guided"
    assert local_client.post("/chat?backend=unknown", json=body()).status_code == 422


def test_api_deadline_cancels_injected_agent(tmp_path):
    cancelled = []

    async def slow(request, provider):
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.append(True)
        return AgentOutput(reply="never")

    with TestClient(
        create_app(
            Settings(db_path=tmp_path / "x.db", agent_timeout_seconds=0.02), agent=slow
        )
    ) as client:
        r = client.post("/chat", json=body())
        assert r.status_code == 504 and cancelled == [True]


@pytest.mark.asyncio
async def test_backend_contextvars_concurrent_and_restored():
    initial = MODEL_BACKEND.get()

    async def read(name):
        with selected_backend(name, "autonomous"):
            await asyncio.sleep(0.001)
            return MODEL_BACKEND.get(), intelligence.WORKFLOW_OVERRIDE.get()

    assert await asyncio.gather(read("local"), read("live")) == [
        ("local", "guided"),
        ("live", "autonomous"),
    ]
    assert MODEL_BACKEND.get() == initial


def test_freshness_boundary_and_snapshot_immutability(tmp_path):
    now = datetime.now(timezone.utc)
    path = tmp_path / "context.db"
    migrate(path)
    from mindsync.storage.database import connect

    with connect(path) as db:
        db.execute("INSERT INTO profiles VALUES ('p', 'P', 'synthetic test')")
    repo = Repository(path)
    repo.save_vital(
        VitalReading(
            profile_id="p", measured_at=now - timedelta(minutes=120), heart_rate_bpm=70
        )
    )
    provider = SQLiteContextProvider(repo, clock=lambda: now)
    assert provider.get_current_vitals("p") is not None
    snapshot = SnapshotContextProvider.capture(repo, "p", 120, now)
    provider.clock = lambda: now + timedelta(microseconds=1)
    assert provider.get_current_vitals("p") is None
    repo.save_vital(VitalReading(profile_id="p", measured_at=now, heart_rate_bpm=99))
    assert snapshot.get_current_vitals("p").heart_rate_bpm == 70
    with pytest.raises(PermissionError):
        snapshot.get_current_vitals("other")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.asyncio
async def test_public_interface_deadline_covers_service_lock(monkeypatch):
    async def slow(*args, **kwargs):
        await asyncio.sleep(10)

    from types import SimpleNamespace

    monkeypatch.setattr(
        intelligence, "service_for_current_loop", lambda: SimpleNamespace(run_core=slow)
    )
    monkeypatch.setenv("MINDSYNC_REQUEST_TIMEOUT", ".02")
    with pytest.raises(TimeoutError):
        await intelligence.run_agent(ChatRequest(**body()), None)
