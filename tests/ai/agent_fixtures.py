"""Agent fixtures use plain objects until shared contracts are supplied."""

import json
from types import SimpleNamespace
from langchain_core.messages import AIMessage
from mindsync.ai.agent import AgentService
from mindsync.ai.tools import EvidenceCatalog
from mindsync.rag.schemas import EvidenceChunk
from fake_context_provider import FIXED_NOW


def request(
    *,
    mode="text_only",
    consent=False,
    profile="student_a",
    session="session-one",
    message="I am stressed about exams and sleeping poorly",
):
    return SimpleNamespace(
        session_id=session,
        profile_id=profile,
        message=message,
        mode=mode,
        consent_to_use_vitals=consent,
    )


def call(name, args=None, id="call1"):
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args or {}, "id": id, "type": "tool_call"}],
    )


def final(
    *,
    reply="That sounds difficult. What would you like help with?",
    citations=None,
    context=None,
    exercise=None,
):
    return AIMessage(
        content=json.dumps(
            {
                "reply": reply,
                "citations": citations or [],
                "context_tools": context or [],
                "exercise_id": exercise,
            }
        )
    )


def service(*, lookup=None, **kwargs):
    catalog = EvidenceCatalog()
    if lookup is None:

        def lookup(query, top_k=4):
            p = catalog.passages["nimh-self-care:30a619917550a6bff26b"]
            return [EvidenceChunk(**p.model_dump(), score=0.01, method="hybrid")]

    return AgentService(catalog=catalog, lookup=lookup, now=lambda: FIXED_NOW, **kwargs)
