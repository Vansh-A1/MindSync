# Integrated application architecture

Streamlit → FastAPI → pre-agent safety route → profile/consent boundary → selected
backend → LangGraph → actual tools → validated excerpts/context → sources and trace.
SQLite and the synthetic publisher supply dashboard history independently of consent
to share readings with the agent. Public request/response contracts are unchanged.

```mermaid
flowchart TD
  UI[Streamlit: five workspaces] --> API[FastAPI]
  PUB[Fictional telemetry publisher] --> API
  API --> DB[(SQLite: readings, sleep, check-ins)]
  API --> SAFETY[Pre-agent urgent routing]
  SAFETY -->|urgent| HUMAN[Fixed human-support response; no model or tools]
  SAFETY -->|ordinary| CONSENT[Trusted profile and consent boundary]
  CONSENT --> SNAP[One comparison snapshot; isolated A/B/C sessions]
  SNAP --> GRAPH[Guided or autonomous LangGraph]
  GRAPH --> RAG[Frozen hybrid RAG: same query in A/B/C]
  GRAPH --> CTX[Permitted current/history tools]
  CTX --> DB
  GRAPH --> EX[Approved optional exercise]
  RAG --> COMPOSE[Live Groq or explicit local selection]
  CTX --> COMPOSE
  EX --> COMPOSE
  COMPOSE --> VALIDATE[Validate selected IDs, exact excerpts and observed values]
  VALIDATE --> UI
```

Urgent routing precedes profile lookup and physiological consent, bypassing model
and tool calls. Ordinary requests bind profile identity and a seven-day window in
a request-scoped provider. ContextVars select backend, workflow and freshness policy
without mutating global environment. A 45-second deadline bounds the whole request.

Guided LangGraph schedules verified RAG and permitted context before constrained
model selection. Autonomous LangGraph retains its experimental structured tool loop.
Local deterministic selection uses the same frozen hybrid RAG. The legacy three-page
agent is preserved separately; it is not presented as the semantic RAG implementation.

Comparison snapshots SQLite context once, then independently executes A/B/C in fresh
scopes. Evidence IDs/fingerprints show whether retrieval stayed identical. Checkpoints
are in-memory only, scoped and bounded. Sources, exact excerpts and observed values
are validated before output. No medical conclusions derive from measurements.

The wheel bundles reviewed knowledge and UI resources. `mindsync setup` materializes
them without overwriting differing files and builds a local index. `mindsync.paths`
resolves checkout/installed roots. The sole frozen-RAG integration exception is that
path import; ranking, models, corpus and labels remain unchanged.

This is a localhost prototype with synthetic data, not authenticated multi-user
hosting. SQLite uses parameterized queries, transactions and owner-only file access.
Mood notes persist locally; chats do not enter the database. Phrase-based English
safety routing is conservative and incomplete, not clinically validated. No automatic
emergency contact occurs. See README.md for retention and reset instructions.
