# Competition handoff

The integrated local prototype is ready for the documented demonstration.
This is a software/demo readiness statement, not clinical validation or a
guarantee of provider availability or answer helpfulness.

## Release and current runtime

- Branch: `codex/competition-integration`.
- Application release: `2bc97b0` (`fix(demo): verify live comparisons and harden installed restart`).
- Later handoff commits contain only verification artifacts/documentation.
- Wheel: `runtime/release-2bc97b0/mindsync_ai-0.2.0-py3-none-any.whl`.
- Wheel SHA256: `b0d6fdadb7719e080ff4f1983b9b255e044d294ab4b8683b9d1fd9317a3225b7`.
- Installed environment: `runtime/clean-venv`, Python 3.11, CPU torch, pip check passed.
- Running demo home: `/tmp/mindsync-release-2bc97b0`; fictional SQLite records and cached model.
- Dashboard: http://127.0.0.1:8501; API docs: http://127.0.0.1:8000/docs.
- Running backend: live Groq `openai/gpt-oss-20b`, guided; synthetic publisher active.
  The browser's selected backend is explicitly Live Groq. A fresh browser session
  defaults to Local guidance until the presenter selects Live Groq.
- Credentials exist only in the running process environment. Restarting live mode
  requires the documented environment configuration again.

The launcher owns its child processes and stops them on Ctrl+C. Do not delete or
reset a running database. `/tmp` is not durable storage: for future presentations,
follow README setup with a persistent private home. The distribution can rebuild
its corpus/index/database without the source checkout. Initial model download
needs network; subsequent local use can be offline.

## Verified release acceptance

| Requirement | Evidence |
| --- | --- |
| One reproducible installation | Final wheel, pip check, exact bundled resources, installed_final_v3.json |
| Restart and persisted local data | Two complete launcher cycles, check-in retained, ports closed |
| Actual telemetry and storage | Real publisher → HTTP → SQLite → visible current reading |
| Live model and actual tools | Two source-app browser comparisons, installed live comparison, live grounding, 18-case final evaluation |
| A/B/C isolation | 18/18 benchmark permission checks, regression tests, equal candidate fingerprints, no A physiology/B history |
| Urgent access without consent | UI/API/direct-agent checks; no model, tool or unauthorized context on the urgent route |
| Sources and numbers | Canonical current-run source registry, exact excerpts, observed-context rendering, regressions |
| Explicit backends | Live, local deterministic and test mock labels; no silent fallback |
| Desktop/mobile verification | Five rendered surfaces, 1440/390/351-width evidence, independent finish review and documented limits |
| Tests | 331 passing standard checks, 2 standard-suite skips; separate live smoke passes; targeted final checks pass |
| Demo, evidence and limitations | README, DEMO.md, VERIFICATION.md, DESIGN.md, evidence ledger and immutable prior attempts |

## Review and Git

Both original tracks are preserved, including the deliberate two-parent merge
`1819705`, integrated checkpoint `bf86a3d` and package/live checkpoint `ee896d3`.
Shared contracts remain unchanged. RAG has only the documented installed-path
exception, with regression proof; original hybrid and optional advanced behavior
are retained. Autonomous agent remains experimental and available.

No remote push, public deployment, protected merge or force-push was performed.
The branch is locally committed and ready for review against main. The pre-existing
untracked `evaluation/PREPARATION.md` is deliberately outside the commits and
unchanged (SHA256 recorded in release_provenance.json).

Suggested integration description: “Integrates the recovered platform with guided
LangGraph and frozen verified RAG; makes backend/context selection explicit;
enforces consent, isolation and urgent routing; adds an inspectable A/B/C dashboard
and reproducible wheel/launcher. Includes actual Groq evidence and failed trials.”

## Remaining limitations

The activity question has no supporting evidence in the frozen corpus. Constrained
responses can be generic; valid source identity does not prove relevance. Human
quality review is pending. More physiology is not proven better. English phrase
safety is incomplete, profiles are not authentication, notes are local plaintext,
and the service is not ready for public multi-user hosting. Use fictional data.
Provider limits and availability can change. Use the explicitly labelled local
backend as the backup; do not present it as live LLM generation.

No further changes are required for this local prototype handoff. Future work is
human quality review, a separately authorized RAG coverage phase, richer language
safety evaluation, and production authentication/privacy design before deployment.
