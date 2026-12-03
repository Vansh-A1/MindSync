# MindSync Phase 2 — LangGraph agent implementation report

Date: 16 November 2026. Branch: `codex/agent-langgraph`.

The standalone intelligence core is implemented and executes real Python tools.
Public shared-contract integration and live-provider capability are **not yet
verified**: Developer 1's contract file and live model credentials/configuration
are absent. No substitute contracts or fabricated live/human results were used.

## Frozen baseline and ownership

Frozen RAG commit: `39259ec99f9752b250b1d768011afc9f7fb19495`,
`docs(rag): report mixed validation results and preserve the stable default`.
The agent branch starts directly from that commit. The existing untracked
`evaluation/PREPARATION.md` was preserved and excluded from commits.

The SHA-256 manifest in `agent_results/frozen_rag_manifest.json` covers 108 frozen
RAG source, knowledge and evaluation files. All match. The original hybrid
retriever remains the default; optional advanced retrieval is unchanged. No
RAG metrics were rerun, retuned or overwritten in Phase 2. No platform, storage,
simulator, frontend, shared contract/configuration or shared dependency file was
created or edited.

## Delivered implementation

| Component | Implementation |
| --- | --- |
| Public boundary | `src/mindsync/ai/agent.py`: exact async `run_agent(request, context_provider)` signature, actual shared Pydantic adapter, explicit missing-contract error |
| Graph | `graph.py`, `state.py`: `StateGraph`, `add_messages`, runtime dependencies, conditional tool routing, real `ToolMessage` feedback |
| Provider | `model.py`: native ChatGroq structured tool binding, validated environment configuration, sanitized errors, explicit deterministic mock |
| Tools | `tools.py`: frozen RAG wrapper with full passages, current readings, seven-day provider summary and approved exercise wrapper |
| Instructions | `prompts.py`: common A/B/C instructions, evidence-only factual output selection, ordinary-agent defensive fallbacks |
| Activities | `src/mindsync/activities/exercises.py`: WHO grounding, WHO mindful attention/unhooking, NHS worry reflection |
| Independent fixtures | `tests/ai/fake_context_provider.py`: deterministic fictional A/B/C profiles; no database or simulator |
| Evaluation | `evaluation/agent_cases.json`, `evaluate_agent.py`: six scenarios × three modes, isolated runs, raw responses/traces/configuration, explicit pending human rubric |
| Demonstration | `python -m mindsync.ai.agent`: profile, message, mode, consent, session and explicit mock/standalone flags |

The graph allows four tool attempts and three execution rounds. Permissions are
checked both when binding tool schemas and at execution; invalid/denied attempts
consume budget. Tool arguments cannot select a profile. Context values are
validated, timestamped and labelled simulated/stale/missing without diagnosing or
recreating Developer 1's statistics engine. Tool/provider failures produce visible
limitations rather than invented values.

Citation validation requires exact current-request chunk/source identity,
canonical URL/metadata and an exact excerpt. The finalizer renders selected
verified excerpts and validated context itself. A lexical screen checks the
selected excerpt, rather than assuming that a relevant document makes every
sentence relevant. Approved exercise steps are rendered only after that tool runs.

RAM checkpoints are isolated by session/profile/mode/consent/model configuration.
Prior tool results and citation ledgers are cleared each turn; only bounded
conversation text is carried forward. Providers are request-scoped. Same-session
turns serialize. Idle retention is bounded, explicit forgetting is available, and
remote LangSmith tracing is disabled.

## Actual verification

| Run | Passed | Failed | Skipped | Time |
| --- | ---: | ---: | ---: | ---: |
| Combined standard fast suite | 194 | 0 | 8 | 1.09 s |
| Agent suite with real cached RAG | 79 | 0 | 2 | 2.57 s |
| Frozen RAG suite in its own process | 121 | 0 | 0 | 3.16 s |

The two remaining integration skips are the absent actual shared contracts and
the explicit live-provider API smoke test. Standard fast tests also skip six
model/index integration tests. Fast tests use no paid API or model downloads.
The model-backed tests and demonstrations used the existing cached MiniLM/index
with `HF_HUB_OFFLINE=1`.

The final agent and frozen-RAG runs cover 200 distinct passing tests with two
integration skips. The standard fast run overlaps those tests; these counts must
not be added together as separate tests. JUnit outputs are stored under
`evaluation/agent_results/`. Ruff checks on new implementation/test files and
`pip check` passed. No broken environment requirements were reported.

Failures encountered and preserved:

1. Initial mixed opt-in run: 188 passed, one failed, two skipped. A frozen RAG test
   asserts that `langgraph` is absent from the entire interpreter. Collecting the
   new agent tests imports LangGraph and invalidates that old process assumption.
   The unchanged RAG suite passes in its own process; the normal combined fast
   suite also passes. `combined_opt_in_initial.xml` preserves the failure. Do not
   enable the frozen RAG model opt-in flag in the combined agent/RAG process.
2. An intermediate fast run: 192 passed, one failed, eight skipped. A new privacy
   test searched the string representation of whole messages for `94`, which
   could occur in a random message UUID. The test now checks actual message
   content and the session-key separation. `fast_initial_flaky_assertion.xml`
   preserves that diagnostic. No cross-profile data leak was found.
3. Reviewing raw mock responses exposed an unrelated opening sentence being
   accepted because its larger passage matched the query. The finalizer now
   checks excerpt overlap directly, with a regression test. This intentionally
   reduces selected evidence when the mock's quote selection is inadequate.

## Agent evaluation results

The saved run uses the deterministic mock model, the real original hybrid RAG,
and real Python context/exercise functions. It is a wiring/enforcement evaluation,
not a measurement of real LLM intelligence or clinically validated behavior.

- 18 runs: exam stress/reduced sleep, activity-associated pulse, distress despite
  ordinary readings, missing/stale data, grounding choice and urgent human support;
  each evaluated in A/B/C with the same base message.
- 28 actual tool events, all successful. Tool selection matched the fixture's
  intended tools in all 18 runs; mode permissions, profile isolation and checked
  context values passed in all 18.
- The three urgent runs execute no tools. This validates only the ordinary
  agent's defensive fallback; Developer 1's safety-gate integration is pending.
- 12 source references across six responses pass identity/current-request checks.
  Citation validity is `null` when no sources are selected, rather than awarding
  empty citations an automatic success score.
- Nine ordinary responses withhold selected guidance because the mock takes
  opening sentences that fail the excerpt-relevance screen: all A/B/C variants
  of exam-sleep, after-activity and distress-ordinary-readings. They acknowledge
  the evidence limitation. This does **not** establish that the RAG corpus lacks
  relevant information; it exposes the deterministic mock's selection limitation.
- Human relevance, groundedness, contextual usefulness and tone scores are all
  pending, with a rubric. No gain from adding physiological context is claimed.

Warm total response latency averaged **15.16 ms**, with nearest-rank P95
**26.92 ms** across the 18 runs. The cached RAG warm-up took **1,974.21 ms** before
those runs. These timings include the deterministic mock and local graph/tools;
there is no LLM network generation. They are not predictions of live latency.
The small sample, warm cache and machine dependence limit comparisons.

See `agent_results/agent_evaluation.json` for responses, source IDs, traces,
per-mode checks, model configuration and raw timing; the adjacent Markdown file
summarizes each run. The fixture dataset checksum is
`b3ae965048fcf1779c93e8559d514803e7adcf6045856a1c1b9f96f16c571a6d`.

## Demonstrations

Saved CLI outputs:

- `agent_results/demo_full_context.json`: structured calls execute
  `search_guidance`, `get_current_vitals`, and `analyze_vitals_history`; the model
  receives results and the finalizer displays A's 94 BPM and 7.2 → 4.8 hour
  fictional sleep context without diagnosis. It visibly identifies mock use and
  the standalone contract limitation; unsupported selected evidence is withheld.
- `agent_results/demo_grounding.json`: text-only structured calls execute RAG and
  the approved exercise tool; the finalizer offers source-grounded optional steps.

The full demo and test commands are in `src/mindsync/ai/README.md`.

## Integration and remaining limitations

1. **Shared contracts are missing.** The local checkout and fetched `origin/main`
   and `origin/codex/dev1-platform` contain no `src/mindsync/contracts.py`; the
   remote foundation branches are at `67331e1`. The actual public adapter is
   implemented but cannot be claimed to work against absent models. Exact
   expected fields, status values and provider methods are documented in
   `docs/dependency-requests.md`. After A supplies them, run the contract test and
   normal CLI/evaluation path without `--standalone`. Reconcile actual enum and
   nullable-field details only in owned adapters.
2. **Live structured tool calling is unverified.** The installed Groq adapter
   is implemented with explicit missing-key/model, authentication, schema,
   timeout, network and rate-limit handling. No API key/model configuration was
   present; no live API call was made. Configure the environment locally and run
   the opt-in smoke test. Free quota/account availability was not assumed.
3. **Groundedness has limits.** Exact identity/quotation and lexical overlap do
   not prove semantic entailment, completeness or clinical appropriateness.
   Paraphrases can be rejected by the screen; incidental lexical matches can
   pass. Free-form acknowledgement screening is heuristic, not a clinical
   classifier. The conservative quote-based response can be less natural than
   fluent synthesis. Human review and live evaluation remain necessary.
4. **Safety integration is pending.** The narrow defensive fallback is not a
   substitute for Developer 1's safety gate and is not clinically validated. No
   contacts or emergency actions are performed autonomously.
5. **Prototype operational limits:** RAM-only memory, lazy expiry, repository
   fixture dependency for the demo, and soft cancellation of already running
   synchronous worker calls. Late tool results are discarded. Packaging/shared
   configuration remain Developer 1's responsibility.

## Git handoff

The implementation is on `codex/agent-langgraph`, based on frozen RAG `39259ec`.
Owned changes are limited to `src/mindsync/ai/`, `src/mindsync/activities/`, the new
agent tests/fixtures, new agent evaluation files/results and the appended
`docs/dependency-requests.md` handoff. All old RAG files and artifacts remain
unchanged. The pre-existing untracked `evaluation/PREPARATION.md` remains local.
No remote push, merge or shared dependency-file update was performed. The final
chat handoff records the agent commit ID after the report is committed.
