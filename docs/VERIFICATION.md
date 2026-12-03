# Integration verification and measured results

MindSync now has one integrated local application: Streamlit, FastAPI, SQLite,
synthetic telemetry, shared contracts, LangGraph, verified RAG and live Groq.
Branch: `codex/competition-integration`. The earlier two development tracks and
their commits are preserved. No protected-branch merge, force-push, public
deployment or billing change was made.

## What changed and why

Phase 3's individual tool controls succeeded, but autonomous selection did not
reliably gather and select evidence. Its original 18-case artifact contains six
ordinary answers without sources, nine controlled failures and three urgent
fallbacks. Failures included malformed tool requests, JSON rejection, final
validation, budget exhaustion and provider errors. Forcing the first tool was not
a reliable repair. The original autonomous graph remains available and unchanged.

The separate guided StateGraph gathers actual frozen RAG evidence, permitted
current/history context and requested approved exercises before generation. Python
supplies only observed source IDs and valid excerpt ranges. The model selects a
strict structured draft; the renderer supplies exact source excerpts and validated
numbers. One bounded JSON-format repair is allowed. Invalid IDs, unsupported
context, provider errors and exhausted deadlines remain failures. No live request
silently switches to deterministic responses.

Qwen guided experiments still produced schema rejection and frequently declined
available relevant excerpts. GPT-OSS-20B was therefore tested as a specific
compatibility alternative. It performed reliably with this **guided constrained
schema**, which does not contradict the earlier poor autonomous GPT-OSS results.
Model configuration is environment-only; the adapter validates the Groq endpoint.
The recommended demo configuration is `openai/gpt-oss-20b`, temperature 0,
reasoning effort low, hidden reasoning, 30-second provider timeout, guided mode.

Other integration fixes include one 120-minute freshness policy, request-scoped
providers, consent before physiological access, urgent routing before consent,
bounded session memory, actual context snapshots for comparison, nullable and UTC
telemetry validation, mixed-precision timestamp chart parsing, explicit backend
labels, safe local packaging and immediate launcher restart. The local selector v2
prefers query-relevant excerpts rather than generic first sentences; this changes
only response selection, not retrieval.

## Live experiment results

Each full run uses the unchanged six scenarios × three modes, the same synthetic
snapshot per scenario, fresh scopes, original hybrid RAG and low temperature.
Trials are sequential, not randomized. They are small engineering checks, not
statistically reliable model rankings or clinical evidence. Unsuccessful trials
remain in the repository; none were overwritten.

| Run | Cases | Grounded selections | Ordinary without selected evidence | Controlled failures | Urgent routes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 3 autonomous Qwen, historical | 18 | 0 | 6 | 9 | 3 |
| Guided Qwen v1 | 18 | 3 | 1 | 11 | 3 |
| Guided Qwen v2 | 18 | 5 | 5 | 5 | 3 |
| Guided Qwen v3 | 18 | 5 | 8 | 2 | 3 |
| Guided GPT-OSS-20B pilot: exam/grounding only | 6 | 6 | 0 | 0 | 0 |
| Guided GPT-OSS-20B full | 18 | 12 | 3 | 0 | 3 |
| Guided GPT-OSS-20B final repeat | 18 | 12 | 3 | 0 | 3 |

Final repeat: **18/18 permission checks; 12/12 eligible source-identity checks;
33/33 successful tool operations; 15 actual RAG calls; identical retrieved evidence
for all five ordinary A/B/C groups.** Urgent routing bypasses retrieval and model
calls. All three modes had 4/6 grounded selections, 1/6 no-evidence outcomes and
1/6 urgent routes. This equality is not evidence that their answer quality is equal.

For the 15 nonurgent final responses, mean latency was **994.56 ms**, P95
**2,210.43 ms**. One request took 4.96 seconds. Separate cold RAG warm-up took
**2,137.50 ms**. The first full OSS run measured mean 721.65 ms/P95 993.12 ms.
The 55-second pacing between benchmark requests is excluded from latency. Do not
use fast local urgent responses to advertise LLM latency.

The three remaining no-evidence cases concern pulse after physical activity.
Frozen retrieval returned no supporting evidence; the system abstained instead of
turning general guidance into a medical explanation. Qwen's unselected excerpts
and some generic excerpts selected by live OSS illustrate that identity validation
and keyword overlap do not establish semantic relevance. Human rubric scores are
explicitly **pending**, including helpfulness, empathy and contextual benefit.

Artifacts: `evaluation/phase3_live_results/public_live_qwen/`, each
`evaluation/phase4_results/live_*/`, and
`evaluation/integration/live_oss20_final/`. They contain actual responses, source
metadata, tool traces, model/configuration, latencies, failures and code/dataset
hashes. The final repeat's AI code is commit `ee896d3`; later changes are launcher,
dashboard, packaging and documentation only.

## RAG and contracts preservation

Original hybrid remains default; advanced retrieval remains opt-in. Baseline
Recall@3 53.3%, Recall@5 64.2%, Precision@3 44.4%, MRR 0.729 are the preserved
retrieval benchmark, not new agent quality scores. Corpus: 40 passages from seven
indexed documents; eight registry entries include one excluded document.

107/108 protected RAG files exactly match frozen commit
`39259ec99f9752b250b1d768011afc9f7fb19495`. The sole documented exception changes
two repository-relative path assignments in `rag/ingest.py` to an installed-aware
path import: the original wheel could not locate its corpus outside the checkout.
No retrieval algorithm, corpus, model, threshold, benchmark label or old result
changed. The regression reconstructs the original file and checks its frozen hash.
See `evaluation/integration/rag_path_exception.json` and the original failure
`evaluation/phase4_results/packaging_before.json`.

`src/mindsync/contracts.py` remains byte-identical to the shared foundation.
`await run_agent(request, context_provider) -> AgentOutput` and
`search_guidance(query, top_k=4) -> list[EvidenceChunk]` remain compatible.
No replacement shared contracts were invented.

## Tests and application rehearsal

Latest isolated suite (`evaluation/integration/checkpoint_v5`): **331 passed,
0 failed, 2 skipped**: 121 frozen RAG tests in one process, then 210 application
tests in another. Skips are the missing-contract negative test now that contracts
exist and the opt-in live-provider test. The separately recorded real-provider
evaluations and browser runs supply live evidence; ordinary pytest remains API-free.
The existing autonomous real-provider tool smoke test was subsequently run on its
own with explicit opt-in and the same Groq model: **1 passed in 3.49 seconds**
(`evaluation/integration/live_autonomous_smoke.xml`). This single control does
not erase the historical autonomous benchmark failures.

Coverage includes shared contracts, graph routing, permissions, consent changes,
profile/session isolation, missing/stale/null context, source/quote validity,
provider/timeouts, hostile inputs, safety routing, DB statistics/migrations,
publisher/telemetry, Streamlit interactions, wheel resources and launcher lifecycle.
Both verified environments passed `pip check`; local Python 3.11 is tested.
Remote CI and Python 3.13 are not claimed as locally verified.

The clean wheel runs from `/tmp` without source imports. Installed rehearsal v1
found a TIME_WAIT port-probe defect after the first successful start; it is
preserved as a failed attempt. The fix matches server socket-reuse semantics while
still rejecting active listeners. Rehearsal v2 passed two complete starts/stops,
real publisher updates, persisted check-ins, two grounded local A/B/C comparisons,
source validation, consent/urgent routes and installed Streamlit AppTest against
the actual HTTP API. Those local outputs explicitly state “no language model”.
The final committed release (`2bc97b0`) was built, installed and rehearsed again:
`installed_final_v3.json` passes all seven checks and both shutdown cycles.
`release_package.json` records wheel/sdist hashes, dependency validation and all
17 bundled resources matching source bytes. The installed release then completed
an additional actual browser live A/B/C comparison: three grounded selections,
matching evidence, A/B/C latency 633/1189/719 ms. Its DOM record and screenshot are
saved separately; this is additional integration evidence, not added benchmark cases.

Real browser runs used Streamlit → FastAPI → SQLite → LangGraph → Groq. Two
consecutive exam A/B/C comparisons returned six grounded selections, matching RAG
fingerprints and fresh run IDs. First request latencies A/B/C: 635/2762/1683 ms;
second: 1115/738/771 ms. Actual browser DOM records, including the expanded
comparison data, are in `evaluation/integration/browser_live/`. These are synthetic
demo records, not private user conversations.
Live Companion additionally executed verified retrieval plus the approved grounding
exercise (1,632 ms). Student C's live missing-data request (916 ms) explicitly
withheld a trend from stale/incomplete history and acknowledged no current reading.
The urgent browser request worked with physiological consent off: zero sources,
zero tools, local human-support response. These records are in the same directory.

## Visual verification

All five surfaces were inspected in the real browser. Desktop 1440×1000 and mobile
390×844 captures, plus a narrower 351-pixel check, are in `.impeccable/review/`.
The independent Impeccable reviewer found caption contrast as the single material
visual fix; it was corrected and cleared in the bounded verdict pass. Measured
caption contrast is 6.272:1 on the canvas and 5.811:1 in the sidebar, with opaque
ancestors. Detector output is empty. This is not a blanket accessibility
certification; the review's missing approved-comp/quality-bar limitations remain
documented. Source-derived design rules are in `DESIGN.md`.
A keyboard check also found and fixed the native disclosure summary's absent
focus outline. The recorded post-fix DOM shows `focus-visible=true`, a solid
3px teal outline and 3px offset. This is a focused check, not a full assistive-
technology audit.

## Limits and integration handoff

Guided composition is deliberately extractive and can be repetitive or generic.
Bounded prior user turns support continuity, but prior evidence/physiology is not
reused; ambiguous follow-ups can require clarification. The lexical relevance
guard can reject semantic matches or admit generic text. No claim of clinical
validation, comprehensive crisis detection, causal inference or diagnosis is made.

English phrase-based urgent routing can miss paraphrases/languages and can
conservatively flag quotations or negations. Profiles are not authentication.
SQLite notes are plaintext owner-only local records; keep them fictional. Provider
availability/quotas may change; no free-tier or uptime guarantee is made. Warm
retrieval is CPU-capable; model cache is required for offline use.

Use the README launch commands and `docs/DEMO.md`. API callers use the actual
`ChatRequest`, explicit `backend=live|local|mock`, and
`workflow=guided|autonomous`; direct agent integrations set `AGENT_WORKFLOW` and
LLM environment in the calling process. Do not pass model-selected profile IDs.
Use `/compare` for one snapshot and isolated modes. `/health` reports readiness,
not proven provider functionality. No public deployment or authentication layer
is included. The integration branch is ready for review; main is untouched.

The command/environment/timestamp/exit-status ledger is
`evaluation/integration/evidence_ledger.json`. Exact final package and runtime
handoff are documented in `docs/HANDOFF.md`.
