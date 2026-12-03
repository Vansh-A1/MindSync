# Integrated intelligence layer

The public boundary remains `async run_agent(request: ChatRequest, context_provider: ContextProvider) -> AgentOutput`. All models come from unchanged `mindsync.contracts`; synchronous provider methods and actual Pydantic fake fixtures are supported.

## Workflows

The API defaults to guided LangGraph: gather → compose → finish. Python schedules actual `search_guidance(original_message, top_k=4)`, permitted current/history tools and a requested approved exercise. Live guided responses default to `AGENT_RESPONSE_STYLE=generative`: the model receives the original query, complete retrieved passage text/metadata, permitted context, tool errors, and a common evidence policy plus a distinct A/B/C system instruction. It writes an empathetic acknowledgement, natural guidance paragraphs, and a follow-up question. Each guidance paragraph selects supporting source IDs and exact audit quotes. Python validates identities and support anchors, adds citation markers, and renders selected numerical observations from actual data. It does not paste source quotations as the response body.

`AGENT_RESPONSE_STYLE=extractive` preserves the earlier live sentence-selector implementation. The local deterministic backend always retains extractive selection and remains explicitly labelled no LLM. These styles are part of the live model configuration/session identity. Autonomous mode is unchanged.

The unchanged autonomous graph remains available via `AGENT_WORKFLOW=autonomous` or the API workflow parameter. It binds only permitted schemas, requires structured tool calls, feeds real ToolMessages back and independently rechecks executor permissions. Prior live failures make it experimental.

The local backend uses guided LangGraph plus deterministic selection over the same frozen RAG, visibly labelled **no language model**. Mock is the platform stub. The legacy three-summary agent is separately preserved for historical regression.

## Grounding and limits

Each request registers evidence against canonical source/chunk/text/URL fields. Only selected valid evidence becomes a SourceRef. Invalid identities/bounds fail closed. Conservative lexical relevance screening can withhold semantically useful passages; it is a documented limitation, not retuned retrieval. User and retrieved instructions are untrusted data. Diagnostic/medication and urgent requests receive scope/human-support responses, never sensor reassurance.

Natural generation additionally rejects free-written numerical quantities, physiological assertions, URLs and common unsafe claims. Selected physiological observations are rendered from authorized results; a sleep comparison is available only with fresh, complete history. Missing/stale notices cannot be hidden by omission. Common intervention concepts absent from the selected passages cause that paragraph to be withheld; independently valid paragraphs remain, with an explicit omission notice and diagnostics. Invalid citation identities and unsafe/numerical prose still fail closed. Citation identity, exact support quotes and lexical/concept checks do **not** prove that every paraphrase follows logically from its source. Semantic relevance and helpfulness require review; generative responses have more residual factual risk than verbatim excerpts. The UI labels them as generated, with citations checked, not clinically verified.

One guided format repair is allowed only for the observed provider JSON-validation error. A provider 429 may receive one retry when its numeric `Retry-After` is at most 20 seconds and the existing model deadline leaves room. Missing/long reset times and persistent quotas remain explicit failures. Auth/network failures are not retried; no model or backend is substituted. Diagnostics record each provider attempt/wait, actual tool result, source ID and rejection. ToolEvent preserves its shared fields with permission/simulation details in summary. Hidden reasoning and credentials are not recorded.

Limits: four tool attempts, three autonomous rounds, ten seconds per tool, thirty per model call and a default 45-second whole-request deadline covering rounds/repair. API processing counts toward its deadline; UI allows transport margin. Cancellation discards late results but cannot forcibly terminate synchronous worker threads.

## Context and memory

Profile identity and the seven-day window are fixed by trusted request code. A excludes physiology; B permits current only; C current/history. Both provider and executor require consent. API and agent use the same 120-minute freshness policy, including configured application instances. Exact measurements stay in tool records; displayed floats round to two decimals (missing fraction four), with disclosure.

Checkpoint scopes include session/profile/mode/consent/workflow/model. Each workflow service has a 128-session cap and 30-minute idle expiry. Same-scope requests serialize; providers are request scoped. Old tool results, quotes and physiology are not reused. Guided composition receives the last two user messages, each bounded to 1000 characters with truncation flagged; factual selections still require this request’s evidence. Ambiguous follow-ups may need clarification. Restart clears memory.

`POST /compare` captures one synthetic snapshot and creates fresh scopes for all modes. Each searches the same message; source IDs/fingerprints expose equality. Independent selected evidence may differ. `simulated_data_used` denotes context accessed, not necessarily quoted; diagnostics separate available and selected context and the UI says “accessed”.

Set `AGENT_COMPARISON_DESIGN=query_baseline` for the revised guided comparison:
A receives only its current question (no retrieval, profile, history, or prior messages);
B receives the question, RAG and authorized current readings; C also receives the existing
seven-day historical summary. B/C evidence equality is reported separately, since A deliberately
has no evidence. `matched_evidence` retains the earlier experiment. This is an ablation of
both retrieval and context, so an A/C difference cannot be attributed to physiology alone.

Optional `self_report` input accepts `stress_level` (0–10), `mood` (1–5), and `energy` (1–5).
These are explicitly subjective ratings, gated by consent and excluded from A. The shared
contract is unchanged; the API uses a validated request subclass. No stress score is inferred
from heart rate. C can display current versus historical mean pulse and earlier versus recent
sleep, but differences are descriptive, not matched resting measurements or causal diagnoses.

Gemini uses the existing HTTPX dependency with native JSON-schema generation. Configure the
official `https://generativelanguage.googleapis.com/v1beta` endpoint and a supported model;
credentials are sent only in the authentication header. Thought parts and opaque metadata are
discarded. Gemini autonomous calls fail explicitly instead of pretending to execute tools.
`LLM_TIMEOUT_SECONDS` bounds provider calls; the platform request deadline still applies.

## Integration

The API selects live/local/mock per request using ContextVars, never mutating process environment. Live settings are `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL=https://api.groq.com/openai/v1`, `MOCK_LLM=false`. The native SDK receives the origin internally because it appends the API path. Health checks local readiness without provider calls.

See [verification](VERIFICATION.md) for actual results. Original Phase 3 and all Phase 4 trials remain separate. Human response-quality scores are pending; deterministic checks are not clinical validation.
