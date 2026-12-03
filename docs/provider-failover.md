# Live provider failover

The guided workflow supports Groq as primary and Gemini as secondary. Both
receive the same request-scoped, permission-filtered prompt and JSON schema.
RAG, source validation, numerical checks, consent and session isolation are
unchanged. No local/mock response is silently substituted.

Set these environment variables before starting the app; enter the two keys
locally using a password prompt or your secret manager. Never commit them.

```text
MOCK_LLM=false
AGENT_WORKFLOW=guided
AGENT_RESPONSE_STYLE=generative
LLM_MODEL=openai/gpt-oss-20b
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=<Groq key>
LLM_TIMEOUT_SECONDS=60
LLM_FAILOVER_ENABLED=true
FALLBACK_LLM_MODEL=gemini-3-flash-preview
FALLBACK_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta
FALLBACK_LLM_API_KEY=<Gemini key>
```

Set `LLM_FAILOVER_ENABLED=false` to return to single-provider operation. The
autonomous workflow retains its existing primary-provider behavior; Gemini
failover is supported only for guided generation.

Each generation makes at most one attempt per provider within a shared timeout.
Primary generation gets up to half that deadline; fallback gets the remaining
time. Quota, timeout, network, overload and server failures permit switching.
Authentication, content blocks, schema errors and answer validation failures do
not switch providers or weaken validation. Existing bounded structured-output
repair remains separate from failover; it may make another generation attempt.

An exhausted provider gets a process-local cooldown using its returned retry
delay, or 60 seconds if no quota delay was provided. This default is **not** an
estimate of the quota reset time; a daily quota may still be unavailable after
the cooldown. Transient availability failures default to a ten-second cooldown.
No immediate retry storm occurs when both providers are unavailable. Cooldowns
are keyed by provider, model and a hash of credentials and contain no chat data.

The comparison record now includes `served_by` (the provider that returned the
candidate answer), `model_configuration`, and `generation_attempts`. A returned
candidate can still fail validation: always inspect `outcome`. The dashboard
labels generation providers and warns when A/B/C used different models. Such a
run demonstrates availability, **not** a controlled comparison of context alone.

The local deterministic backend is still explicitly labelled **no language
model**. It is not an offline generative model. A local model can avoid hosted
API quotas, but requires its own runtime, downloaded weights and quality checks.
No local LLM was downloaded as part of this failover change.

Offline checks:

```bash
python -m pytest tests/ai/test_provider_failover.py tests/ai/test_gemini_comparison.py -q
python scripts/test_all.py --real-rag --report-dir runtime/failover-regression
```

Provider references: [Groq quota headers and 429](https://console.groq.com/docs/rate-limits),
[Gemini project quotas](https://ai.google.dev/gemini-api/docs/rate-limits).
