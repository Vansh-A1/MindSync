> Current integration status (17 November 2026): the user authorized full-stack takeover.
> Runtime/dev dependencies are now reconciled and pinned in shared installation files.
> Python 3.11 clean wheel installation and pip check passed. Shared contracts remain
> unchanged. API and agent freshness are both 120 minutes; whole-request deadline is
> 45 seconds. Earlier ownership/blocker notes below are historical, not current instructions.
> See README.md, docs/agent.md and docs/VERIFICATION.md for current operation.

# Developer 2 dependency requests and setup status

Prepared 16 November 2026; updated after the standalone RAG implementation. These are exact candidate pins installed in an isolated Python 3.11.18 environment. Developer A owns `requirements.txt`, `pyproject.toml`, shared configuration and `.env.example`; none was created or changed. Reconcile these pins with A's foundation before merging. Environment compatibility is not platform integration validation.

## Requested packages

| Package | Verified local version | Purpose |
| --- | --- | --- |
| `pydantic` | `2.14.3` | Shared v2 models; A must reconcile the shared pin |
| `langgraph` | `1.2.22` | StateGraph, ToolNode and in-memory checkpoint workflow |
| `langchain-core` | `1.8.1` | Typed model messages and tool interfaces |
| `langchain-groq` | `1.2.0` | Free-tier Groq API adapter; provisional provider target |
| `sentence-transformers` | `6.3.0` | Local MiniLM sentence embeddings |
| `torch` | `2.10.0+cpu` | CPU inference; Linux CPU wheel |
| `numpy` | `2.3.5` | Vector scoring and local index arrays |
| `rank-bm25` | `0.2.2` | Keyword retrieval |
| `httpx` | `0.28.1` | Controlled ingestion HTTP client |
| `beautifulsoup4` | `4.15.0` | Official HTML article extraction |
| `pypdf` | `7.1.0` | WHO PDF text extraction |
| `pytest` | `9.2.0` | Offline intelligence-layer tests |
| `pytest-asyncio` | `1.5.0` | Async graph/provider tests |

NumPy was explicitly resolved for Python 3.11; the latest PyPI release observed during preparation required Python 3.12. CPU Torch avoids unnecessary CUDA packages. Other operating systems need a suitable Torch distribution rather than blindly copying the Linux `+cpu` pin. No FAISS, Chroma, hosted vector database, pandas or full `langchain` package is requested for this small corpus.

References: [LangGraph package](https://pypi.org/project/langgraph/), [Sentence Transformers package](https://pypi.org/project/sentence-transformers/), [BM25 package](https://pypi.org/project/rank-bm25/), [pytest-asyncio package](https://pypi.org/project/pytest-asyncio/), [ChatGroq integration](https://docs.langchain.com/oss/python/integrations/chat/groq), [PyTorch installation](https://pytorch.org/get-started/previous-versions/). Exact versions were checked through PyPI metadata and installed using the Python 3.11 resolver.

## Local environment

Environment: `runtime/dev2-venv`. Activate from the repository root:

```bash
source runtime/dev2-venv/bin/activate
python --version
python -m pip check
```

Installation logs, the dependency-resolution report, verification record and local freeze are in `runtime/dev2-setup/`. These are generated artifacts, not shared dependency files. `runtime/` is locally excluded via `.git/info/exclude` until A supplies the repository's `.gitignore`.

To reproduce this Linux CPU environment after creating a Python 3.11 virtual environment:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
python -m pip install 'pydantic==2.14.3' 'langgraph==1.2.22' 'langchain-core==1.8.1' 'langchain-groq==1.2.0' 'sentence-transformers==6.3.0' 'torch==2.10.0+cpu' 'numpy==2.3.5' 'rank-bm25==0.2.2' 'httpx==0.28.1' 'beautifulsoup4==4.15.0' 'pypdf==7.1.0' 'pytest==9.2.0' 'pytest-asyncio==1.5.0'
python -m pip check
```

## Free model API configuration request

User requirement: a free model API for live operation. Proposed initial target: Groq Free tier with `openai/gpt-oss-20b`. It appears in Groq's [free limits](https://console.groq.com/docs/rate-limits) and [structured tool support table](https://console.groq.com/docs/tool-use/overview). Free access is quota limited and account eligibility has not been verified. No API requests, account changes or purchases were made.

Request these settings in A's shared configuration:

| Setting | Intended use |
| --- | --- |
| `LLM_API_KEY` | Secret from the local environment; explicitly pass to ChatGroq |
| `LLM_MODEL` | `openai/gpt-oss-20b` for the proposed initial live configuration |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` for the proposed target |
| `MOCK_LLM` | True for offline automated tests; false only for deliberately configured live runs |

Use one configuration for all three comparison modes. A missing key, unavailable model or exhausted quota must produce an explicit configuration/provider error, never a hidden paid fallback. Before live use, verify the account is on the Free tier and perform a synthetic structured tool round trip. Offline tool-schema binding does not prove live model capability.

Do not enable remote chat tracing. Proposed ingestion/model settings (exact shared names to agree with A): knowledge directory `data/knowledge`, index directory `runtime/rag_index`, model/cache directory `runtime/huggingface`, pinned embedding model revision, bounded provider/tool timeouts and four tool executions per request. Keep application configuration centralized once A's `config.py` exists.

## Preparation verification (before RAG implementation)

- Python 3.11.18 virtual environment: created.
- All listed packages: installed.
- `pip check`: passed, no broken requirements.
- Imports of StateGraph, ToolNode, add_messages, InMemorySaver, model/embedding/ingestion/test libraries: passed.
- CPU-only Torch and NumPy/BM25 sample scoring: passed.
- ChatGroq construction and tool-schema binding using a placeholder key, without a network invocation: passed.
- MiniLM download and actual local encoding: passed on CPU; two neutral inputs produced finite, normalized embeddings with shape `(2, 384)`. Pinned model revision: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Safetensors used; remote code disabled. Cache: `runtime/huggingface`. No knowledge index was built.
- Application tests and live LLM calls: zero; no application has been built.
- Repository setup: `origin` is `https://github.com/Vansh-A1/MindSync.git`; this checkout tracks `origin/feat/langgraph-rag-eval`. Developer 1 uses `codex/dev1-platform`. Both branches start at the common documentation-only setup commit.
- Shared contract and platform integration: pending Developer A's foundation; the repository is connected but contracts/configuration do not exist yet.

The local, uncommitted `evaluation/PREPARATION.md` records the historical preparation plan, ownership boundaries and outstanding integration inputs.

## Standalone RAG implementation — 16 November 2026

The new RAG-only brief supersedes the preparation-only status above. The module is
implemented under `src/mindsync/rag/` and tested without application contracts,
LangGraph, a database, a web server or an LLM API. See its
[usage guide](../src/mindsync/rag/README.md) for exact commands and limitations.

Required RAG runtime subset: `pydantic`, `sentence-transformers`, `torch`, `numpy`,
`rank-bm25`, `httpx`, `beautifulsoup4`; `pypdf` is needed for PDF ingestion. `pytest`
is the test dependency. LangGraph, langchain-core, langchain-groq and pytest-asyncio
remain future agent dependencies and are not imported by RAG.

The current Python 3.11 environment passes 79 deterministic offline tests and
three opt-in tests using actual cached MiniLM embeddings. It contains a local
index of 40 passages from WHO, NHS and NIMH. All three retrieval approaches have
saved evaluation results; no paid API or live LLM call was used.

Developer 1 integration requests:

- Add/reconcile the RAG subset above in shared dependencies and establish Python
  packaging for `src/mindsync` (currently callers set `PYTHONPATH="$PWD/src"`).
- Add `runtime/`, `__pycache__/`, `.pytest_cache/` and Python bytecode to the shared
  `.gitignore`. This checkout uses local excludes; generated index/model folders
  also write their own ignore file, so no weights or indexes enter commits.
- Provide the frozen `SourceRef` and shared configuration. No duplicate SourceRef
  was defined. Map evidence to the real contract only after it is available.
- Centralize knowledge/index/cache paths and device selection in the eventual
  shared configuration. Current defaults are `data/knowledge`, `runtime/rag_index`,
  `runtime/huggingface`, and `auto` device (CPU unless CUDA is available).
- If retaining pytest-asyncio, set `asyncio_default_fixture_loop_scope="function"`
  in the shared test configuration to remove its warning; RAG tests are synchronous.

The prior `evaluation/PREPARATION.md` remains an unchanged local historical note
and is intentionally excluded from the implementation commits.

## Advanced RAG optimization — 16 November 2026

No additional Python packages or shared dependency-file changes were needed.
The existing `sentence-transformers==6.3.0` provides both SentenceTransformer and
CrossEncoder. `torch==2.10.0+cpu` runs all measured experiments locally. BGE is an
optional benchmark model, not a required production dependency.

Additional public cached weights (safetensors only; remote code disabled):

- `cross-encoder/ms-marco-MiniLM-L6-v2`, revision
  `233902d25c440f23af6f7d6e94d2946bac0bee0a`, Apache-2.0 model licence.
- `BAAI/bge-small-en-v1.5`, revision
  `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, MIT model licence.

The optional environment settings currently live inside the owned RAG module:
`RAG_RERANK_ENABLED` (false by default), `RAG_RERANK_MODEL`,
`RAG_RERANK_CANDIDATES` (20), `RAG_RERANK_MIN_SCORE` (development-calibrated −9).
Developer 1 can later centralize them in the shared configuration. `top_k=4`
continues to be a function argument; no competing shared config/contract was added.
Changing models/corpus/pool settings requires recalibration. Model downloads are
an explicit setup operation, never a user-query side effect. No credentials or
paid service are required. Retain the original retriever as the default because
validation showed recall regressions on the original questions.

References: [CrossEncoder API](https://www.sbert.net/docs/package_reference/cross_encoder/model.html),
[MiniLM reranker model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2),
[BGE model card and query format](https://huggingface.co/BAAI/bge-small-en-v1.5).

## Phase 2 LangGraph agent — 16 November 2026

The agent now uses the already installed `langgraph==1.2.22`,
`langchain-core==1.8.1`, `langchain-groq==1.2.0`, `pydantic==2.14.3`, and
`pytest-asyncio==1.5.0`. Add/reconcile these in Developer 1's shared dependencies.
It also directly imports `langsmith==0.14.17` (already installed transitively) to
explicitly disable remote tracing around agent execution. No shared dependency,
configuration, environment-example or packaging file was modified.

Development formatting used `ruff==0.14.6` in ignored `runtime/dev2-tools/`;
Ruff is not an agent runtime requirement. No new model weights or paid services
were needed. The RAG API/default/advanced settings and results remain frozen at
`39259ec`. See the [agent usage guide](../src/mindsync/ai/README.md).

### Blocking shared contract handoff

`src/mindsync/contracts.py` is absent locally and from the fetched `origin/main`
and `origin/codex/dev1-platform` foundation. Both remote branches still point to
`67331e1`. Supply the actual frozen definitions before public integration:

- `Mode` with `text_only`, `current_vitals`, `full_context` values.
- `ChatRequest`: `session_id`, `profile_id`, `message`, `mode`,
  `consent_to_use_vitals`.
- `VitalReading`: `profile_id`, timezone-aware `measured_at`, nullable
  `heart_rate_bpm`, `spo2_percent`, `respiratory_rate_per_min`, `activity_level`,
  and boolean `simulated`.
- `HistorySummary`: `profile_id`, `window_days`, `sample_count`,
  `mean_heart_rate_bpm`, `earlier_sleep_avg_hours`, `recent_sleep_avg_hours`,
  `missing_fraction`, `data_stale`, `simulated`.
- `SourceRef`: `source_id`, `chunk_id`, `publisher`, `title`, `url`, `section`.
- `ToolEvent`: `name`, `status`, `summary`; the adapter currently emits `ok` or
  `error`. Permission/simulation flags stay in the summary if the actual model
  does not include structured fields for them.
- `AgentOutput`: `reply`, `sources`, `tool_trace`, `simulated_data_used`.
- `ContextProvider` methods `get_current_vitals(profile_id)` and
  `get_history_summary(profile_id, days=7)` returning the actual shared models
  (or `None` for missing context, subject to the agreed contract).

This is an interface handoff list from the requested specification, **not** a new
contract definition. The public adapter imports the real models; missing contracts
raise an explicit error. The independent core uses plain test fixture values and
never advertises those as `ChatRequest`/`AgentOutput`. The actual-contract test
currently skips and must be run after the file arrives. Confirm any enum/value,
nullability or status differences in the agent adapter without editing A's model.

Next joint checks: public `run_agent()` with A's provider, all A/B/C permissions,
stale/missing typed values, and unexpected urgent content through A's pre-agent
safety gate. Live Groq structured-tool calling still needs local credentials and
an explicit smoke run; no key was requested in chat or stored in the repository.

## Phase 3 integration update — 16 November 2026

The shared-contract blocker above is resolved. Developer 1's published foundation
`126c0148dc0e7a03462db9648754ae74e4ec9f38` was merged unchanged into the agent branch
in `08c3a83`. `contracts.py`, `config.py`, shared dependencies and packaging files
remain byte-identical to that upstream commit. No replacement contracts exist.

Agent adapters now accept the shared numeric zero-to-one activity level and the
shared request length limits. The deterministic fake provider implements the
published synchronous method signatures and returns the actual Pydantic models.
The runtime still supports async providers as an extension. `ToolEvent` permission
and simulation details are included in its existing summary field.

No additional dependencies were needed. The LangGraph/Groq/RAG packages requested
above still need Developer 1's coordination into shared installation dependencies;
the newly merged requirements file alone does not install the intelligence layer.
Use the already verified development environment or reconcile the listed versions.

Live Groq verification now runs against the actual public adapter. Configuration
remains `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL`, and `MOCK_LLM`. The native Groq
SDK receives the origin URL because it appends `/openai/v1` itself. Model IDs and
measured successes/failures are in the [Phase 3 live report](../evaluation/phase3_live_results/integration_report.md).
No credentials are stored. Provider failures never select a mock or a different
model automatically. The original hybrid retriever and advanced opt-in remain
unchanged.

Joint platform checks remain: Developer 1's actual request-scoped provider,
pre-agent safety route, and app timeout. The agent flags measurements older than
ten minutes as stale; the shared platform configuration advertises 120 minutes.
This conservative agent policy is unchanged and needs joint product agreement,
not an uncoordinated edit of shared configuration. One extra final-format repair
may add a model request; the ordinary four-tool/three-round limits remain enforced.

## Gemini guided generation and comparison update — 2026-11-17

No additional dependency is required. The native Gemini adapter uses the existing
HTTPX package and LangChain message types. Shared dependency files and contracts
remain unchanged. Gemini runs guided structured generation; Groq retains the
experimental autonomous tool-calling workflow. Configure the official Gemini
endpoint and a live-tested model through the existing environment variables.


## Proactive mentor — 2026-11-24

Added `cryptography==50.0.2` for authenticated local mentor payload encryption and
`pywebpush==2.5.0` for optional VAPID/Web Push. Installed from official PyPI in the
existing clean environment; `pip check` passes. Web assets are package data. No
wearable, speech-cloud, CopilotKit or REA dependencies were introduced. Browser
SpeechRecognition/SpeechSynthesis need compatible browser permissions and may use
browser-vendor services. See [mentor setup](proactive-mentor.md) for scope and
limits. The frozen RAG and shared contract definitions are unchanged.
