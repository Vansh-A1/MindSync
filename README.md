# MindSync AI

A local, simulated wellbeing prototype: Streamlit → FastAPI → LangGraph → verified-source hybrid RAG, with SQLite history, fictional telemetry and explicit consent. It does not diagnose conditions or assess whether a person is safe.

Both developers’ implementations are preserved. The original hybrid retriever remains the default; optional advanced retrieval and the autonomous agent remain available for experiments. The demonstration uses the guided workflow. See [verification](docs/VERIFICATION.md), [agent behavior](docs/agent.md) and [demo script](docs/DEMO.md).

## Install and start locally

Python 3.11 is locally verified. Use a new environment. Initial CPU model download needs internet; local deterministic guidance needs no API key.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . -r requirements-dev.txt
mindsync setup --download-model
mindsync doctor
mindsync run --backend local --publish
```

Open [the dashboard](http://127.0.0.1:8501). [API documentation](http://127.0.0.1:8000/docs) is local too. The launcher binds both services to 127.0.0.1; Ctrl+C stops only its own children. Use `--port 18000 --ui-port 18501` for alternate ports. Omit `--publish` for a fixed seeded dataset; otherwise Student A receives fictional telemetry every five seconds.

`setup` materializes reviewed resources, builds/reuses the versioned index, migrates SQLite and seeds three fictional profiles. It never overwrites differing resources or reseeds existing profiles. After the first download, `mindsync setup` uses cached weights only. `doctor` performs actual retrieval without an LLM. Health checks index/model-file presence, not successful live-provider operation.

For installation outside this checkout:

```bash
python -m build
# In a fresh environment, after the CPU torch install above:
python -m pip install /absolute/path/to/dist/mindsync_ai-0.2.0-py3-none-any.whl
cd /tmp
mindsync --home "$HOME/.local/share/mindsync-demo" setup --download-model
mindsync --home "$HOME/.local/share/mindsync-demo" run --backend local --publish
```

An editable checkout defaults to its own data/runtime directories. An installed wheel defaults to `~/.local/share/mindsync`. Use `MINDSYNC_HOME` or `--home` **before the command** for a separate demo directory. The wheel bundles the exact reviewed corpus and dashboard; weights/indexes remain local generated resources. Direct runtime/dev dependencies are pinned; `requirements-lock.txt` records the verified Python 3.11 environment. CI’s 3.13 job is not local verification.

## Live Groq configuration

For the Gemini guided demo, use `LLM_MODEL=gemini-3-flash-preview`,
`LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta`,
`AGENT_COMPARISON_DESIGN=query_baseline`, `LLM_TIMEOUT_SECONDS=60`, and
`MINDSYNC_REQUEST_TIMEOUT=75`, with your Gemini key in `LLM_API_KEY`.
Keep `MOCK_LLM=false` and `AGENT_RESPONSE_STYLE=generative`. No key is stored in source.
Gemini currently supports the guided workflow; the existing Groq autonomous workflow remains available.
Model availability is verified through live checks, not inferred from the model list.

Use authorized credentials through environment variables only. `.env.example` has no key and is not loaded automatically. In bash:

```bash
read -rs -p 'Groq API key: ' LLM_API_KEY; printf '\n'
export LLM_API_KEY
export LLM_MODEL=openai/gpt-oss-20b
export LLM_BASE_URL=https://api.groq.com/openai/v1
export MOCK_LLM=false
export AGENT_RESPONSE_STYLE=generative
mindsync run --backend live --workflow guided --publish
unset LLM_API_KEY
```

Provider availability, quotas and account access can change. No billing was enabled. Recorded experiments retain actual model IDs and failures. A configured key is not proof of a successful live call. Live failures never silently become local/mock answers. Avoid concurrent benchmark and dashboard requests on a small quota. There is one bounded JSON-format repair and one rate-limit retry only when a short numeric provider `Retry-After` fits the existing deadline. Persistent/long quotas and network failures remain explicit.

## Three independent choices

| Backend | Actual behavior |
| --- | --- |
| `local` (default) | Deterministic extract selection through LangGraph and verified hybrid RAG; **no language model** |
| `live` | Gemini guided generation, or Groq guided/autonomous generation |
| `mock` | Platform test stub; not grounded AI assistance |

The fork’s `MINDSYNC_AGENT=real` is deprecated and now means `live`. Use `local` explicitly for the offline demo. Its former three-summary agent remains in `ai/local_legacy.py` for historical regression; it has not replaced the 40-passage verified corpus.

| Context mode | Permitted physiological tools |
| --- | --- |
| A / `text_only` | None |
| B / `current_vitals` | Current reading, with consent |
| C / `full_context` | Current reading and seven-day summary, with consent |

Dashboard visibility of fictional readings is separate from permission to send them into chat. Python enforces permissions at the provider boundary and executor. The model cannot choose a profile or history window. Freshness is 120 minutes; missing/stale data stays unavailable and incomplete history is disclosed.

Comparison captures one context snapshot and uses three fresh conversation scopes. All modes search the exact same message through the same RAG configuration. The UI reports evidence-fingerprint equality. Independent generation may select different excerpts. More context is not automatically better; abstention and provider failure are not successful grounded answers.

## Validation

```bash
python scripts/test_all.py --report-dir runtime/test-results-1
# Cached real-model/index integration, still no cloud LLM calls:
python scripts/test_all.py --real-rag --report-dir runtime/test-results-2
python -m pip check
python -m mindsync.evaluation  # Preserved 15-case legacy baseline only
```

The runner collects every test module and isolates frozen RAG tests from agent imports. Model downloads and live-provider tests remain opt-in. For the original six scenarios × A/B/C, after configuring the live variables:

```bash
python evaluation/evaluate_guided_agent.py --live --output-dir evaluation/phase4_results/my_new_live_run --case-delay-seconds 55
```

Use a new output directory. `--mock` runs explicitly labelled deterministic checks, not live-provider verification. Reports separate tool success, mode compliance, source identity, abstention, failures and latency. Human quality scores remain pending. Historical and failed trials are preserved under `evaluation/`.

## Local privacy and limits

This single-user demonstration has no real-user authentication or production authorization. Profile selection is not authentication. SQLite files use 0600; new data directories use 0700. Mood notes persist locally until the owner archives/removes the database. Keep notes fictional. Chat memory is process-local, partitioned by profile/session/mode/consent/workflow/model, and is not written to SQLite. Restart clears it.

For a clean demo, stop the launcher, preserve needed notes, then choose a new `--home` and run setup. To reset only records, stop every process using that home and move its `runtime/mindsync.db` and any SQLite journal files to a private backup before setup. Never reset a running DB. Do not commit keys, databases, private chats or sensitive traces.

Urgent English phrases route before consent and model calls to fixed human-support guidance. Phrase matching can miss paraphrases/languages and conservatively flag quotations or negations. No automatic contact is made; this is not clinically validated. Simulated readings cannot prove safety or diagnosis.

Live guided responses combine the query, verified retrieved passages and authorized context in a mode-specific prompt. The model writes natural cited paragraphs; Python checks source identity/support quotes and renders exact numerical context. Set `AGENT_RESPONSE_STYLE=extractive` to retain the earlier verbatim selector. Local guidance remains deterministic and extractive. Generic follow-ups may need a more explicit question. Citation checks and lexical guards do not establish semantic entailment, clinical suitability or efficacy; human quality review remains necessary.


## Proactive AI wellness mentor

Open **AI Mentor** from the dashboard for opt-in stress estimates, background
pattern check-ins, browser voice, encrypted notes and follow-ups. All new data
permissions start off. Use localhost for microphone access on this computer;
other devices need HTTPS. Optional Web Push requires browser/OS permission and
server configuration. This is fictional-data wellbeing support, not diagnosis or
telephone calling. See [setup, architecture and limits](docs/proactive-mentor.md).
