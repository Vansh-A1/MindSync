# Deployment verification — 2026-11-17

Source: competition-integration `fb76335`, application release `2bc97b0`.
Deployment branch: `codex/cloud-demo`.

- Targeted deployment, dashboard, and packaging tests: **13 passed**.
- Bundled frozen index: all four files byte-identical to the working lab release.
- Local hosted-launcher rehearsal: real FastAPI, publisher, synthetic SQLite seed,
  LangGraph and frozen hybrid retrieval started successfully.
- Deterministic A/B/C rehearsal: all three responses selected evidence; matching retrieval
  fingerprints; no current vitals in A and no history in B.
- Live Groq (`openai/gpt-oss-20b`, guided): a first rehearsal failed the all-three-grounded
  assertion; its individual response details were not retained. A second rehearsal retained
  all responses and produced three grounded selections with matching RAG evidence and
  permitted context only. Latencies were 2666, 918, and 676 ms for A/B/C. This does not
  establish perfect reliability; normal controlled fallbacks remain possible.
- Detailed local artifacts: `runtime/cloud-rehearsal-result.json`,
  `runtime/cloud-live-rehearsal-result.json`, and `runtime/cloud-tests.log`.
- Existing local API and Streamlit health endpoints remained HTTP 200.
- Credentials were excluded from source and the application history to be pushed was
  scanned for known API-key patterns, with no matches. No real lab database is bundled.

## Cloud publication

- Public URL: https://mindsync-ai-demo.streamlit.app/
- Remote branch: `codex/streamlit-hosting`.
- Remote commit: `254d38e9830712d4a0b1cb00a9bd0389774f5d6b`.
- Entrypoint: root `streamlit_app.py`; Python 3.11.18.
- Published through the authenticated GitHub upload UI. GitHub CLI authorization was
  not completed and was not needed for publication.
- `mindsync_app.zip` contains 74 application/resource files. All bundled files matched
  their tested local source bytes. Remote archive bytes were independently verified by
  fetching the remote branch. SHA-256:
  `e563bda62bad9f81bdfbf18f435086cc19cfb54d6537d06f718d404d3ffc2fc7`.
- Streamlit dependency build succeeded, including CPU torch. Streamlit automatically
  replaced pyarrow 26 with pyarrow 24 during its installation checks.
- Browser confirmed the deployed app renders the mandatory presenter setup lock.
- Saving the existing Groq key and demo access code in Streamlit Secrets awaits the
  user's specific approval. No credentials were placed in the published source bundle.

The hosted service is deployed but not demo-ready yet: encrypted Secrets, first resource
startup, and the actual hosted live A/B/C comparison remain pending. Local live tests
above must not be interpreted as a successful cloud inference test.
