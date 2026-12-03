# Proactive AI wellness mentor

Implemented 24 November 2026 as an additive Python feature. The original chat,
two-answer comparison, simulator, shared contracts and frozen RAG are retained.
Use fictional data. This is not a clinically validated stress or triage system.

## Start and use

1. Install the updated `requirements.txt` in the existing Python environment.
2. Keep existing live LLM environment settings. Start FastAPI and Streamlit with
   the existing launch scripts. The mentor starts with FastAPI by default.
3. Open `http://127.0.0.1:8501/`, select a fictional profile under **Vitals & history**,
   then choose **AI Mentor** in the sidebar. The server creates a five-minute, single-use
   pairing link; the browser removes the ticket after connecting.
4. In **Settings**, independently choose monitoring, health context, daily
   check-ins, proactive calls, memory, optional transcript saving and availability.
   Permissions start off. Save preferences. Quiet hours use the selected IANA
   timezone. Equal quiet start/end means all-day quiet. Round-the-clock permission
   must be explicitly enabled to bypass quiet hours; frequency limits still apply.
5. Apply a fictional simulation from the original dashboard for fresh data.
   Stress history starts with observed samples; it is never fabricated backwards.
   Optional mood, worry, sleep quality, HRV and resting-pulse inputs are available
   under Vitals. HRV is not a sensor measurement unless supplied by a real integration.
6. **Start a voice call** under AI Mentor for an immediate voice conversation, or type in Chat. Incoming automatic calls
   offer answer with voice, answer with text, decline and snooze for 15 minutes.
   Snooze is bounded to three times. Calls expire after 60 seconds unanswered.
   Inactive conversations end after 30 minutes.
7. Enable **Remember useful details automatically** in Settings once to save
   explicit preferences, goals and events without manual notes. Full transcript
   retention is separate. Review/delete saved details inside Settings. Existing
   simulator vitals are retained. Automatic notes do not invent follow-up dates.

On this computer, localhost provides the browser secure context required for the
microphone. A phone visiting the existing plain-HTTP Wi-Fi dashboard cannot use
localhost on the lab computer. For another device, place `/mentor` and
`/api/mentor/*` behind a trusted HTTPS reverse proxy and set
`MINDSYNC_MENTOR_PUBLIC_URL=https://your-host/mentor` in the Streamlit environment.
Add real user authentication before any multi-user or public deployment. The
existing profile picker and loopback pairing bridge are a fictional-data,
single-owner prototype, not user account authorization.

## Architecture

```mermaid
flowchart LR
  T[Existing telemetry / simulator] --> W[FastAPI background worker]
  W --> B[Rolling personal baseline]
  B --> S[Transparent wellness proxy]
  S --> D[Sustained-change decision]
  P[Consent / quiet hours / limits] --> D
  M[Encrypted notes / due follow-ups] --> D
  D --> Q[Persistent call queue]
  Q --> I[Incoming call UI / optional Web Push]
  I --> A[Explicit answer]
  A --> V[Browser speech or typed text]
  V --> L[Existing LangGraph + LLM + frozen RAG]
  C[Permitted current data + history + memory] --> L
  L --> R[Validated text + selected sources]
  R --> O[Sentence-queued spoken playback]
```

The worker runs independently of browser tabs while the FastAPI process stays
alive. New successful telemetry/simulation requests wake it; a ten-second poll
also catches external database updates. It uses no LLM requests for monitoring or
scheduling. Run one FastAPI worker: multiple processes need an external scheduler
lease and shared session/event transport before production use.

## Stress estimate and alert policy

`wellness-proxy-v1` is an inspectable heuristic, not a trained or validated model.
A rolling seven-day baseline uses one median per hour of known low-activity
samples, excludes the last 30 minutes, and needs twelve hourly observations across
two days. It is a low-activity median, **not confirmed resting heart rate**.

Available contributions are clipped to 0–1, then weighted: pulse change 30,
breathing change 15, decline in sleep duration 25; optional sleep quality, mood,
worry, HRV and provided resting pulse contribute 10 each. Pulse normalization uses
`max(12, 4.4478 * historical MAD)`; breathing uses a five-breath difference; sleep
uses `max(1.5 hours, 30% of earlier average)`; HRV uses its own median of at least
five earlier recorded values. These are prototype engineering choices, not
clinical cutoffs. The normalized weighted average is displayed on 0–100 with the
requested Relaxed / Low / Moderate / High / Very high categories at 20/40/60/80.

At least two usable indicators and a reading within ten minutes are required.
High or unknown activity excludes pulse/breathing contributions. Missing HRV and
self-reports stay missing. Coverage (capped at 85%, penalized for provisional
baseline and historical gaps) is **not probability of stress**. The system does
not infer anxiety or a disorder from sensor values.

Default automatic pattern calls require score >=65, coverage >=50%, at least
three distinct measurement timestamps spanning ten minutes, no gaps exceeding
five minutes, no exercise suppression and fresh current data. Repeated polling
or editing a check-in cannot manufacture distinct physiological observations.
Default maximum is two automatic calls/day and 90 minutes between calls. Daily
check-ins have a 15-minute due window; missed due windows are not replayed in a
burst. Due notes are one-shot follow-ups. Preference changes cancel queued calls
that are no longer authorized. Decline never activates a microphone.

A small conservative medical-review exclusion hides the stress score for low
oxygen or extreme resting pulse/breathing observations and shows recheck/human
medical-help guidance instead of wellness reassurance. Its selected extreme bands
are informed by [RCP NEWS2](https://www.rcp.ac.uk/resources/national-early-warning-score-news-2/),
and the low-oxygen exclusion references [NHS home oximetry guidance](https://www.england.nhs.uk/coronavirus/documents/covid-19-standard-operating-procedure-covid-oximetry-home/).
Those clinical settings are not a general-purpose stress detector. MindSync does **not** implement NEWS2, individual clinical targets or complete
triage. Normal-looking data cannot establish safety. Urgent user text bypasses the
LLM to a human-support message; no emergency service is contacted automatically.

## Voice and model behavior

The supported browser path is continuous SpeechRecognition -> transcript -> the
existing adaptive LangGraph/LLM -> validated text -> sentence-queued native
SpeechSynthesis. Actual microphone RMS drives the meter and interruption detector;
barge-in cancels spoken playback and resumes recognition. Echo cancellation and
noise suppression are requested. Recognition restarts between turns without
repeated button presses. Microphone acquisition occurs only after explicit voice
answer/enable. End, hiding the page, permission/network failure and session expiry
stop tracks. MindSync does not record or store audio.

This is turn-based browser speech, not a low-latency WebRTC streaming speech
service. Text must finish generating before native TTS begins. Browser speech may
send audio to its vendor and may require internet; languages, voices, interruption
quality and mobile background operation vary. See official
[SpeechRecognition](https://developer.mozilla.org/en-US/docs/Web/API/SpeechRecognition),
[SpeechSynthesis](https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesis),
and [microphone secure-context requirements](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia).
Typed conversation always remains available. Hardware speech quality has not been
validated by automated text or adapter-fixture tests.

Mentor-only structured generation asks for an acknowledgment, brief validated
paragraphs and a gentle follow-up. Existing citation identity, selected support,
measurement placeholders, permissions, timeout and health-inference safeguards
apply. Request-scoped ContextVar memory adds authorized saved notes and current
call user statements, without changing frozen request contracts. Health-related
notes and persisted past user statements need health-context permission. Previous
assistant health values are not replayed. Temporary LangGraph checkpoints are
erased after each mentor turn; bounded mentor continuity is supplied separately. Revoked permissions or changed memory
while awaiting a provider response cause that response to be discarded. No
provider failure silently selects a mock. The greeting is a deterministic intro,
explicitly identified as such, not a generated model response.

## Optional closed-page notifications

Set `MINDSYNC_VAPID_SUBJECT` to your actual contact URI (`mailto:...` or HTTPS),
restart FastAPI, enable Web Push in Settings, save, then select **Enable
notifications** in the Notifications disclosure and grant the browser permission. This
creates an encrypted subscription for a compatible public push service. Generic
notifications contain no readings, profile IDs, note text or pairing tickets.
Remove push devices or disable push at any time. No telephone/PSTN calls exist.

The server uses a persistent local P-256 VAPID key and `pywebpush`; endpoints are
restricted to supported browser push hosts, redirects disabled, sends bounded by
a five-second timeout. Attempts are persisted to avoid duplicate alerts; expired
subscriptions are removed after 404/410. Acceptance by a push service is not proof
that an OS displayed it. The service worker can receive a push without an open
page; delivery still depends on supported browser/OS/background/network settings.
A notification opens MindSync; it never answers a call or starts the microphone.
A four-hour mentor session may need reconnecting from the dashboard. See
[Push API](https://developer.mozilla.org/en-US/docs/Web/API/Push_API). Physical push
delivery has not been verified on a subscribed device in this implementation run.

## Storage and security limits

New mentor payloads use Fernet authenticated encryption in `<health-db-stem>-mentor.db`.
The adjacent `.key` file is generated with owner-only permissions, or can be
provided as `MINDSYNC_MENTOR_KEY`. Losing the key makes old data unreadable; it is
never silently replaced. Back up the database/key securely and separately from
source bundles. VAPID private keys also remain owner-only in runtime. Payloads are
bound to profile and record type. SQLite profile/timestamp/status metadata remains
plaintext. New records and API sessions are profile-scoped, with CSRF and same-origin
checks; sensitive API responses are `no-store`. Pairing is loopback-only with a
custom server header; tickets are single-use and sessions bounded.

The **legacy simulator health database is not encrypted by this feature** and the
LLM receives authorized text/context through existing providers. Its restricted
file permissions and fictional-data restriction remain. This is not a medical
privacy compliance claim. Production needs real identity, TLS, legacy database
protection, backups/key management, multi-worker coordination and retention review.
Scores/signals retain 30 days; persistent notes and explicitly saved text remain
until user deletion. Sessions keep at most 20 recent turns in RAM; end clears them.

## Reference repository analysis

Reviewed README, package manifest and MIT license at the commits below; downloaded
bytes and SHA-256 checks are in `evaluation/proactive_mentor/2026-11-24/reference-manifest.json`.
No upstream code was copied or executed.

| Reference | Actual capability / dependencies | Integration decision |
|---|---|---|
| [REA](https://github.com/morluto/rea/tree/0b51ca03de173fcf22059b5512647bc1461022df) | Reverse Engineer Anything: TypeScript CLI/MCP reverse-engineering tooling, Babel/parsers, terminal tooling, WebSocket and Node 22/24/26 ranges; MIT | Not a realtime audio agent. No relevant speech pipeline to reuse. |
| [OpenDots](https://github.com/CopilotKit/OpenDots/tree/0d043bafc8dfc02fc722aa767aa30910759b1853) | Node >=24, React/Hono, CopilotKit/AG-UI/TanStack AI, durable Intelligence Threads, separate background work, WebRTC speech/provider bridge and permissions; MIT. README says no longer maintained. | Reuse architectural ideas: durable job state separate from conversation, scoped permissions, bounded calls and visible receipts. Do not add a second application/runtime or cloud speech dependency to this Python prototype. |

MIT permits reuse with its license conditions, but no copied code means there is
no embedded third-party component here. The browser adapters, scheduler and store
are native MindSync code. Adopting OpenDots wholesale would introduce additional
services, credentials, dependencies and a different persistence/voice stack.

## Verification and evaluation

Run offline/cached-model checks with:

```bash
runtime/clean-venv/bin/python scripts/test_all.py --real-rag --report-dir runtime/mentor-tests-NEW
```

The test runner keeps frozen RAG in a separate process and strips provider keys.
Voice adapter tests use synthetic browser APIs and are labelled accordingly. For
an explicit live experiment with isolated fictional records:

```bash
runtime/clean-venv/bin/python evaluation/evaluate_mentor.py --live --output runtime/mentor-live-NEW
```

Load provider environment variables securely first. That evaluation creates a
separate database, generates three distinct observations over a controlled clock,
triggers a real scheduler call, accepts it, and uses the real configured model.
It never changes the working lab health database. Results and limitations from
this implementation are in the accompanying evaluation report.


## Chat-first workspace (24 November update)

Open **AI Mentor** in the dashboard sidebar to connect the selected fictional
profile. The workspace opens directly to chat. New chat and recent conversations
are on the left; AI Mentor, Vitals and the three-dot Settings entry stay there.
On phones, the menu button opens the same sidebar. No Memory page or manual note
form appears in the main conversation.

In **Settings → Personalization & voice**, enable **Remember useful details
automatically** once and save. Explicit preferences, goals and events can then
be extracted from user messages without a separate save action. This deterministic
extractor does not infer personal facts and is not a comprehensive memory model.
It skips likely secrets, private statements, questions and medication details;
health-related notes require health-context permission. The filter is conservative,
not a guarantee of detecting every sensitive phrase. Saved notes are encrypted and
profile-scoped. Review/delete them under **Storage, privacy & limits → Review
saved details**. Turning remembering off stops reuse. No permission was enabled
as part of the interface update.

**Keep chat history on this computer** is a separate opt-in for encrypted transcript
retention. Otherwise chats retain at most 20 recent turns temporarily in process
memory, archive after 30 minutes idle, and do not survive a server restart. New
chat starts an independent conversation. No chat is placed in the proactive call
queue. Existing automatic calling, health-context consent, quiet hours and voice
permissions still apply. Viewing Vitals never grants LLM health access.

The workspace uses the existing adaptive agent with its normal conversation
response schema. Voice calls retain their mentor-specific schema. Source references,
observable tool traces and explicit provider failures remain available in response
disclosures. The original Streamlit Send/Compare interface stays functional, and
its main chat can also use the same authorized automatic notes.


## Same-Wi-Fi access

The current lab run is reachable at `http://10.14.5.8:8501/`. Open that address on
another phone or computer on the same trusted network, then choose **AI Mentor**.
The browser-facing mentor link uses the dashboard visitor's host; server-side API
calls and the protected pairing bridge continue to use loopback. The mentor's
simulator/dashboard links also use the browser's host. Localhost remains usable
on the lab computer.

To start both services for network demonstrations using the existing configured
Python environment and provider environment variables:

```bash
python -m uvicorn mindsync.platform.api:app --host 0.0.0.0 --port 8000
python -m streamlit run frontend/app.py --server.address 0.0.0.0 --server.port 8501
```

Run these in separate terminals, and stop prior instances before reusing their
ports. Keep the computer and both services on. The network address can change
when the computer changes networks; use its current local address. This is a
shared fictional-profile demonstration, not separate authenticated accounts for
each visitor. Pairing/session/CSRF checks remain enabled. No router port-forward
or internet hosting was added.

Text chat and vitals can use the HTTP network link. Phone microphone access
normally requires trusted HTTPS; do not expect browser voice to work on plain
HTTP from another device. Existing API keys remain server-side.


## Questions about sleep and recorded health data

Natural questions such as “how is my sleep cycle lately” now request a review of
sleep records. With health permission, they invoke the seven-day history tool
and require the reply to include available earlier/recent sleep averages. They
do not access unrelated current pulse readings. Requests for current vital
readings use the current tool, and requests for both current readings and sleep
history can use both. General questions still use no health tools.

If health access is off, the chat names the required Settings control rather
than claiming records are absent or substituting generic sleep advice. Choose
**Open health-data settings**, enable **Use health data in chat and voice**, save,
and ask again. This does not enable monitoring, automatic calls, memory or the
microphone. The original dashboard keeps its separate **Use simulated health
data when relevant** consent checkbox in Settings.

Sleep averages remain usable when there are no pulse samples because daily
sleep records and physiological samples have separate coverage. Out-of-date or
incomplete history remains labelled. The shared history contract exposes duration
averages; it does not establish bedtimes, wake times, sleep stages or a diagnosis.
No fresh readings or missing sleep information are invented.
