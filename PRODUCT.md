# MindSync AI

<!-- impeccable:product-schema 1 -->

## Platform

web

MindSync is a local educational prototype for evidence-grounded wellbeing support.
It answers general questions normally and uses permitted fictional physiological
context only when relevant to a personal health question. The interface contains
one conversation, a vitals simulator and an explicit two-answer comparison. It
is not a diagnostic system, therapist or medical device.

## Audience and job

Students exploring optional support, and competition judges inspecting whether
additional context justifies a different answer. Sending a message produces one
answer. Only choosing **Compare answers** produces exactly two labelled responses:
**Without health context** and **With relevant health context**. The latter may use
consented current readings and seven-day history when useful. General questions
must not invoke health tools or acquire health context, even when permission is on.

## Platform and capabilities

Local web application: Streamlit, FastAPI, SQLite, synthetic telemetry, LangGraph,
hosted language models and an existing local hybrid RAG library. The active UI
provides current simulated readings, seven-day sleep history, fictional-profile
selection, scenario editing, cited answers, inspectable tool activity and explicit
comparison. The simulator can model complete data, missing current readings and
incomplete history. Existing backend operations and historical evaluation assets,
including mood check-ins, remain separate from the simplified interface.
WHO/NHS/NIMH source content and frozen evaluation results must remain distinguishable
from live agent results and pending human review.

## Constraints and commitments

- Preserve the existing application and public contracts; prioritize a working
  local demonstration over a frontend rewrite.
- The 19 November 2026 direction supersedes the five-page dashboard and three-mode
  comparison. Keep one chat with a smaller vitals simulator, clear hierarchy,
  accessible controls and responsive layouts. The 24 November reference replaces
  the earlier navy/teal theme with warm ivory, brown ink, a serif greeting and an
  atmospheric mountain landscape. The later 24 November request explicitly replaces
  that decorative layout with a minimal OpenAI-inspired left sidebar and chat-first
  workspace. No provider, workflow or experiment-mode selector is exposed.
- Label all physiological data as simulated. A single permission checkbox gates
  agent access to relevant current readings and history; inspecting or adjusting
  the simulator does not grant that permission. Never equate normal readings with
  safety. Changing profile or permission resets conversation and comparison state.
- Compare is disabled until permission is granted and results appear only after
  the explicit action. Compare uses isolated response sessions and a shared context
  snapshot; report model or retrieved-evidence differences that prevent a controlled
  comparison. More health context does not automatically mean a better answer.
- Live generation, local deterministic guidance and test mock remain distinct
  backends. The active interface requests the adaptive workflow. Guided and
  autonomous are retained backend workflows, not user-facing modes. Backend
  selection is configured outside the interface; no silent local/mock substitution.
- Urgent support routes before ordinary processing. No autonomous external contact.
- Local notes remain private, provider credentials remain server-side, and no
  real sensitive information is required for the demonstration.
- Original demonstration deadline: 17 November 2026, 09:00 Asia/Kolkata. The user delegates routine
  implementation and visual decisions and requests measured verification.

## Success evidence

Working local launch; actual telemetry and correct statistics; consent/session
isolation; verified source identities; real tool executions; honest live failure
reporting; reproducible tests; desktop/mobile interaction verification. Human
quality and clinical validity are not inferred from automated test results.


## Proactive AI wellness mentor (authorized extension, 2026-11-24)

A unified chat workspace has a left sidebar for new chat, chat history, AI Mentor,
vitals and Settings. The three-dot Settings control stays in the sidebar. The
conversation and message box are the primary screen; there is no front-facing
Memory page or manual memory form. The original conversation and its explicit
comparison remain available in Streamlit, with controls moved to its sidebar.
Monitoring, health context, proactive calls, daily check-ins, memory, transcript
saving, and browser push each have explicit controls and start off. Availability
starts on, but grants no data access or calling permission. The optional 0–100
wellness proxy is not clinically validated. Missing inputs never become a calm
score. Fictional readings, baseline comparisons and coverage are labelled.

The backend worker persists preferences and events and runs while FastAPI runs.
Incoming calls can be answered with voice or text, declined or snoozed. Quiet
hours, frequency limits, availability and cooldowns apply. Voice uses supported
browser speech APIs with an explicit microphone action; MindSync records no audio.
Optional Web Push needs server configuration, notification permission, compatible
browser/OS and network. It is not telephone calling. Physical speech and OS push
are not validated by text tests.

After one explicit personalization opt-in, a conservative extractor remembers
explicit preferences, goals and events automatically; no manual saving is needed.
It skips likely secrets, private statements and questions. Saved details can be
reviewed and deleted inside Settings. It does not infer personal facts. Full chat
text retention is a separate opt-in; otherwise recent turns are held in memory
temporarily. Notes and optional conversation payloads are encrypted locally.
Health-related memories need health-context permission. Current
call user statements provide short-term continuity without silent transcript
storage. The original simulator database remains restricted-file plaintext and
this is still a single-user fictional-data prototype, not a production service or
clinical system. Frozen RAG and shared contracts remain unchanged.
