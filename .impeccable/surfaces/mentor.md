---
version: 1
slug: "mentor"
primary_target: "src/mindsync/mentor/web/index.html"
related_targets: ["src/mindsync/mentor/web/mentor.css", "src/mindsync/mentor/web/mentor.js", "src/mindsync/mentor/web/voice.js", "src/mindsync/mentor/web/sw.js", "frontend/style.css"]
---

# Conversation first

Operate surface. The user's later 24 November 2026 request authorizes a minimal,
OpenAI-inspired sidebar/chat layout with fewer front controls and automatic selective
remembering. It supersedes the earlier landscape and Today / Memory / Preferences
composition. The incumbent concept seed is 550aaa13; the explicit layout distillation
requires no new visual-world round. PRODUCT.md owns behavior and data truth. DESIGN.md
records the built shared world. This is MindSync identity, not OpenAI branding.

THESIS: Chat comes first; optional wellbeing support is available from the left sidebar.
OWN-WORLD: A warm minimal workbench: off-white canvas, darker warm sidebar, brown ink
and primary action, Lora headings, static enso wordmark and a plain reading column.
No decorative landscape is rendered. Its asset and provenance remain in the project.
STORY: Start a new chat or open recent history; talk in text or explicitly start voice;
visit AI Mentor or Vitals when useful; adjust consent and personalization in Settings.
FIRST VIEWPORT: A 240px sidebar with New chat, Chat, AI Mentor, Vitals, recent chats and
bottom three-dot Settings/profile controls. A simple centered “What’s on your mind?”
heading and one short support sentence precede the bottom composer. The composer has
labelled microphone and send icons and a concise prototype qualification. There is no
front-page stress panel, manual note form or Memory navigation item.
FORM: Operate. A restrained navigation shell and readable conversation column organize
the existing capabilities. Tool pages use ruled rows and disclosures rather than a
welcome dashboard of cards.

PATH: Open the selected fictional profile through the Streamlit mentor link. New chat
clears the displayed transcript and focuses message entry. Recent chat buttons open
existing conversations. Enter sends, Shift+Enter adds a line break, and IME composition
does not send. The composer grows to 180px and remains reachable while the transcript
scrolls. Sending exposes Thinking status and prevents conflicting New chat/send actions.
Assistant text is plain on canvas; user text sits in a right-aligned soft bubble. Sources,
checked-information disclosures and failures stay attached to the answer.

OPTIONAL SURFACES: AI Mentor holds calling/monitoring state, an explicit voice-call
action, unavailable or illustrative stress, recorded trend, observations/baseline and
call-history disclosures. Vitals presents fictional readings with units and freshness;
its optional wellness check-in is collapsed and disabled until monitoring is enabled.
Settings is the bottom sidebar destination; it holds monitoring/context, proactive
calling, stress trigger and personalization/voice fieldsets plus saved-detail review,
privacy/deletion and notification disclosures. The three-dot graphic is inline SVG
beside the Settings label, not a standalone glyph with an unclear action.

PERMISSION TRUTH: Monitoring, health context, proactive calls, daily check-ins,
automatic remembering, full transcript saving, push and any-hour calling start off.
Availability starts on and grants no data/calling permission by itself. After a single
explicit automatic-remembering opt-in, the conservative extractor saves only supported
explicit preferences, goals and events; no manual memory form is needed. It skips likely
secrets, private statements and questions and does not infer personal facts. Full text
retention is a separate opt-in; otherwise recent chats remain temporary. Saved details
can be reviewed and deleted inside Settings even when use is off. Health-related
memory needs health-context permission for reuse. PRODUCT.md owns storage boundaries.

SIGNATURE INTERACTION: A labelled voice action starts the native active call path.
Incoming optional calls offer Answer with voice, Answer with text, Snooze 15 min and
Decline. Escape declines. The active dialog retains AI identity, state, End call,
voice enable/mute, interrupt, functional microphone-level bars, scrollable transcript,
visible errors and labelled text fallback. Escape ends the call. Hiding the page stops
the microphone. Neither navigation, saving preferences nor an incoming dialog enables
microphone access automatically. Native dialogs require browser support and explicit
voice/microphone permission; optional Web Push additionally needs server configuration,
a subscription and browser/OS delivery permission. These are not telephone calls.

DATA EXPRESSION: Stress remains an illustrative unvalidated 0–100 proxy. Missing/stale
inputs stay unavailable. The chart contains usable recorded observations only, labelled
dates, a 0–100 axis, rust points/line and a dashed configured threshold. Baseline and
input coverage stay qualified; coverage is not a probability of stress. Inspecting vitals
or saving a demo check-in does not authorize calling. Individual saved-detail deletion,
bulk detail/conversation deletion and full mentor-data deletion retain distinct scope;
bulk actions require native confirmation. Backend errors and configured non-live state
remain visible rather than receiving a silent fallback label.

MOTION: 160ms background feedback and functional 100ms microphone-level transitions.
No ornamental entrance/looping animation. Reduced motion removes transitions while
state remains readable. Ring audio depends on a prior user gesture and platform support.
RESPONSIVE: The desktop sidebar is fixed at 240px. The main header is 64px, transcript
measure 720px and composer cap 780px including padding. At 720px and below, the sidebar
becomes a 260px drawer opened by a labelled header button, with a closing backdrop,
Escape, focus return, Tab cycling and inert hidden contents. Header height becomes
58px, transcript inset 20px, composer inset 12px and textarea type 16px. Tool forms and
incoming-call actions remain two columns; saved-detail/history rows wrap. Call dialogs
are at most 620px wide, viewport minus 28px and 92dvh high; active transcript is 36dvh.

ASSETS: Embedded licensed MindSync Lora and the static enso remain active. The old
frontend/assets/mindsync-landscape.webp and generation sidecar are preserved assets,
not primary-surface decoration. No new artwork or external branding was introduced.
BUILT EVIDENCE: index.html, mentor.css and mentor.js define the documented topology;
voice.js and sw.js support platform-dependent capability paths. sidebar-desktop.png
and sidebar-mobile.png are review evidence, not accessibility or clinical certification.
CSS and implementation determine responsive rules; physical speech/OS push delivery
requires platform verification beyond text checks.
