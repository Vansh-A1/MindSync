---
name: MindSync AI
description: A warm, minimal conversation workspace with optional wellbeing context and mentoring.
colors:
  accent: '#66564a'
  accent-hover: '#493d34'
  ink: '#352d28'
  muted: '#6f655e'
  canvas: '#fbfaf7'
  sidebar: '#f1eee9'
  surface: '#fffdfa'
  line: '#e3ddd6'
  selected: '#e4ded6'
  hover: '#e8e2da'
  on-primary: '#fffdf9'
  user-message: '#eee8e0'
  composer-border: '#d9d0c5'
  composer-focus: '#9e8c7a'
  field-border: '#d5c8bd'
  placeholder: '#786f68'
  link: '#865339'
  rust: '#a96949'
  selection-tint: '#e7c7ad'
  scrollbar: '#b8a697'
  notice-fill: '#f0e6d8'
  notice-ink: '#5b4430'
  error-fill: '#f9e7de'
  error-ink: '#6f3229'
  danger: '#8d3c32'
  call-turn: '#f2ebe3'
  call-user: '#e9dfd3'
  native-surface: '#fcf9f5'
  native-line: '#ded5cb'
  native-field: '#f0e9e1'
  native-user: '#e9e1d7'
  native-reading: rgba(252,249,245,.97)
  native-disclosure: rgba(252,249,245,.65)
  chart-grid: '#e4dcd3'
  chart-label: '#655d57'
typography:
  display:
    fontFamily: '"MindSync Lora", Georgia, serif'
    fontSize: 36px
    fontWeight: 400
    lineHeight: 1.25
    letterSpacing: -0.03em
  display-mobile:
    fontFamily: '"MindSync Lora", Georgia, serif'
    fontSize: 30px
    fontWeight: 400
    lineHeight: 1.25
    letterSpacing: -0.03em
  native-display:
    fontFamily: '"MindSync Lora", Georgia, serif'
    fontSize: 2.4rem
    fontWeight: 400
    lineHeight: 1.25
    letterSpacing: -0.03em
  native-display-mobile:
    fontFamily: '"MindSync Lora", Georgia, serif'
    fontSize: 2rem
    fontWeight: 400
    lineHeight: 1.25
    letterSpacing: -0.03em
  body:
    fontFamily: '"Segoe UI", Arial, sans-serif'
    fontSize: 15px
    fontWeight: 400
    lineHeight: 1.65
  conversation:
    fontFamily: '"Segoe UI", Arial, sans-serif'
    fontSize: 15px
    lineHeight: 1.8
  native-body:
    fontFamily: '"Source Sans", sans-serif'
    fontSize: 1rem
    fontWeight: 400
    lineHeight: 1.65
  section:
    fontFamily: '"Segoe UI", Arial, sans-serif'
    fontSize: 16px
    fontWeight: 600
    letterSpacing: '0'
  navigation:
    fontFamily: '"Segoe UI", Arial, sans-serif'
    fontSize: 14px
    lineHeight: 1.65
  label:
    fontFamily: '"Segoe UI", Arial, sans-serif'
    fontSize: 13px
    lineHeight: 1.65
  supporting:
    fontFamily: '"Segoe UI", Arial, sans-serif'
    fontSize: 12px
    lineHeight: 1.65
rounded:
  navigation: 9px
  control: 10px
  disclosure: 12px
  native-message: 16px
  panel: 18px
  user-message: 20px
  composer: 24px
  circle: 50%
spacing:
  small: 8px
  control-gap: 12px
  field-gap: 16px
  section: 24px
  sidebar-inline: 12px
  reading-inline: 24px
components:
  button-primary:
    backgroundColor: '{colors.accent}'
    textColor: '{colors.on-primary}'
    rounded: '{rounded.control}'
    typography: '{typography.body}'
    padding: 0.6rem 0.9rem
  button-primary-hover:
    backgroundColor: '{colors.accent-hover}'
    textColor: '{colors.on-primary}'
  button-secondary:
    backgroundColor: transparent
    textColor: '{colors.ink}'
    rounded: '{rounded.control}'
    typography: '{typography.body}'
    padding: 0.6rem 0.9rem
  send-icon:
    backgroundColor: '{colors.accent}'
    textColor: '{colors.on-primary}'
    rounded: '{rounded.circle}'
    size: 44px
    padding: 11px
  sidebar-navigation:
    backgroundColor: transparent
    textColor: '{colors.ink}'
    rounded: '{rounded.navigation}'
    typography: '{typography.navigation}'
    padding: 9px 13px
  sidebar-navigation-selected:
    backgroundColor: '{colors.selected}'
  composer:
    backgroundColor: '{colors.surface}'
    textColor: '{colors.ink}'
    rounded: '{rounded.composer}'
    padding: 9px 10px 9px 18px
  field:
    backgroundColor: '{colors.surface}'
    textColor: '{colors.ink}'
    rounded: '{rounded.navigation}'
    typography: '{typography.body}'
    padding: 9px 11px
  user-turn:
    backgroundColor: '{colors.user-message}'
    textColor: '{colors.ink}'
    rounded: '{rounded.user-message}'
    typography: '{typography.conversation}'
    padding: 11px 17px
  call-turn:
    backgroundColor: '{colors.call-turn}'
    textColor: '{colors.ink}'
    rounded: '{rounded.disclosure}'
    padding: 14px
  call-turn-user:
    backgroundColor: '{colors.call-user}'
  notice:
    backgroundColor: '{colors.notice-fill}'
    textColor: '{colors.notice-ink}'
    rounded: '{rounded.control}'
    typography: '{typography.label}'
    padding: 12px 16px
  notice-error:
    backgroundColor: '{colors.error-fill}'
    textColor: '{colors.error-ink}'
  call-dialog:
    backgroundColor: '{colors.surface}'
    textColor: '{colors.ink}'
    rounded: '{rounded.panel}'
    width: 620px
  native-composer:
    backgroundColor: '{colors.surface}'
    textColor: '{colors.ink}'
    rounded: '{rounded.composer}'
    padding: 0.7rem 1rem 0.5rem
  native-reading:
    backgroundColor: '{colors.native-reading}'
    textColor: '{colors.ink}'
    rounded: '{rounded.native-message}'
    padding: 1.3rem 1.5rem
  native-comparison:
    backgroundColor: '{colors.native-reading}'
    rounded: '{rounded.panel}'
    padding: 1.5rem
  native-disclosure:
    backgroundColor: '{colors.native-disclosure}'
    textColor: '{colors.ink}'
    rounded: '{rounded.disclosure}'
---

# Design System: MindSync AI

## Overview

**Creative North Star: "Warm minimal workbench"**

MindSync puts the conversation first. Warm off-white, brown ink, a quiet left sidebar and a restrained Lora greeting give the workspace its own identity. The enso remains in the wordmark; the main canvas is plain and open. Familiar navigation and a compact composer make optional wellbeing tools available without surrounding the conversation with panels.

The user's later 24 November 2026 request supersedes the decorative landscape and Today / Memory / Preferences topology. This is a layout distillation of the incumbent identity, not OpenAI branding. The built sources are `frontend/app.py`, `frontend/style.css` and `src/mindsync/mentor/web/`. The Streamlit conversation retains its explicit comparison and simulator; the unified mentor workspace adds conversation history, voice and Settings. `PRODUCT.md` owns behavior and permission truth. The surface briefs record each implementation's composition.

**Key Characteristics:**

- Warm plain canvas, a slightly darker sidebar and brown actions.
- Lora greetings with sans-serif conversation and native controls.
- Left navigation, an open reading column and a compact composer.
- Plain assistant answers, soft user bubbles and inspectable evidence.
- Optional monitoring and personalization behind explicit Settings controls.

## Colors

Warm neutrals carry nearly the entire interface. Brown identifies the primary action; rust remains a small wellbeing/chart accent. Frontmatter tokens describe the active styles, including the native Streamlit component variants.

### Primary

- **Soft brown** (`accent`) and **deep brown** (`accent-hover`): primary buttons and send control.
- **Warm white** (`on-primary`): text and inline SVG strokes on primary actions.
- **Source brown** (`link`): links and the unified workspace keyboard outline. **Rust** (`rust`) marks the incoming-call dot and stress chart; the Streamlit controls retain their rust focus outline.
- **Apricot selection** (`selection-tint`): selected text against brown ink. **Destructive brown** (`danger`) accompanies explicit deletion/end labels.

### Neutral

- **Paper canvas** (`canvas`) and **warm sidebar** (`sidebar`): the primary page and navigation region. **Warm surface** (`surface`) backs composers, fields and dialogs.
- **Brown ink** (`ink`) and **warm muted text** (`muted`): primary reading and supporting text. Supporting text stays opaque.
- **Quiet line** (`line`), **selected row** (`selected`) and **hover wash** (`hover`): section boundaries and navigation/control states.
- **Composer border** (`composer-border`), **composer focus** (`composer-focus`) and **field boundary** (`field-border`): visible input boundaries and focused composer feedback.
- **User message** (`user-message`): the unified workspace's user bubble. **Call paper** (`call-turn`) and **call user tint** (`call-user`) distinguish active-call transcript turns.
- **Notice paper/ink** (`notice-fill`, `notice-ink`) and **error paper/ink** (`error-fill`, `error-ink`): feedback with explicit text as well as color.
- **Placeholder** (`placeholder`) and **scrollbar brown** (`scrollbar`): supporting input and scrolling cues.
- **Native surface/line/field/user** (`native-surface`, `native-line`, `native-field`, `native-user`): retained Streamlit popover, control and user-message treatments. **Native reading** (`native-reading`) and **native disclosure** (`native-disclosure`) keep existing response, comparison and expander surfaces.
- **Chart grid/labels** (`chart-grid`, `chart-label`): the retained sleep chart's quantitative guides.

**The Evidence Stays Readable Rule.** Keep evidence metadata, units and qualifications fully opaque; use the muted text role rather than fading the element.

Generated sidecar tonal ramps are preview aids, not additional approved application colors. The old artwork's painted tones are not UI tokens.

## Typography

**Display font:** Lora, registered locally as **MindSync Lora**, with Georgia and serif fallbacks. Its embedded font and SIL Open Font License remain in `frontend/style.css` and `frontend/assets/LORA-LICENSE.txt`.

**Body and control fonts:** the unified workspace uses **Segoe UI**, Arial and sans-serif fallbacks. Streamlit retains its bundled **Source Sans**. Neither primary surface requires a runtime external font request.

**Character:** A regular serif greeting adds warmth to an otherwise direct operational interface. Sans-serif messages and controls make long answers, sources and permission explanations easy to follow. The hierarchy is observed from the build rather than imposed as a new mathematical scale.

### Hierarchy

- **Display:** the regular Lora greeting uses the display roles; repeated secondary page headings share that character. The unified mobile chat greeting steps down at its own breakpoint. Its mobile tool-page headings retain a local (32px) size.
- **Native display:** Streamlit's minimal greeting uses the native display roles and has no large enso above it.
- **Conversation and body:** unified chat paragraphs use the conversation role; general copy uses body. Streamlit paragraphs retain native-body and a bounded (72ch) paragraph measure.
- **Section and navigation:** compact sans-serif section headings and sidebar rows organize the optional tools. Recent-chat titles truncate with an ellipsis rather than widening the sidebar.
- **Label and supporting:** visible form labels, status, qualifications and record metadata use the smaller sans-serif roles. Tiny local utility captions are not a general text scale for new surfaces.
- **Measurements:** stress and vitals use tabular numerals. Units, categories, coverage and unavailable states stay with the values; a larger number is not a clinical judgment.

## Layout

The unified workspace uses a fixed (240px) left sidebar and a main region that fills the remaining viewport height. The sidebar holds the wordmark, New chat, Chat / AI Mentor / Vitals, a scrollable recent-chat list, and bottom Settings/profile controls. The three-dot Settings control uses an inline SVG with a visible label. The main header is (64px) high. Empty chat centers a short greeting above a composer near the bottom; active chat gives the reading column its own scroll area while the composer remains reachable.

The transcript uses a (720px) central measure with at least (24px) horizontal inset; the composer region is capped at (780px), including its padding. The input grows from one row to a maximum of (180px). Optional tool pages share a bounded reading column with independent scrolling. They use ruled rows, native details and compact fieldsets rather than a front-page panel grid. Form grids retain two columns.

At (720px) and below, the unified sidebar becomes a (260px) drawer, opened by a labelled header button. Its backdrop closes it, Escape closes it, Tab cycles through its controls, and hidden navigation is inert. Closing returns focus to the opener. The workspace loses its left margin; header height becomes (58px), transcript inset becomes (20px), and composer inset becomes (12px). The mobile textarea uses (16px). History rows and saved-detail rows wrap.

Streamlit uses its native expanded sidebar, styled between (240px–270px), and native sidebar collapse behavior. Its main container is capped at (1000px) with a (760px) work area and (2rem) desktop inset. Its greeting has generous vertical space; the composer follows it in normal document flow. At (700px) and below, horizontal inset becomes (1rem) and the greeting reduces. Streamlit's native content columns still reflow at (640px). The simulator popover remains independently scrollable and viewport bounded. These are runtime-specific arrangements, not conflicting global breakpoints.

**The Chat Comes First Rule.** Keep the main entry view focused on the conversation and composer; place monitoring, vitals, saved-detail review and preferences behind the left navigation or its disclosures.

## Elevation & Depth

The system is flat in normal use. Canvas/sidebar contrast, a filled selected row, a fine input border and a soft user bubble establish hierarchy. The unified composer gains a restrained one-pixel focus ring; it is not a raised card. Native call dialogs alone use a diffuse shadow and dimmed backdrop. The mobile navigation drawer uses a backdrop. Streamlit retains its framework-owned overlay treatment.

The landscape is removed from both primary surfaces: the unified markup has no landscape element, and the final Streamlit override hides its decorative pseudo-element. `frontend/assets/mindsync-landscape.webp`, its generation sidecar and the embedded asset remain available in the project; their presence does not make landscape treatment part of the active design system.

**The Flat Reading Rule.** Keep unified assistant answers on the plain canvas; reserve filled surfaces for input, user turns, functional feedback and dialogs.

## Shapes

Controls use gently curved corners, navigation and fields use the navigation radius, and the composer keeps the broad composer radius. The send and microphone controls are circular. Unified user messages use the user-message radius; ordinary assistant turns have no container. Active-call turns use the disclosure radius and call dialogs use the panel radius. The native Streamlit message and comparison radii remain separate variants. Fine borders and rules replace nested cards.

## Components

### Sidebar and navigation

The wordmark pairs the static inline SVG enso with MindSync text. Unified navigation rows have icons, visible text and a filled selected state with `aria-current="page"`. New chat clears the displayed conversation and focuses the composer. Recent-chat titles open an existing conversation; the selected title receives the same wash. Settings stays at the bottom of the sidebar with three inline SVG dots. An incoming call can add a small rust dot beside AI Mentor. Section navigation does not enable a permission.

The native Streamlit sidebar holds New chat, the mentor link, Vitals & history and Settings, followed by current-chat snippets and the fictional-profile label. It retains native Material icon rendering and interaction semantics. This runtime does not duplicate the unified chat-history interface.

### Buttons and composer

Unified primary and secondary buttons have a (44px) minimum height, control corners and short background transitions. The primary uses brown/warm-white; the secondary is transparent with a quiet border. The circular send and microphone buttons are (44px) with accessible names. The composer has a visible border, paper fill and broad corners. Its textarea has a programmatic label; placeholder text is not its only name. Enter sends, Shift+Enter inserts a line break, and composing an IME sequence does not send. Sending displays Thinking status and disables conflicting new-chat/send actions.

The unified composer uses a visible focus-within border and ring, with no extra textarea outline. Other unified controls use a (2px) source-brown outline and (3px) offset. Streamlit retains its (3px) rust outline and native form controls. Unified disabled controls use (0.5) opacity and a not-allowed cursor. Its general inputs have at least (42px) height.

Streamlit retains the labelled (112px) textarea with explicit Compare answers and Send message actions. Compare requires its separate health-context permission and live-provider readiness. Its brown send action remains a labelled pill. The missing permission and provider state remain explainable in Settings or the adjacent app feedback.

### Conversation and evidence

Unified assistant answers are plain paragraphs with a small role label. User turns sit at the right in a soft rounded bubble, capped at (90%) of the reading width. Sources and checked-information disclosures remain attached to the answer. A failed response receives a bounded error treatment and an explicit failure explanation. Long message text wraps within the reading column. Loading, connection and backend labels communicate actual state.

Streamlit retains native role/avatar affordances, user tint and near-opaque assistant reading surfaces. Its explicit comparison contains exactly two labelled responses, **Without health context** and **With relevant health context**, with their own source/tool/provider details. Provider or evidence differences remain visible; styling does not imply one answer is better. Comparison replaces the visible conversation until the next message/reset clears it.

### Optional mentor, vitals and Settings

AI Mentor contains calling/monitoring status, an optional voice action, the illustrative stress summary and trend. Baseline observations and call history use disclosures. The stress trend uses only usable recorded observations, a (0–100) axis, rust line/points, date labels and a dashed configured threshold. Its empty state explains absent samples. Coverage is not a probability of stress. Missing/stale data remains unavailable rather than becoming a zero or calm category.

Vitals shows simulated values, units and freshness in ruled rows. An optional wellness check-in is collapsed inside a disclosure and disabled while monitoring is off. Viewing vitals or editing the original simulator does not grant monitoring or model health access. The native simulator keeps the fictional profile, scenario editor, recent sleep and Stress Level qualification; its sleep chart preserves units, dates and baseline.

Settings uses labelled fieldsets for monitoring/context, proactive calls, stress triggers and personalization/voice. Data and calling permissions start off; availability starts on and grants no access by itself. The single automatic-remembering opt-in permits selective extraction of explicit preferences, goals and events. Full conversation retention remains a separate opt-in. Otherwise recent turns are temporary. There is no Memory navigation item or manual note-entry form. Saved details are reviewed/deleted inside a nested Settings disclosure, even when automatic remembering is off. Deletion labels distinguish saved details/conversations from all profile mentor data, and native confirmation protects the bulk actions. `PRODUCT.md` defines the exact extraction and storage boundaries.

### Calls, voice and delivery

The native incoming dialog offers Answer with voice, Answer with text, Snooze 15 min and Decline. Its microphone explanation stays visible; Escape declines. The active dialog retains AI identity, call state, End call, mute/enable voice, interrupt, functional microphone bars, a scrollable transcript and labelled text fallback. Escape ends the active call. The dialog is (620px) wide, bounded by viewport minus (28px) and (92dvh). Incoming actions remain two columns; mobile padding decreases. The active transcript is bounded at (36dvh).

Voice requires a deliberate action, platform support and microphone permission. The browser may use remote recognition; MindSync does not record audio. Hiding the page stops the microphone. Optional notifications are managed inside Settings, require server/browser/OS support and permission, and never imply telephone delivery. Saved settings, navigation and incoming dialogs do not silently activate the microphone. Errors are also shown inside an active dialog.

### Motion and assets

Short background feedback and the functional microphone meter are the only custom transitions. The unified control transition is (160ms ease-out); native chat controls retain (180ms ease-out), and the voice meter uses (100ms ease-out). Reduced motion removes transitions and animations while state text remains available. There is no decorative entrance or looping motif.

The licensed embedded Lora font and static enso remain active identity assets. The previous landscape and provenance remain archived project assets. The final source and sidebar review captures establish the documented layout; they do not certify clinical validity, physical speech/OS notification delivery or whole-interface accessibility conformance. Sidecar snippets are self-contained visual samples, not replacements for runtime behavior.

## Do's and Don'ts

### Do:

- **Do** use the plain warm canvas, darker sidebar and brown action roles recorded in the frontmatter.
- **Do** keep conversation and composer central, with secondary functions in left navigation or disclosures.
- **Do** preserve visible navigation labels, programmatic input names, keyboard focus and native disabled states.
- **Do** keep sources, units, qualifications and missing-data explanations opaque and readable.
- **Do** keep personalization, full transcript retention, monitoring, health context and calling as separate explicit choices.
- **Do** retain saved-detail review/deletion inside Settings and labelled text fallback in calls.
- **Do** preserve simulated-data provenance, comparison labels and visible live-provider failures.
- **Do** retain licensed font and archived artwork provenance files.

### Don't:

- **Don't** restore the decorative landscape, front-facing Memory page or welcome panel grid to the primary surfaces.
- **Don't** copy OpenAI branding; use MindSync's warm palette, Lora and enso identity.
- **Don't** surround ordinary unified assistant answers with decorative cards or add ornamental motion.
- **Don't** let navigation, inspecting vitals or a check-in silently grant permissions or start the microphone.
- **Don't** imply every conversation is permanently saved when transcript retention is off.
- **Don't** turn missing stress observations into a zero/calm score or present a prototype threshold as clinical evidence.
- **Don't** treat generated sidecar ramps as approved application colors or screenshots as accessibility/clinical certification.
