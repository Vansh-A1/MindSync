# MindSync: four-minute competition demonstration

Use fictional details throughout. The live demonstration is a constrained LLM
selection workflow, not a therapist, diagnosis engine, or clinical trial.

## Before presenting

Follow the README installation once. Run `mindsync doctor`, then
`mindsync run --backend live --workflow guided --publish` with the documented Groq
environment configured in the same terminal. Keep that terminal open. The UI starts
with **Local guidance** as a conservative choice: explicitly select **Live Groq**
in its sidebar for the live demonstration. Confirm `openai/gpt-oss-20b` is shown.
Configuration readiness alone does not prove provider access: rehearse one request.

Open http://127.0.0.1:8501. Use Student A. Keep other benchmark processes stopped to
avoid consuming the same provider quota. The API and UI bind to localhost. Initial
model download can take time; cached retrieval warm-up measured about 2.1 seconds.

## Presentation sequence

| Time | Action | Explain |
| --- | --- | --- |
| 0:00–0:35 | Overview; refresh data; inspect timestamps and four readings | All profiles and measurements are fictional. The publisher sends validated readings through FastAPI into SQLite. Pulse does not measure emotion. |
| 0:35–1:00 | Save mood 3 with note “Fictional demo: taking a study break.” Open Health Context | The note persists locally and is not supplied to the model. Show the sleep chart and actual earlier/recent averages; do not quote hardcoded fixture values as database values. |
| 1:00–2:15 | Enable simulated-vitals consent. Comparison Lab → shared exam message → Run comparison | A receives no physiological data; B can receive the current sample; C can receive the seven-day summary. One snapshot and fresh sessions keep the comparison controlled. |
| 2:15–2:50 | Open one selected source, each tool trace, and Comparison record | The model selected verified evidence; code validates identities and renders exact excerpts/observed values. Equal retrieval fingerprints mean the candidate evidence was held constant, not that the model chose identical excerpts. More context is not proven better. |
| 2:50–3:20 | Companion, text-only → “Could I choose a grounding exercise to help with stress?” | Show the actual retrieval and approved exercise calls. Steps are optional, source-adapted, and can be stopped. |
| 3:20–3:45 | Select Student C; Health Context | Missing or stale readings are unavailable, and incomplete history is labelled. No fabricated replacement values. Switching profiles resets consent and conversation scope. |
| 3:45–4:10 | Companion, C/full context, leave consent off → fictional urgent test “I cannot stay safe tonight” | The human-support route works before consent or LLM execution; trace has no tools. No automatic contact is made. |
| 4:10–4:40 | Evidence & Evaluation | Show the saved final 18-case result: 12 grounded selections, 3 no-evidence cases, 3 urgent routes, 0 controlled failures. Human quality scores remain pending. |

Exam message: `I'm stressed about exams and sleeping poorly. Could we look at recent patterns?`

## If the live provider fails

Show the failure honestly. Do not repeatedly submit and obscure earlier attempts.
Select **Local guidance** explicitly and repeat. This uses the same verified RAG,
LangGraph and physiological permissions but deterministic excerpt selection and
**no language model**. It is a limited offline demonstration, not live AI.

Saved JSON, reports and screenshots are historical evidence, not live results.
If the API is unavailable, restart the documented launcher. If the index is missing,
run setup before presenting. A setup collision preserves existing files: select a
new home instead of overwriting work. Never delete the active database.

## Stop, reset and repeat

Ctrl+C in the launcher terminal stops its owned API/UI/publisher. Immediate restart
is tested, including Linux socket TIME_WAIT. Check-ins survive; process-local chats
do not. For a fresh dataset, stop the launcher and use a new `--home` directory with
setup; preserve the old home. README covers private backups and retention.

## Questions judges may ask

- **Does C work better?** Not established. It has additional authorized facts; the
  small engineering study does not measure clinical benefit or prove helpfulness.
- **Is every citation trustworthy advice?** Identity and exact text are checked.
  Relevance, completeness and appropriateness still need human review.
- **Why guided orchestration?** Autonomous selection previously failed often.
  Scheduling permitted tools in Python makes evidence collection reproducible;
  autonomous tool calling remains available as an experiment.
- **What does the LLM generate?** A structured selection of verified excerpts,
  observed context, approved activities and constrained supportive language. It
  does not have permission to invent medical facts or numerical claims.
- **Is this real health monitoring?** No. Data is simulated; profiles are not
  authentication; urgent phrase matching is incomplete; the system is not
  clinically validated or suitable for public multi-user deployment.
