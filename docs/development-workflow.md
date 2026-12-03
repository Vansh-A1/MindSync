# Integrated development workflow

The two-developer setup phase is complete. Full-stack takeover was authorized on 17 November 2026. Integration is on `codex/competition-integration`; both local intelligence history and fork completion work are preserved in Git ancestry. Actual shared foundation/contracts are available.

Local commits are authorized. Protected-branch merging/public deployment are outside this handoff. Review the branch before merging; never force-push or discard work. Pre-existing untracked `evaluation/PREPARATION.md` remains untouched.

Use the [README](../README.md) and [verification ledger](VERIFICATION.md). Shared contracts remain unchanged. Frozen RAG exceptions require a demonstrated defect and regression evidence. The sole integration exception replaces filesystem-root discovery for installed wheels; algorithms/corpus/configuration/labels stay unchanged.

`scripts/test_all.py` collects every module and isolates RAG tests. `--real-rag` uses cached models only. Live evaluations are explicit, paced and saved to new directories. Keep failed trials and pending human-review fields. The legacy 15-case runner is not live-model evidence.

Never commit keys, model weights, runtime indexes, databases, private notes or conversations. Demonstration artifacts use fictional data. Backend, workflow and A/B/C context mode are independent choices.
