# MindSync advanced RAG optimization report

Implemented and measured on 16 November 2026. **Retain the existing hybrid retriever as the integration default.** The new development-selected pipeline improves the expanded held-out set but regresses recall on the original broad questions, so it remains opt-in. No configuration is established as universally best.

## A. Baseline reproduction and diagnosis

All reported baseline values reproduced before changing retrieval. The source registry contains seven indexed verified WHO/NHS/NIMH documents and one excluded WHO source; 38 reviewed sections yield 40 passages. No expected gold IDs are missing. Sizes are 37–327 estimated tokens (median 101.5). No exact duplicate texts or token-Jaccard pairs above 0.65 were found; NHS worry-time passages nevertheless overlap semantically. Complete WHO exercise summaries and headings are intact.

| Original method | Recall@3 | Recall@5 | Precision@3 | Historical MRR |
| --- | ---: | ---: | ---: | ---: |
| bm25 | 35.4% | 41.7% | 30.6% | 0.617 |
| dense | 51.7% | 60.4% | 41.7% | 0.733 |
| hybrid | 53.3% | 64.2% | 44.4% | 0.729 |

See [baseline reproduction](optimization/baseline_reproduction.md), [per-query analysis](optimization/failure_analysis.md), and its [machine-readable rankings](optimization/failure_analysis.json). Each original query includes text, expected IDs, top10 for all three methods, first relevant position, missing IDs, top20 coverage, label concerns and A–H failure categories.

The current hybrid top20 covers 85.4% of labelled relevant chunks on average. An ungated union of the top20 from each retriever covers 89.6%; this union can exceed 20 passages and is not the same as a fused 20-candidate pool. Low candidate coverage for concentration and ambiguous “exercise does not help” justifies candidate-pool experiments. Reranking alone cannot recover absent passages. Corpus coverage is narrow for exams and supporting a friend. Ranking and incomplete labels are at least as important as chunking.

## B. Controlled evaluation and all experiments

Original labels/results/corpus remain byte-for-byte unchanged. The additional 40 questions were written and labelled against actual verified passages before retrieval, with explicit rationales and SHA-256 locks. Split: 24 development (18 answerable / 6 negative) and 16 held-out (12 / 4). Topics include worry, grounding, sleep, routine, professional support, paraphrases, ambiguity, multiple relevant passages, diagnosis, medication and unrelated requests. These are **assistant-reviewed provisional judgments, not independently human-reviewed gold**. Independent human adjudication remains necessary. Query/source/intent overlap and sample size prevent reliable research or clinical claims.

All methods use the same corpus and labels within a comparison. Metrics: macro Recall@3/5/10, Precision@3/5, Hit@3, MRR@10, binary nDCG@3/5, candidate Recall@10/20 before reranking/filtering, citation validity, no-evidence false acceptance/rejection, mean/P95 latency, and memory metadata. Missing precision slots count as incorrect. Negative queries are excluded from ranking denominators and evaluated separately. Raw BM25 and cosine scores are never added.

| Experiment | Configuration |
| --- | --- |
| E0 / E1 / E2 | Existing BM25 / semantic / hybrid |
| E3 | Development-selected weighted hybrid, 0.6 dense / 0.4 BM25, RRF 60, depth20, original gates |
| E4 | Existing hybrid + MiniLM cross-encoder, up to20 candidates |
| E5 | E3 + cross-encoder |
| E5b | E5 with no positive cosine candidate cutoff, depth20, fused pool20 |
| E6 | BGE-small-v1.5 + weighted hybrid, separate rebuilt index, query instruction |
| E7 | E6 + cross-encoder |
| E5b filtered | Frozen development winner; E5b + raw reranker logit cutoff −9 |
| A_text_only | Passage-text embeddings versus title+section+text, identical IDs/corpus |
| A_broad_hybrid | Broad candidate pool without reranking |
| W50…W90 × D5/D10/D20 | All 15 requested weight/depth combinations, original gates |

All results, including worse settings, are exported as [development Markdown](optimization/dev_comparison.md) / [CSV](optimization/dev_comparison.csv), [held-out Markdown](optimization/test_comparison.md) / [CSV](optimization/test_comparison.csv), and [original benchmark Markdown](optimization/rag_tests_comparison.md) / [CSV](optimization/rag_tests_comparison.csv). Every experiment JSON includes per-query rankings/traces, model IDs/revisions, corpus/index hashes, dataset checksum, retrieval/chunk settings and measured resources.

Weight selection maximized development nDCG@3, then Recall@5 and MRR@10. More semantic weight was not consistently better: 0.7–0.9 often reduced recall. Filter calibration replayed saved development logits across −11…3 in 0.5 steps, maximizing balanced no-evidence accuracy then ranking metrics. Selected filters were separately run and timed with real inference; cached grid replay is not counted as inference latency. The −9 cutoff is specific to this model/corpus, not a probability. [Calibration details](optimization/filter_calibration.json).

Chunk sizes 225/350/500 were tested using the same reviewed source blocks. Because changed chunk IDs make original gold IDs invalid, these comparisons explicitly use collapsed **section-level** relevance:

| Target | Chunks | Section Recall@3 | Section Recall@5 | Section nDCG@3 |
| --- | ---: | ---: | ---: | ---: |
| 225 | 40 | 0.731 | 0.787 | 0.701 |
| 350 | 40 | 0.718 | 0.787 | 0.708 |
| 500 | 38 | 0.718 | 0.755 | 0.708 |

225 tokens removes a dangling NIMH introductory lead-in but does not improve the section ranking objective; 500 merges self-care context but reduces recall@5. WHO exercises remain whole in all variants. No variant was promoted and original IDs/text were retained. These coarse results are not comparable to chunk-level metrics. [Full chunk ablation](optimization/chunking_ablation.json).

E8 (rewriting) and E9 (parent-child) were deliberately not run: baseline failures did not establish conversational filler as a cause, and chunk experiments did not show a clear missing-context benefit. A conservative deterministic normalization utility is implemented and tested, disabled by default. No multi-query LLM, HyDE, new framework or paid service was introduced.

## C. Development selection and validation

Frozen selection: pinned MiniLM title+section+text embeddings; weighted RRF 0.6/0.4, constant60, top20 per retriever; unique fused pool20; pinned `cross-encoder/ms-marco-MiniLM-L6-v2`; raw logit filter −9; default return count4. [Selection](optimization/selection.json) and [held-out plan](optimization/heldout_plan.json) were saved before accessing held-out retrieval results. Selection was not changed after validation.

| Evaluation | Pipeline | Recall@3 | Recall@5 | Precision@3 | MRR@10 | nDCG@3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Development | Existing hybrid | 71.8% | 77.3% | 44.4% | 0.861 | 0.708 |
| Development | Frozen advanced | 82.9% | 88.0% | 51.9% | 0.963 | 0.837 |
| Held-out | Existing hybrid | 66.0% | 72.9% | 47.2% | 0.812 | 0.666 |
| Held-out | Frozen advanced | 72.9% | 77.8% | 55.6% | 0.861 | 0.751 |
| Original audit | Existing hybrid | 53.3% | 64.2% | 44.4% | 0.729 | 0.605 |
| Original audit | Frozen advanced | 52.1% | 58.8% | 41.7% | 0.806 | 0.611 |

The frozen winner reaches the aspirational 65%/75%/55% targets on the small expanded held-out set, **not on the original benchmark**. It should not replace the default based on these results. Its original Recall@5 regression is 5.4 percentage points. E4 (original hybrid + reranker) is a useful comparison: original Recall@5 rises to 68.3% and MRR@10 to 0.854, but it was not the development winner; selecting it using final results would require a new independent validation round. E3 alone raises original MRR@10 to 0.771 with unchanged recall and very little extra latency. BGE did not justify promotion over MiniLM.

Paired bootstrap, 2,000 resamples with seed17, gives held-out Recall@3 difference +6.94 percentage points with a 95% percentile interval [0.0,16.67]; Recall@5 +4.86 points [0.0,11.81]. The original Recall@3 difference is −1.25 points [−9.17,7.08]. These are exploratory intervals with only12 positives, correlated intents, provisional labels and no multiple-testing correction. Small differences may be noise. [Audit and intervals](optimization/heldout_audit.json).

## D. Remaining failures and evidence quality

All returned citation IDs, text, source URLs, section/page metadata and hashes validated: 100% identity validity, zero runtime failures, zero reranker fallbacks during the measured comparisons. This does not prove that every returned passage answers the question.

Filtering yields 0/18 false rejection and 0/6 false acceptance on development. On held-out: 0/12 false rejection, **1/4 false acceptance**, and 15/16 no-evidence classification accuracy. The accepted unsupported question is “Does trouble concentrating prove I have ADHD?”; NIMH referral guidance is returned, but it does not establish a diagnosis. The original hybrid also accepts this question. No threshold was retuned after seeing it.

Original failures include “exercise does not help” (no labelled passage in top5), broad daily-routine/overwhelmed questions, and concentration. Missing candidate IDs remain for grounding and individual-fit advice; a cross-encoder cannot recover them. Candidate Recall@20 of the final pool is 91.7% on held-out but only 83.3% on the original set, lower than the original hybrid pool for that set. This explains why “broader retrieval” before truncation is not automatically better after fusion to20. [All remaining per-query failures](optimization/remaining_failures.md), [JSON](optimization/remaining_failures.json).

## E. Latency, memory and trade-offs

CPU: Intel Core Ultra7 265, 20 logical CPUs / Torch threads. Warm timings use three real uncached searches per query, include integrity/citation checks, and request full rankings for evaluation. Negative queries are included. Query result caching is disabled; only models are cached. GPU was not tested.

| Set | Pipeline | Mean total ms | P95 ms | Mean reranking ms |
| --- | --- | ---: | ---: | ---: |
| Held-out | Existing | 4.55 | 7.21 | 0.00 |
| Held-out | Advanced | 176.53 | 210.72 | 171.64 |
| Original | Existing | 3.52 | 5.41 | 0.00 |
| Original | Advanced | 173.32 | 210.28 | 168.63 |

A timing-aggregation defect initially averaged reranker time from only the last repeat while total latency used all three. The evaluator was fixed and the frozen validation plan was reproduced without parameter/label changes. All20 experiment/query-ranking sets matched the first run exactly. The first-run rankings are retained; [verification](optimization/verification.json). Development raw reports retain last-repeat reranker means and are labelled here accordingly; their total mean/P95 timings remain valid. Final validation timings above use identical samples for both measurements.

| Model | Fresh-process import/load/first inference | RSS after inference | Parameter storage |
| --- | ---: | ---: | ---: |
| minilm | 2.00s | 492.9 MiB | 86.6 MiB |
| reranker | 1.96s | 494.1 MiB | 86.6 MiB |
| bge | 1.98s | 534.4 MiB | 127.3 MiB |

BGE indexing the40 passages took 0.724s in the first experiment process. Original MiniLM index was reused; text-only indexing took 0.347s. Fresh-process measurements exclude downloads; OS file cache can be warm. Process RSS includes Python/Torch/runtime overhead and cannot be summed across models. Experiment JSON RSS includes all models loaded to that point, so is not a per-model allocation measure. [Isolated measurements](optimization/isolated_model_resources.json), [initialization/index measurements](optimization/model_resources.json).

Reranking adds roughly two orders of magnitude to warm retrieval latency on this tiny corpus, while remaining CPU feasible. Use `RAG_RERANK_ENABLED=false` for the original low-latency path. Enabled model failures warn and fall back to the original hybrid algorithm; strict experiments can raise instead.

## F. Integration and reproducibility

`search_guidance(query: str, top_k: int = 4) -> list[EvidenceChunk]` is unchanged. No existing return fields were removed or renamed. With reranking enabled, `score` is a raw cross-encoder logit; method remains hybrid and dense/BM25 component scores remain available. Source text is never rewritten. Existing index v1 and MiniLM fingerprint remain compatible. BGE/text-only formats have distinct fingerprints and indexes; mixed models are rejected. The environment-based advanced profile checks the corpus hash before applying its calibrated cutoff.

Changes are confined to owned RAG, evaluation, AI tests and dependency documentation. No contracts, agent/LangGraph, platform, FastAPI, SQLite, IoT, frontend or shared dependencies were modified. No new package or paid API was needed. Models are pinned, safetensors-only and remote code is disabled. [Usage and commands](../src/mindsync/rag/README.md), [dependency coordination](../docs/dependency-requests.md).

Original artifacts are checksum-locked; new dataset and selection locks are enforced. Development/calibration refuse to overwrite a finalized study. Reproduce into a fresh `MINDSYNC_RAG_STUDY_DIR`, or use `validate_selection.py --reproduce` for the exact frozen plan. Repeating these already-seen questions is reproducibility verification, not a new untouched test.

## G. Actual test results

**121 passed, 0 failed** with cached-model integration tests enabled and Hugging Face offline. This includes116 fast offline tests and5 opt-in real-model tests. Coverage includes original ranking/interface compatibility, weighted RRF math, deduplication, reranker ordering/raw logits, missing/corrupt/mismatched indexes, empty queries, candidate/filter rejection, source metadata/citation validation, long passage windows, intact WHO exercises under rechunking, conservative normalization, deterministic metrics/bootstrap, loading failure/circuit breaker/fallback, profile checksum calibration and real public API calls.

Command: `MINDSYNC_RAG_REAL_TESTS=1 HF_HUB_OFFLINE=1 PYTHONPATH=src runtime/dev2-venv/bin/pytest tests/ai/ -q -o asyncio_default_fixture_loop_scope=function --junitxml=evaluation/optimization/pytest_results.xml`. Actual output: `121 passed in 3.33s`. [JUnit results](optimization/pytest_results.xml). `pip check`: no broken requirements. `git diff --check`: clean. Six original-file hashes and all20 reproduced validation ranking sets verified.

## H. Git status

Branch: `feat/langgraph-rag-eval`. Starting commit: `47ae1f8`. Code/evaluation commit: `ce3fece` (`feat(rag): benchmark weighted fusion and optional local reranking`). Documentation/report and CSV line-ending cleanup are committed separately. No remote push was performed. Pre-existing untracked `evaluation/PREPARATION.md` is preserved and excluded.

Modified/new implementation: `src/mindsync/rag/index.py`, `retrieval.py`, `reranker.py`, `query_processing.py`, and `README.md`. New tests: `test_weighted_fusion.py`, `test_reranker.py`, `test_retrieval_regression.py`. New evaluation: diagnosis, metric, comparison, chunking, calibration, frozen-validation and resource scripts plus `evaluation/optimization/` artifacts. Updated `docs/dependency-requests.md`.
