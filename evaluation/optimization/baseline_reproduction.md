# Baseline reproduction

Baseline commit: `47ae1f8`. Reproduced before retrieval changes on 16 November 2026, using the existing verified corpus, cached pinned MiniLM model and CPU index.

| Method | Recall@3 | Recall@5 | Precision@3 | Full-ranking MRR |
| --- | ---: | ---: | ---: | ---: |
| bm25 | 0.3542 | 0.4167 | 0.3056 | 0.6171 |
| dense | 0.5167 | 0.6042 | 0.4167 | 0.7326 |
| hybrid | 0.5333 | 0.6417 | 0.4444 | 0.7292 |

All supplied rounded values reproduced exactly. Seven indexed documents, 40 chunks, 16 questions (12 positive / 4 negative), and 40 positive chunk judgments. All expected IDs are present. Zero query or citation-validation errors.

Original metric audit: recall is macro-averaged over positive queries; precision divides by k even when fewer hits are returned. Historical MRR has no cutoff. New comparisons report MRR@10: BM25 changes from 0.6171 full-ranking MRR to 0.6111 MRR@10 because one first relevant result is below rank 10. This is a definition change, not a performance regression. Negative queries are scored separately.

Original `rag_tests.json`, `results/rag_results.json`, `results/rag_results.csv`, registry, passages and reviewed sections match the SHA-256 values frozen in [baseline_lock.json](baseline_lock.json). Original outputs were not overwritten.

Reproduction: `PYTHONPATH=src HF_HUB_OFFLINE=1 runtime/dev2-venv/bin/python evaluation/evaluate_rag.py --device cpu --show-top 0 --output-dir runtime/baseline-check`. Set `RAG_RERANK_ENABLED=false` first.
