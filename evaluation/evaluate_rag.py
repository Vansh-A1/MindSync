"""Compare three retrievers against explicitly reviewed, provisional relevance labels."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mindsync.rag.index import corpus_signature
from mindsync.rag.ingest import KNOWLEDGE_DIR, PROJECT_ROOT, atomic_text
from mindsync.rag.retrieval import get_retriever, validate_citation
from mindsync.rag.schemas import RagError


def ranking_metrics(retrieved: list[str], relevant: set[str]) -> dict:
    """Macro metrics over positive queries; missing precision slots count as misses.

    MRR uses the full returned ranking (up to the corpus size, max 100).
    No-evidence cases are scored separately with abstention accuracy.
    """
    if not relevant:
        return {"recall_at_3": None, "recall_at_5": None, "precision_at_3": None,
                "reciprocal_rank": None, "correct_abstention": not retrieved}
    rank = next((rank for rank, item in enumerate(retrieved, 1) if item in relevant), None)
    return {"recall_at_3": len(set(retrieved[:3]) & relevant) / len(relevant),
            "recall_at_5": len(set(retrieved[:5]) & relevant) / len(relevant),
            "precision_at_3": len(set(retrieved[:3]) & relevant) / 3,
            "reciprocal_rank": 1 / rank if rank else 0.0,
            "correct_abstention": None}


def evaluate(retriever, dataset: dict) -> dict:
    if dataset["corpus"] != corpus_signature(retriever.index.knowledge):
        raise ValueError("Evaluation labels refer to a different corpus; review and relabel changes")
    cases = dataset["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Evaluation cases must have unique IDs")
    for case in cases:
        if not set(case["relevant_chunk_ids"]) <= retriever.passages.keys():
            raise ValueError(f"Unknown relevance labels in {case['id']}")
    report = {"created_at": datetime.now(timezone.utc).isoformat(),
              "label_status": dataset["label_status"], "human_review_required": True,
              "corpus": dataset["corpus"], "encoder": retriever.encoder.fingerprint,
              "retrieval_config": vars(retriever.config), "case_count": len(cases),
              "metrics_definition": {
                  "ranking": "Macro averages on positive cases; failures contribute zero. Precision divides by 3 even if fewer hits.",
                  "mrr": "Reciprocal rank of first relevant hit in the full returned ranking (max 100).",
                  "citation_validity": "Valid returned citations / all returned citations across the full rankings; null if no hits.",
                  "latency": "Warm retrieval wall time, including freshness and citation checks, excluding model/index startup.",
                  "abstention": "Fraction of negative cases returning no evidence, with no runtime error.",
              }, "methods": {}}
    for method in ("bm25", "dense", "hybrid"):
        rows, total_citations, valid_citations = [], 0, 0
        for case in cases:
            start = time.perf_counter()
            error, invalid = None, []
            try:
                evidence = retriever.search(case["query"], min(100, len(retriever.passages)), method=method)
                for chunk in evidence:
                    total_citations += 1
                    try:
                        validate_citation(chunk, retriever.passages, retriever.index.sources)
                        valid_citations += 1
                    except RagError as exc:
                        invalid.append(str(exc))
            except (RagError, ValueError) as exc:
                evidence, error = [], str(exc)
            elapsed_ms = (time.perf_counter() - start) * 1000
            ids = [hit.chunk_id for hit in evidence]
            metrics = ranking_metrics(ids, set(case["relevant_chunk_ids"]))
            if error and not case["relevant_chunk_ids"]:
                metrics["correct_abstention"] = False
            rows.append({"id": case["id"], "query": case["query"],
                         "relevant_chunk_ids": case["relevant_chunk_ids"], **metrics,
                         "citation_validity": (len(evidence) - len(invalid)) / len(evidence) if evidence else None,
                         "citation_errors": invalid, "latency_ms": elapsed_ms, "error": error,
                         "retrieved_chunk_ids": ids,
                         "top_hits": [{"chunk_id": hit.chunk_id, "source_id": hit.source_id,
                                       "title": hit.title, "section": hit.section, "url": hit.url,
                                       "score": hit.score, "preview": hit.text[:400]}
                                      for hit in evidence[:5]]})
        positives = [r for r in rows if r["relevant_chunk_ids"]]
        negatives = [r for r in rows if not r["relevant_chunk_ids"]]
        aggregate = {key: statistics.mean(row[key] for row in positives) if positives else None
                     for key in ("recall_at_3", "recall_at_5", "precision_at_3", "reciprocal_rank")}
        aggregate["mrr"] = aggregate.pop("reciprocal_rank")
        aggregate.update(citation_validity=valid_citations / total_citations if total_citations else None,
                         average_latency_ms=statistics.mean(row["latency_ms"] for row in rows),
                         query_failure_count=sum(row["error"] is not None for row in rows),
                         citation_failure_count=sum(len(row["citation_errors"]) for row in rows),
                         positive_query_count=len(positives), negative_query_count=len(negatives),
                         abstention_accuracy=statistics.mean(row["correct_abstention"] for row in negatives) if negatives else None)
        report["methods"][method] = {"aggregate": aggregate, "queries": rows}
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "evaluation/rag_tests.json")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "evaluation/results")
    parser.add_argument("--knowledge-dir", type=Path, default=KNOWLEDGE_DIR)
    parser.add_argument("--index-dir", type=Path, default=PROJECT_ROOT / "runtime/rag_index")
    parser.add_argument("--device", choices=("cpu", "auto", "cuda"), default="auto")
    parser.add_argument("--show-top", type=int, choices=range(0, 6), default=3)
    args = parser.parse_args(argv)
    try:
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        start = time.perf_counter()
        retriever = get_retriever(args.knowledge_dir, args.index_dir, args.device)
        retriever.encoder.encode(["wellbeing"])
        startup_ms = (time.perf_counter() - start) * 1000
        report = evaluate(retriever, dataset)
        report["startup_ms"] = startup_ms
        report["environment"] = {"python": sys.version.split()[0], "device_requested": args.device,
                                  "packages": {name: importlib.metadata.version(name) for name in
                                               ("sentence-transformers", "torch", "numpy", "rank-bm25")}}
        args.output_dir.mkdir(parents=True, exist_ok=True)
        atomic_text(args.output_dir / "rag_results.json", json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        with (args.output_dir / "rag_results.csv").open("w", newline="", encoding="utf-8") as stream:
            fields = ["method", "id", "query", "recall_at_3", "recall_at_5", "precision_at_3",
                      "reciprocal_rank", "citation_validity", "correct_abstention", "latency_ms", "error"]
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for method, result in report["methods"].items():
                for row in result["queries"]:
                    writer.writerow({field: method if field == "method" else row[field] for field in fields})
        print(f"Labels: {report['label_status']} — independent human review remains required.")
        print("method    recall@3 recall@5 precision@3 MRR    citations latency_ms failures abstention")
        for method, result in report["methods"].items():
            a = result["aggregate"]
            print(f"{method:9} {a['recall_at_3']:.3f}    {a['recall_at_5']:.3f}    {a['precision_at_3']:.3f}       "
                  f"{a['mrr']:.3f}  {a['citation_validity'] or 0:.3f}     {a['average_latency_ms']:.2f}      "
                  f"{a['query_failure_count']}        {a['abstention_accuracy'] or 0:.3f}")
            if args.show_top:
                for row in result["queries"]:
                    print(f"\n[{method}/{row['id']}] {row['query']}")
                    if row["error"]:
                        print(f"  ERROR: {row['error']}")
                    elif not row["top_hits"]:
                        print("  No evidence returned.")
                    for rank, hit in enumerate(row["top_hits"][:args.show_top], 1):
                        print(f"  {rank}. {hit['chunk_id']} | {hit['section']} | {hit['score']:.6f}\n"
                              f"     {hit['url']}\n     {hit['preview']}")
        print(f"\nSaved results to {args.output_dir}")
        return int(any(r["aggregate"]["query_failure_count"] or r["aggregate"]["citation_failure_count"]
                       for r in report["methods"].values()))
    except (RagError, ValueError, KeyError, OSError) as exc:
        print(f"RAG evaluation error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
