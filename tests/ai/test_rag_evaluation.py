import importlib.util
from pathlib import Path

import pytest

from mindsync.rag.index import corpus_signature

spec = importlib.util.spec_from_file_location("evaluate_rag", Path(__file__).resolve().parents[2] / "evaluation/evaluate_rag.py")
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


def test_metric_denominators_and_mrr():
    scores = evaluation.ranking_metrics(["x", "b", "c", "a"], {"a", "b"})
    assert scores["recall_at_3"] == 0.5
    assert scores["recall_at_5"] == 1
    assert scores["precision_at_3"] == pytest.approx(1 / 3)
    assert scores["reciprocal_rank"] == 0.5
    assert evaluation.ranking_metrics(["a"], {"a"})["precision_at_3"] == pytest.approx(1 / 3)
    assert evaluation.ranking_metrics([], {"a"})["reciprocal_rank"] == 0


def test_negative_cases_are_not_perfect_recall_scores():
    result = evaluation.ranking_metrics([], set())
    assert result["correct_abstention"] is True
    assert result["recall_at_3"] is None
    assert evaluation.ranking_metrics(["x"], set())["correct_abstention"] is False


def test_evaluation_reports_all_methods(retriever):
    sleep = next(key for key, p in retriever.passages.items() if p.section == "Sleep")
    dataset = {"label_status": "synthetic_test", "corpus": corpus_signature(retriever.index.knowledge),
               "cases": [{"id": "sleep", "query": "sleep", "relevant_chunk_ids": [sleep]},
                         {"id": "negative", "query": "telescope", "relevant_chunk_ids": []}]}
    report = evaluation.evaluate(retriever, dataset)
    assert set(report["methods"]) == {"bm25", "dense", "hybrid"}
    for method in report["methods"].values():
        assert method["aggregate"]["recall_at_3"] == 1
        assert method["aggregate"]["mrr"] == 1
        assert method["aggregate"]["citation_validity"] == 1
        assert method["aggregate"]["query_failure_count"] == 0
        assert method["aggregate"]["abstention_accuracy"] == 1
    dataset["cases"][0]["relevant_chunk_ids"] = ["invented"]
    with pytest.raises(ValueError, match="Unknown relevance"):
        evaluation.evaluate(retriever, dataset)
