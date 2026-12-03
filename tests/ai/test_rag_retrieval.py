import json

import numpy as np
import pytest

from conftest import FakeEncoder
from mindsync.rag.index import build_index, load_index
from mindsync.rag.retrieval import reciprocal_rank_fusion, tokenize
from mindsync.rag.schemas import IndexError, StaleIndexError, digest


def test_index_build_reload_and_reuse(corpus):
    knowledge, index_dir, _, passages = corpus
    encoder = FakeEncoder()
    assert build_index(knowledge, index_dir, encoder)
    loaded = load_index(knowledge, index_dir, encoder)
    assert list(loaded.passages) == passages
    assert loaded.vectors.shape == (5, 6)
    assert not loaded.vectors.flags.writeable
    assert not build_index(knowledge, index_dir, encoder)
    assert encoder.calls == 1


@pytest.mark.parametrize("method", ["bm25", "dense", "hybrid"])
def test_retrieval_methods_return_expected_evidence(retriever, method):
    results = retriever.search("sleep at night", method=method)
    assert results and results[0].section == "Sleep"
    assert len({r.chunk_id for r in results}) == len(results)
    assert all(r.score > 0 and r.method == method for r in results)


def test_bm25_does_not_invoke_embeddings(retriever):
    calls = retriever.encoder.calls
    retriever.search("sleep", method="bm25")
    assert retriever.encoder.calls == calls


@pytest.mark.parametrize("top_k", [1, 2, 4, 10])
def test_top_k(retriever, top_k):
    results = retriever.search("sleep worry professional grounding routine", top_k)
    assert len(results) == min(5, top_k)


def test_rrf_uses_ranks_and_deduplicates():
    result = reciprocal_rank_fusion([["a", "b", "a"], ["b", "c"]], 60)
    assert result["a"] == pytest.approx(1 / 61)
    assert result["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert result["c"] == pytest.approx(1 / 62)
    assert result["b"] > result["a"]


def test_tokenization_consistent():
    assert tokenize("How can I manage WORRY, sleep & stress?") == ["manage", "worry", "sleep", "stress"]


@pytest.mark.parametrize("filename", ["sources.json", "passages.jsonl"])
def test_changed_corpus_is_stale(retriever, filename):
    path = retriever.index.knowledge / filename
    path.write_text(path.read_text() + "\n")
    with pytest.raises(StaleIndexError):
        retriever.search("sleep")
    with pytest.raises(StaleIndexError):
        load_index(retriever.index.knowledge, retriever.index.root, retriever.encoder)


def test_model_configuration_change_is_stale(retriever):
    class DifferentEncoder(FakeEncoder):
        @property
        def fingerprint(self):
            return super().fingerprint | {"revision": "2"}
    with pytest.raises(StaleIndexError):
        load_index(retriever.index.knowledge, retriever.index.root, DifferentEncoder())


def test_truncated_embedding_file_rejected(retriever):
    path = retriever.index.directory / "embeddings.npy"
    path.write_bytes(path.read_bytes()[:80])
    with pytest.raises(IndexError, match="integrity"):
        retriever.search("sleep")
    with pytest.raises(IndexError, match="hash mismatch"):
        load_index(retriever.index.knowledge, retriever.index.root, retriever.encoder)


@pytest.mark.parametrize("shape", [(4, 6), (5, 7)])
def test_embedding_dimension_and_count_validation(retriever, shape):
    directory = retriever.index.directory
    np.save(directory / "embeddings.npy", np.ones(shape, dtype=np.float32), allow_pickle=False)
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["files"]["embeddings.npy"] = digest((directory / "embeddings.npy").read_bytes())
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(IndexError, match="dimensions/chunk counts"):
        load_index(retriever.index.knowledge, retriever.index.root, retriever.encoder)


def test_missing_index_clear_error(corpus):
    knowledge, index_dir, _, _ = corpus
    with pytest.raises(IndexError, match="python -m mindsync.rag.ingest"):
        load_index(knowledge, index_dir, FakeEncoder())


def test_index_generation_path_traversal_rejected(corpus):
    knowledge, index_dir, _, _ = corpus
    index_dir.mkdir()
    (index_dir / "CURRENT").write_text("../../elsewhere")
    with pytest.raises(IndexError, match="pointer"):
        load_index(knowledge, index_dir, FakeEncoder())


@pytest.mark.parametrize("vector", [np.zeros((1, 6)), np.full((1, 6), np.nan), np.ones((1, 2))])
def test_bad_query_embeddings_are_errors_not_empty_evidence(retriever, monkeypatch, vector):
    monkeypatch.setattr(retriever.encoder, "encode", lambda _: vector)
    with pytest.raises(IndexError, match="Invalid query embedding"):
        retriever.search("sleep")


@pytest.mark.parametrize("value", [0.0, float("nan"), 2.0])
def test_invalid_persisted_vector_values(retriever, value):
    directory = retriever.index.directory
    np.save(directory / "embeddings.npy", np.full((5, 6), value, dtype=np.float32), allow_pickle=False)
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["files"]["embeddings.npy"] = digest((directory / "embeddings.npy").read_bytes())
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(IndexError, match="finite|normalized"):
        load_index(retriever.index.knowledge, retriever.index.root, retriever.encoder)
