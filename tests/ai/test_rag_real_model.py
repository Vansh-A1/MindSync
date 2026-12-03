"""Opt-in integration tests: requires a built corpus/index and cached MiniLM.

Run MINDSYNC_RAG_REAL_TESTS=1 pytest tests/ai/test_rag_real_model.py -q.
No LLM key and no network access are needed once the model/index are built.
"""

import os
import sys

import numpy as np
import pytest

from mindsync.rag.index import MiniLMEncoder
from mindsync.rag.retrieval import get_retriever, search_guidance, validate_citation

pytestmark = pytest.mark.skipif(os.environ.get("MINDSYNC_RAG_REAL_TESTS") != "1",
                                reason="Opt in after building the local MiniLM index")


def test_public_search_real_index_and_citations(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    evidence = search_guidance("How can grounding help with stress?", 4)
    assert evidence[0].source_id == "who-stress-guide"
    assert evidence[0].page == 124
    retriever = get_retriever()
    for hit in evidence:
        validate_citation(hit, retriever.passages, retriever.index.sources)
    assert "langgraph" not in sys.modules
    assert "mindsync.platform" not in sys.modules


def test_real_unrelated_query_abstention():
    assert search_guidance("How do I put a Python thread to sleep?") == []


def test_model_is_reused_and_long_text_is_not_truncated(monkeypatch):
    encoder = MiniLMEncoder(device="cpu", local_files_only=True)
    model = encoder._model()
    assert MiniLMEncoder(device="cpu", local_files_only=True)._model() is model
    original_encode = model.encode
    seen = []
    def record_windows(texts, **kwargs):
        seen.extend(texts)
        return original_encode(texts, **kwargs)
    monkeypatch.setattr(model, "encode", record_windows)
    text = "Gardening involves tending plants and flowers. " * 100 + "Final unique sentence about grounding."
    vectors = encoder.encode([text])
    assert len(seen) > 1
    assert "final unique sentence about grounding" in seen[-1]
    assert all(len(model.tokenizer.encode(window)) <= 256 for window in seen)
    assert vectors.shape == (1, 384) and np.isfinite(vectors).all()
    assert np.linalg.norm(vectors[0]) == pytest.approx(1, abs=1e-5)
