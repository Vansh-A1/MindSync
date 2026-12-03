"""Offline RAG fixtures. All source content here is synthetic test data."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mindsync.rag.chunking import chunk_sections
from mindsync.rag.index import build_index, load_index
from mindsync.rag.ingest import write_jsonl
from mindsync.rag.retrieval import GuidanceRetriever
from mindsync.rag.schemas import Section, SourceRecord, digest


class FakeEncoder:
    """Six orthogonal topics: meaningful rankings without network/model downloads."""

    def __init__(self):
        self.calls = 0

    @property
    def fingerprint(self):
        return {"name": "test-only-fake", "revision": "1", "dimensions": 6}

    def encode(self, texts):
        self.calls += 1
        groups = ({"sleep", "night", "rest"}, {"worry", "stress", "worries"},
                  {"professional", "support", "care"}, {"grounding", "senses", "breathing"},
                  {"routine", "activity"})
        vectors = []
        for text in texts:
            words = set(text.lower().replace(".", "").split())
            vector = np.zeros(6, dtype=np.float32)
            for i, group in enumerate(groups):
                vector[i] = len(words & group)
            if not vector.any():
                vector[5] = 1
            vectors.append(vector / np.linalg.norm(vector))
        return np.asarray(vectors, dtype=np.float32)


@pytest.fixture
def source():
    return SourceRecord(source_id="test-nhs", publisher="NHS", title="Synthetic test fixture",
                        url="https://www.nhs.uk/test-guidance/", format="html", topics=("test",),
                        verification_status="verified", last_checked="2026-11-16",
                        licence_notes="Synthetic fixture; not real NHS content",
                        licence_url="https://www.nhs.uk/our-policies/terms-and-conditions/",
                        download_sha256=digest("synthetic"))


@pytest.fixture
def corpus(tmp_path, source):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    sources = {source.source_id: source}
    (knowledge / "sources.json").write_text(json.dumps([source.model_dump(mode="json")]))
    texts = [("Sleep", "Sleep and rest at night."), ("Worry", "Worry and stress are worries."),
             ("Support", "Seek professional support and care."),
             ("Grounding", "Grounding uses breathing and senses."),
             ("Routine", "Routine and activity each day.")]
    sections = [Section(source_id=source.source_id, section=heading, blocks=(text,),
                        document_sha256=source.download_sha256) for heading, text in texts]
    passages = chunk_sections(sections, sources)
    write_jsonl(knowledge / "verified_sections.jsonl", sections)
    write_jsonl(knowledge / "passages.jsonl", passages)
    return knowledge, tmp_path / "index", sources, passages


@pytest.fixture
def retriever(corpus):
    knowledge, index_dir, _, _ = corpus
    encoder = FakeEncoder()
    build_index(knowledge, index_dir, encoder)
    return GuidanceRetriever(load_index(knowledge, index_dir, encoder), encoder)
