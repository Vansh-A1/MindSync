import pytest

from mindsync.rag.retrieval import validate_citation
from mindsync.rag.schemas import SourceError


def test_citations_match_exact_source_and_stored_text(retriever):
    for result in retriever.search("sleep worry grounding", 3):
        validate_citation(result, retriever.passages, retriever.index.sources)
        assert result.text == retriever.passages[result.chunk_id].text


@pytest.mark.parametrize("field,value", [("source_id", "invented"), ("chunk_id", "invented"),
                                       ("url", "https://www.nhs.uk/other"),
                                       ("title", "Invented title"), ("text", "Invented advice"),
                                       ("page", 99), ("content_hash", "0" * 64)])
def test_fabricated_citations_rejected(retriever, field, value):
    original = retriever.search("sleep")[0]
    # Simulate a compromised consumer bypassing Pydantic construction.
    changed = original.model_copy(update={field: value})
    with pytest.raises(SourceError):
        validate_citation(changed, retriever.passages, retriever.index.sources)


def test_revoked_source_rejected(retriever):
    original = retriever.search("sleep")[0]
    source = retriever.index.sources[original.source_id]
    with pytest.raises(SourceError, match="Unverified"):
        validate_citation(original, retriever.passages,
                          {source.source_id: source.model_copy(update={"verification_status": "excluded"})})
