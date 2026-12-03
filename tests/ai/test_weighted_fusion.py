import math
import pytest
from mindsync.rag.retrieval import reciprocal_rank_fusion, RetrievalConfig, GuidanceRetriever


def test_weighted_rrf_exact():
    result = reciprocal_rank_fusion([['a','b'],['b','c']],60,[.7,.3])
    assert result == pytest.approx({'a':.7/61,'b':.7/62+.3/61,'c':.3/62})


def test_rrf_duplicate_votes_and_zero_weight():
    assert reciprocal_rank_fusion([['a','a','b'],['c']],60,[1,0]) == {'a':1/61,'b':1/62}


@pytest.mark.parametrize('weights',[[1],[-1,2],[float('nan'),1],[float('inf'),1],[0,0]])
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[],[]],weights=weights)


@pytest.mark.parametrize('kwargs',[{'candidate_depth':0},{'candidate_depth':True},{'rerank_candidates':101},{'dense_weight':-1},{'rerank_min_score':float('nan')},{'rerank_failure':'silent'}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        RetrievalConfig(**kwargs)


def test_candidates_unique_and_bounded(retriever):
    class Reranker:
        def score(self, query, passages):
            ids=[p.chunk_id for p in passages]
            assert len(ids)==len(set(ids)) <= 3
            return list(range(len(ids)))
    config=RetrievalConfig(dense_min_score=0,hybrid_candidate_min_score=None,candidate_depth=5,rerank_candidates=3)
    r=GuidanceRetriever(retriever.index,retriever.encoder,config,Reranker())
    hits,trace=r.search_with_trace('worry sleep',5)
    assert len(hits)==len(trace['candidate_ids'])==3
    assert hits[0].chunk_id==trace['candidate_ids'][-1]
    assert all(math.isfinite(h.score) for h in hits)
