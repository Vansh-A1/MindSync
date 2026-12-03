import sys
from types import SimpleNamespace
import numpy as np
import pytest
from mindsync.rag.reranker import CrossEncoderReranker, RerankError
from mindsync.rag.retrieval import GuidanceRetriever, RetrievalConfig, validate_citation


class StubReranker:
    def score(self, query, passages):
        return [8.0 if p.section=='Sleep' else -4.0 for p in passages]


def test_rerank_order_and_metadata(retriever):
    cfg=RetrievalConfig(dense_min_score=0,hybrid_candidate_min_score=None,rerank_min_score=0)
    r=GuidanceRetriever(retriever.index,retriever.encoder,cfg,StubReranker())
    hits,trace=r.search_with_trace('worry',4)
    assert [h.section for h in hits]==['Sleep']
    assert hits[0].score==8  # logit, deliberately > 1
    assert len(trace['candidate_ids'])==5
    validate_citation(hits[0],retriever.passages,retriever.index.sources)


def test_reject_all_candidates(retriever):
    cfg=RetrievalConfig(dense_min_score=0,hybrid_candidate_min_score=None,rerank_min_score=9)
    r=GuidanceRetriever(retriever.index,retriever.encoder,cfg,StubReranker())
    hits,trace=r.search_with_trace('sleep',4)
    assert hits==[] and trace['candidate_ids']


def test_rerank_fail_falls_back_exactly(retriever):
    class Broken:
        def score(self,*args): raise RerankError('model unavailable')
    r=GuidanceRetriever(retriever.index,retriever.encoder,RetrievalConfig(),Broken())
    with pytest.warns(RuntimeWarning,match='original hybrid'):
        hits,trace=r.search_with_trace('sleep',4)
    assert hits==retriever.search('sleep',4)
    assert trace['fallback']=='model unavailable'


def test_strict_failure_and_invalid_scores(retriever):
    class Broken:
        def score(self,*args): return [float('nan')]
    r=GuidanceRetriever(retriever.index,retriever.encoder,RetrievalConfig(rerank_failure='raise'),Broken())
    with pytest.raises(RerankError): r.search('sleep')


def test_empty_query_does_not_load_model(retriever):
    class Unused:
        def score(self,*args): raise AssertionError('should not execute')
    r=GuidanceRetriever(retriever.index,retriever.encoder,reranker=Unused())
    assert r.search('  ')==[]
    assert r.search('quantum compiler')==[]


def test_load_failure_circuit_breaker(monkeypatch,tmp_path):
    calls=[]
    def broken(*args,**kwargs):
        calls.append(kwargs)
        raise OSError('not cached')
    monkeypatch.setitem(sys.modules,'sentence_transformers',SimpleNamespace(CrossEncoder=broken))
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(nn=SimpleNamespace(Identity=lambda:None)))
    monkeypatch.setattr(CrossEncoderReranker,'_models',{})
    r=CrossEncoderReranker(cache_dir=tmp_path)
    for _ in range(2):
        with pytest.raises(RerankError,match='unavailable'): r.load()
    assert len(calls)==1
    assert calls[0]['local_files_only'] is True
    assert calls[0]['trust_remote_code'] is False and calls[0]['token'] is False


def test_long_passage_all_windows_scored(monkeypatch,corpus):
    class Tokenizer:
        def encode(self,text,**kwargs): return text.split()
        def decode(self,tokens,**kwargs): return ' '.join(tokens)
        def num_special_tokens_to_add(self,**kwargs): return 3
    pairs=[]
    class Model:
        tokenizer=Tokenizer()
        def predict(self,values,**kwargs):
            pairs.extend(values)
            return np.array([7 if 'TAIL_EVIDENCE' in text else -2 for _,text in values])
    r=CrossEncoderReranker()
    monkeypatch.setattr(r,'load',lambda:Model())
    p=corpus[3][0].model_copy(update={'text':'word '*900+'TAIL_EVIDENCE'})
    assert r.score('query',[p])==[7]
    assert len(pairs)>1 and 'TAIL_EVIDENCE' in pairs[-1][1]
    with pytest.raises(RerankError,match='qualifiers'): r.score('long '*500,[p])


def test_invalid_model_name():
    with pytest.raises(ValueError): CrossEncoderReranker(model_name='unreviewed/remote-code')
