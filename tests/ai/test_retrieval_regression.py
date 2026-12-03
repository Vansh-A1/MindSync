import importlib.util
import json
import os
from pathlib import Path
import numpy as np
import pytest
from mindsync.rag.index import MiniLMEncoder,BGEEncoder,build_index,load_index
from mindsync.rag.query_processing import normalize_query
from mindsync.rag.retrieval import GuidanceRetriever,RetrievalConfig
from mindsync.rag.schemas import StaleIndexError

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('advanced_metrics',ROOT/'evaluation/rag_metrics.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_legacy_fingerprint_unchanged():
    assert MiniLMEncoder().fingerprint=={'name':'sentence-transformers/all-MiniLM-L6-v2','revision':'1110a243fdf4706b3f48f1d95db1a4f5529b4d41','dimensions':384,'pooling':'token-windows-256-overlap16-weighted-mean-v1','normalize':True,'passage_input':'title-section-text-v1'}
    assert BGEEncoder().fingerprint!=MiniLMEncoder().fingerprint
    assert MiniLMEncoder(passage_mode='text-v1').fingerprint!=MiniLMEncoder().fingerprint


def test_bge_query_instruction_only(monkeypatch):
    e=BGEEncoder();seen=[]
    monkeypatch.setattr(e,'encode',lambda texts:seen.extend(texts))
    e.encode_queries(['sleep'])
    assert seen==['Represent this sentence for searching relevant passages: sleep']


def test_no_mixed_model_index(retriever):
    with pytest.raises(StaleIndexError):
        load_index(retriever.index.knowledge,retriever.index.root,BGEEncoder())


@pytest.mark.parametrize('q',[
 'Please help me understand why I cannot sleep for two weeks.',
 'Can you help me understand whether not taking a medication matters?',
 'Could you tell me how to manage stress without exercise?',
 'I am not anxious but I cannot concentrate.'
])
def test_normalization_preserves_qualifiers(q):
    normalized=normalize_query(q)
    for word in ['not','cannot','without','two','weeks','medication']:
        if word in q.split(): assert word in normalized.split()
    assert normalize_query(normalized)==normalized


def test_metrics_known_ranking():
    r=m.metrics(['x','a','a','b'],{'a','b','c'},['x','a','b','c'])
    assert r['recall_at_3']==pytest.approx(2/3)
    assert r['precision_at_5']==pytest.approx(2/5)
    assert r['mrr_at_10']==.5
    assert r['candidate_recall_at_20']==1
    assert m.metrics([],{'a'},[])['mrr_at_10']==0
    assert m.metrics(['a'],set(),[])['correct_no_evidence'] is False


def test_mrr_cutoff():
    assert m.metrics([str(i) for i in range(11)],{'10'},[])['mrr_at_10']==0


def test_bootstrap_deterministic():
    a=[{'id':'a','metrics':{'ndcg_at_3':.2}},{'id':'b','metrics':{'ndcg_at_3':.4}}]
    b=[{'id':'a','metrics':{'ndcg_at_3':.3}},{'id':'b','metrics':{'ndcg_at_3':.5}}]
    assert m.paired_bootstrap(a,b,'ndcg_at_3')==m.paired_bootstrap(a,b,'ndcg_at_3')
    assert m.paired_bootstrap(a,b,'ndcg_at_3')['mean_difference']==pytest.approx(.1)


@pytest.mark.skipif(os.environ.get('MINDSYNC_RAG_REAL_TESTS')!='1',reason='Explicit cached-model integration test')
def test_all_original_rankings_unchanged():
    e=MiniLMEncoder(device='cpu',local_files_only=True)
    r=GuidanceRetriever(load_index(ROOT/'data/knowledge',ROOT/'runtime/rag_index',e),e)
    baseline=json.loads((ROOT/'evaluation/optimization/baseline_reproduction/rag_results.json').read_text())
    for method,report in baseline['methods'].items():
        for case in report['queries']:
            assert [h.chunk_id for h in r.search(case['query'],40,method=method)]==case['retrieved_chunk_ids']


def test_advanced_profile_matches_frozen_selection(monkeypatch):
    from mindsync.rag.retrieval import advanced_config
    from dataclasses import asdict
    for key in ['RAG_RERANK_CANDIDATES','RAG_RERANK_MIN_SCORE']:
        monkeypatch.delenv(key,raising=False)
    selection=json.loads((ROOT/'evaluation/optimization/selection.json').read_text())
    assert asdict(advanced_config())==selection['config']


def test_split_context_and_exercises_keep_provenance():
    from mindsync.rag.sources import load_sources
    from mindsync.rag.ingest import load_sections
    from mindsync.rag.chunking import chunk_sections,token_count
    knowledge=ROOT/'data/knowledge'
    sources=load_sources(knowledge/'sources.json')
    sections=load_sections(knowledge/'verified_sections.jsonl',sources)
    original=chunk_sections(sections,sources)
    smaller=chunk_sections(sections,sources,target_tokens=225)
    for p in original:
        if p.source_id=='who-stress-guide':assert p in smaller
    assert all(token_count(p.text)<=225 for p in smaller)
    # Rechunking affects only changed text; unchanged sections retain citation IDs.
    by_text={(p.source_id,p.section,p.text):p.chunk_id for p in original}
    for p in smaller:
        key=(p.source_id,p.section,p.text)
        if key in by_text:assert p.chunk_id==by_text[key]
    nimh=[p for p in smaller if p.source_id=='nimh-self-care']
    assert any('sleep' in p.text.lower() for p in nimh)
    assert any('trial and error' in p.text.lower() for p in nimh)


@pytest.mark.skipif(os.environ.get('MINDSYNC_RAG_REAL_TESTS')!='1',reason='Explicit cached-model integration test')
def test_advanced_public_api_real(monkeypatch):
    from mindsync.rag.retrieval import search_guidance,get_retriever,validate_citation
    monkeypatch.setenv('RAG_RERANK_ENABLED','true')
    get_retriever.cache_clear()
    try:
        hits=search_guidance('Which sleep habits and screen changes support wellbeing?',top_k=4)
        assert hits and any(h.source_id=='nimh-self-care' for h in hits)
        r=get_retriever()
        for hit in hits:validate_citation(hit,r.passages,r.index.sources)
        assert search_guidance('What dose of sertraline should I take?')==[]
        assert search_guidance('How do I debug a Python thread?')==[]
    finally:get_retriever.cache_clear()


def test_latency_uses_same_repeats():
    row={'id':'q','relevant_chunk_ids':['a'],'ids':['a'],'metrics':m.metrics(['a'],{'a'},['a']),
         'latency_ms':[10.,30.],'rerank_latency_ms':[5.,20.],
         'trace':{'rerank_ms':20.,'fallback':None},'valid_citations':1,'error':None}
    result=m.aggregate([row])
    assert result['average_latency_ms']==20.
    assert result['average_rerank_ms']==12.5


def test_normalization_is_opt_in_and_keeps_original_for_reranker(retriever):
    seen=[]
    class Reranker:
        def score(self,query,passages):
            seen.append(query)
            return [1.]*len(passages)
    query='Please help me understand sleep without medication'
    r=GuidanceRetriever(retriever.index,retriever.encoder,RetrievalConfig(normalize=True),Reranker())
    hits,trace=r.search_with_trace(query)
    assert hits and trace['retrieval_query']=='sleep without medication'
    assert seen==[query]


def test_advanced_env_rejects_uncalibrated_corpus(corpus,monkeypatch):
    import mindsync.rag.retrieval as module
    knowledge,index_dir,_,_=corpus
    from conftest import FakeEncoder
    encoder=FakeEncoder();build_index(knowledge,index_dir,encoder)
    monkeypatch.setattr(module,'MiniLMEncoder',lambda **kwargs:encoder)
    monkeypatch.setenv('RAG_RERANK_ENABLED','true')
    module.get_retriever.cache_clear()
    try:
        with pytest.raises(ValueError,match='recalibration'):
            module.get_retriever(knowledge,index_dir,'cpu')
    finally:module.get_retriever.cache_clear()
