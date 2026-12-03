"""Controlled development experiments. Held-out evaluation requires a frozen selection."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import resource
import shutil
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from mindsync.rag.index import MiniLMEncoder, BGEEncoder, build_index, load_index, corpus_signature
from mindsync.rag.ingest import KNOWLEDGE_DIR, atomic_text
from mindsync.rag.retrieval import GuidanceRetriever, RetrievalConfig, validate_citation
from mindsync.rag.reranker import CrossEncoderReranker
from rag_metrics import metrics, aggregate, paired_bootstrap

OUT = Path(os.environ.get('MINDSYNC_RAG_STUDY_DIR', str(ROOT / 'evaluation/optimization'))).resolve()
RUNTIME = ROOT / 'runtime/rag_experiments'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + '\n')


def rss_mib():
    return int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines()
                    if line.startswith('VmRSS:'))) / 1024


def check_dataset(path, retriever):
    data = json.loads(path.read_text())
    if data['corpus'] != corpus_signature(retriever.index.knowledge):
        raise ValueError('Dataset/corpus checksum mismatch')
    cases = data['cases']
    if not cases or len({c['id'] for c in cases}) != len(cases):
        raise ValueError('Duplicate/empty evaluation cases')
    for c in cases:
        labels = c['relevant_chunk_ids']
        if len(labels) != len(set(labels)) or not set(labels) <= retriever.passages.keys():
            raise ValueError(f'Invalid labels for {c["id"]}')
    return data


def run(name, retriever, path, *, method='hybrid', repeats=3):
    dataset = check_dataset(path, retriever)
    # Warm all loaded models on a fixed non-benchmark string; no query result cache.
    retriever.search('support wellbeing', 4, method=method)
    rows = []
    for case in dataset['cases']:
        times, rerank_times, ids = [], [], None
        for _ in range(repeats):
            start = time.perf_counter()
            evidence, trace = retriever.search_with_trace(case['query'], min(100, len(retriever.passages)), method=method)
            times.append((time.perf_counter() - start) * 1000)
            rerank_times.append(trace['rerank_ms'])
            current = [e.chunk_id for e in evidence]
            if ids is not None and current != ids:
                raise AssertionError('Nondeterministic ranking')
            ids = current
        for e in evidence:
            validate_citation(e, retriever.passages, retriever.index.sources)
        rows.append({**case, 'ids': ids, 'metrics': metrics(ids, set(case['relevant_chunk_ids']), trace['candidate_ids']),
                     'latency_ms': times, 'rerank_latency_ms': rerank_times,
                     'trace': trace, 'valid_citations': len(evidence), 'error': None})
    report = {'experiment': name, 'dataset': path.name, 'dataset_sha256': sha(path),
              'corpus': retriever.index.manifest['corpus'], 'index_version': retriever.index.manifest['version'],
              'index_files': retriever.index.manifest['files'], 'encoder': retriever.encoder.fingerprint,
              'chunking': {'target_tokens': 350, 'overlap_tokens': 50, 'chunks': len(retriever.passages)},
              'method': method, 'config': asdict(retriever.config),
              'reranker': retriever.reranker.fingerprint if retriever.reranker else None,
              'latency_conditions': f'CPU; warmed models; {repeats} actual searches/query; no query cache; integrity/citation validation included; full rankings up to 40, rerank pool up to 20. Total and reranker timings cover the same repeats.',
              'process_rss_mib': rss_mib(), 'process_peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              'memory_caveat': 'Process includes all models loaded so far; not isolated model memory.',
              'aggregate': aggregate(rows), 'queries': rows}
    save(OUT / path.stem / f'{name}.json', report)
    print(name, path.stem, {k: round(report['aggregate'][k], 4) for k in ('recall_at_3','recall_at_5','ndcg_at_3','mrr_at_10','false_acceptance_rate','average_latency_ms')}, flush=True)
    return report


def choose(reports):
    # Predeclared development objective; detection calibrated later, not hidden in ranking.
    return max(reports, key=lambda r: (r['aggregate']['ndcg_at_3'], r['aggregate']['recall_at_5'],
                                      r['aggregate']['mrr_at_10'], -r['aggregate']['average_latency_ms']))


def model_setup():
    t = time.perf_counter()
    mini = MiniLMEncoder(device='cpu', local_files_only=True)
    mini.encode(['support wellbeing'])
    timings = {'minilm_load_and_first_encode_seconds': time.perf_counter() - t}
    index = load_index(KNOWLEDGE_DIR, ROOT / 'runtime/rag_index', mini)
    t = time.perf_counter()
    reranker = CrossEncoderReranker(local_files_only=True)
    reranker.load()
    timings['reranker_load_seconds'] = time.perf_counter() - t
    t = time.perf_counter()
    bge = BGEEncoder(device='cpu', local_files_only=True)
    bge.encode_queries(['support wellbeing'])
    timings['bge_load_and_first_encode_seconds'] = time.perf_counter() - t
    t = time.perf_counter()
    build_index(KNOWLEDGE_DIR, RUNTIME / 'bge', bge)
    timings['bge_index_seconds'] = time.perf_counter() - t
    bge_index = load_index(KNOWLEDGE_DIR, RUNTIME / 'bge', bge)
    timings['parameters_mib'] = {
        'minilm': sum(p.numel() * p.element_size() for p in mini._model().parameters()) / 2**20,
        'bge': sum(p.numel() * p.element_size() for p in bge._model().parameters()) / 2**20,
        'reranker': sum(p.numel() * p.element_size() for p in reranker.load().model.parameters()) / 2**20}
    timings['hardware'] = {'cpu': next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')), 'unknown'), 'logical_cpus': os.cpu_count()}
    import torch
    timings['torch_threads'] = torch.get_num_threads()
    save(OUT / 'model_resources.json', timings)
    return mini, index, bge, bge_index, reranker


def development():
    if (OUT / 'heldout_audit.json').exists():
        raise ValueError('Study is finalized. Set MINDSYNC_RAG_STUDY_DIR to a fresh output directory to reproduce it.')
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ('dev.json', 'test.json', 'dataset_lock.json', 'baseline_lock.json', 'model_revisions.json'):
        if not (OUT / name).exists():
            shutil.copyfile(ROOT / 'evaluation/optimization' / name, OUT / name)
    lock = json.loads((OUT / 'dataset_lock.json').read_text())
    for split in ('dev','test'):
        if sha(OUT / f'{split}.json') != lock[split]:
            raise ValueError('Frozen dataset changed')
    mini, index, bge, bge_index, reranker = model_setup()
    path = OUT / 'dev.json'
    reports = []
    def experiment(name, cfg=RetrievalConfig(), *, encoder=mini, idx=index, ce=None, method='hybrid'):
        r = run(name, GuidanceRetriever(idx, encoder, cfg, ce), path, method=method)
        reports.append(r)
        return r
    experiment('E0_bm25', method='bm25')
    experiment('E1_semantic', method='dense')
    experiment('E2_hybrid')
    grid = []
    for weight in (.5,.6,.7,.8,.9):
        for depth in (5,10,20):
            grid.append(experiment(f'W{int(weight*100)}_D{depth}', RetrievalConfig(dense_weight=weight, lexical_weight=1-weight, candidate_depth=depth)))
    winner = choose(grid)
    weighted = RetrievalConfig(**winner['config'])
    experiment('E3_weighted', weighted)
    experiment('E4_hybrid_rerank', ce=reranker)
    experiment('E5_weighted_rerank', weighted, ce=reranker)
    broad = replace(weighted, dense_min_score=0.0, hybrid_candidate_min_score=None, candidate_depth=20)
    experiment('E5b_broad_rerank', broad, ce=reranker)
    experiment('E6_bge_hybrid', broad, encoder=bge, idx=bge_index)
    experiment('E7_bge_rerank', broad, encoder=bge, idx=bge_index, ce=reranker)
    # Passage-input ablation maintains exact corpus and gold IDs.
    text_encoder = MiniLMEncoder(device='cpu', local_files_only=True, passage_mode='text-v1')
    t=time.perf_counter()
    build_index(KNOWLEDGE_DIR, RUNTIME / 'minilm_text', text_encoder)
    save(OUT / 'text_index_timing.json', {'index_seconds':time.perf_counter()-t})
    text_index = load_index(KNOWLEDGE_DIR, RUNTIME / 'minilm_text', text_encoder)
    experiment('A_text_only', encoder=text_encoder, idx=text_index)
    experiment('A_broad_hybrid', broad)
    # Ranking winner, NOT yet a production selection: filtering must be assessed separately.
    best = choose([r for r in reports if r['experiment'].startswith('E') or r['experiment']=='A_broad_hybrid'])
    save(OUT / 'development_ranking_selection.json', {'objective':'max nDCG@3, then Recall@5, MRR@10; latency breaks exact ties',
         'weighted':winner['experiment'],'ranking_winner':best['experiment'],'config':best['config'],
         'encoder':best['encoder'],'reranker':best['reranker'],'dataset_sha256':lock['dev']})
    export_tables('dev')


def export_tables(split):
    reports = [json.loads(p.read_text()) for p in sorted((OUT / split).glob('*.json')) if p.stem != 'selection']
    if not reports:
        return
    fields = ['experiment','recall_at_3','recall_at_5','recall_at_10','precision_at_3','precision_at_5','hit_rate_at_3','mrr_at_10','ndcg_at_3','ndcg_at_5','candidate_recall_at_10','candidate_recall_at_20','false_rejection_rate','false_acceptance_rate','no_evidence_accuracy','citation_validity','average_latency_ms','p95_latency_ms','average_rerank_ms','process_rss_mib']
    with (OUT / f'{split}_comparison.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for r in reports:
            writer.writerow({key: ({**r,**r['aggregate']}).get(key) for key in fields})
    selected=['experiment','recall_at_3','recall_at_5','precision_at_3','mrr_at_10','ndcg_at_3','candidate_recall_at_20','false_acceptance_rate','average_latency_ms','p95_latency_ms']
    lines=['| '+' | '.join(selected)+' |','| '+' | '.join(['---']*len(selected))+' |']
    for r in reports:
        row={**r,**r['aggregate']}
        lines.append('| '+' | '.join(str(row[k]) if isinstance(row[k],str) else f'{row[k]:.4f}' for k in selected)+' |')
    atomic_text(OUT / f'{split}_comparison.md','\n'.join(lines)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['dev'],default='dev')
    args=parser.parse_args()
    development()
