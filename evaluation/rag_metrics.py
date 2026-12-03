"""Deterministic chunk-level metrics; negative-query detection scored separately."""
from __future__ import annotations
import math
import numpy as np


def metrics(ids: list[str], relevant: set[str], candidates: list[str]) -> dict:
    ids, candidates = list(dict.fromkeys(ids)), list(dict.fromkeys(candidates))
    out = {'returned_evidence': bool(ids), 'correct_no_evidence': (not ids) == (not relevant)}
    if not relevant:
        return out
    for k in (3, 5, 10):
        hits = len(set(ids[:k]) & relevant)
        out[f'recall_at_{k}'] = hits / len(relevant)
        if k in (3, 5):
            out[f'precision_at_{k}'] = hits / k
            dcg = sum(1 / math.log2(i + 2) for i, key in enumerate(ids[:k]) if key in relevant)
            ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
            out[f'ndcg_at_{k}'] = dcg / ideal
    out['hit_rate_at_3'] = float(bool(set(ids[:3]) & relevant))
    first = next((i for i, key in enumerate(ids[:10], 1) if key in relevant), None)
    out['mrr_at_10'] = 1 / first if first else 0.0
    for k in (10, 20):
        out[f'candidate_recall_at_{k}'] = len(set(candidates[:k]) & relevant) / len(relevant)
    return out


def aggregate(rows: list[dict]) -> dict:
    positives = [r for r in rows if r['relevant_chunk_ids']]
    negatives = [r for r in rows if not r['relevant_chunk_ids']]
    keys = [k for k in positives[0]['metrics'] if k not in {'returned_evidence', 'correct_no_evidence'}] if positives else []
    result = {k: float(np.mean([r['metrics'][k] for r in positives])) for k in keys}
    result.update(positive_queries=len(positives), negative_queries=len(negatives),
                  false_rejection_rate=float(np.mean([not r['ids'] for r in positives])) if positives else None,
                  false_acceptance_rate=float(np.mean([bool(r['ids']) for r in negatives])) if negatives else None,
                  no_evidence_accuracy=float(np.mean([r['metrics']['correct_no_evidence'] and not r.get('error') for r in rows])),
                  average_latency_ms=float(np.mean([t for r in rows for t in r['latency_ms']])),
                  p95_latency_ms=float(np.percentile([t for r in rows for t in r['latency_ms']], 95)),
                  average_rerank_ms=float(np.mean([t for r in rows for t in
                                                   r.get('rerank_latency_ms', [r['trace']['rerank_ms']])])),
                  citation_validity=(sum(r['valid_citations'] for r in rows) / sum(len(r['ids']) for r in rows)
                                     if any(r['ids'] for r in rows) else None),
                  errors=sum(bool(r.get('error')) for r in rows),
                  fallbacks=sum(bool(r['trace']['fallback']) for r in rows))
    return result


def paired_bootstrap(a: list[dict], b: list[dict], metric: str, *, seed: int = 17, samples: int = 2000) -> dict:
    aa = {r['id']: r for r in a if metric in r['metrics']}
    bb = {r['id']: r for r in b if metric in r['metrics']}
    if aa.keys() != bb.keys() or not aa:
        raise ValueError('Paired bootstrap needs matching positive query IDs')
    differences = np.array([bb[key]['metrics'][metric] - aa[key]['metrics'][metric] for key in sorted(aa)])
    rng = np.random.default_rng(seed)
    means = differences[rng.integers(0, len(differences), size=(samples, len(differences)))].mean(axis=1)
    return {'metric': metric, 'mean_difference': float(differences.mean()),
            'percentile_95_ci': np.percentile(means, [2.5, 97.5]).tolist(),
            'n': len(differences), 'samples': samples, 'seed': seed,
            'caveat': 'Exploratory query bootstrap only; small, correlated, provisional judgments, no multiple-testing correction.'}
