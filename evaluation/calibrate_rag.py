"""Choose relevance filtering on frozen development labels only; replay saved logits."""
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from compare_retrievers import OUT,ROOT,RUNTIME,save,sha,run,choose,export_tables
from rag_metrics import metrics,aggregate
from mindsync.rag.index import MiniLMEncoder,BGEEncoder,load_index
from mindsync.rag.ingest import KNOWLEDGE_DIR
from mindsync.rag.retrieval import RetrievalConfig,GuidanceRetriever
from mindsync.rag.reranker import CrossEncoderReranker


def main():
    if (OUT/'heldout_audit.json').exists():
        raise ValueError('Study finalized; calibrate only in a fresh MINDSYNC_RAG_STUDY_DIR, never against evaluated test results.')
    candidates=[]
    tables=[]
    for name in ['E4_hybrid_rerank','E5_weighted_rerank','E5b_broad_rerank','E7_bge_rerank']:
        raw=json.loads((OUT/'dev'/f'{name}.json').read_text())
        grid=[]
        for threshold in np.arange(-11,3.01,.5):
            rows=[]
            for row in raw['queries']:
                ids=[key for key in row['ids'] if row['trace']['rerank_scores'][key]>=threshold]
                rows.append({**row,'ids':ids,'valid_citations':len(ids),
                             'metrics':metrics(ids,set(row['relevant_chunk_ids']),row['trace']['candidate_ids'])})
            agg=aggregate(rows)
            judged_candidates=sum(len(set(row['trace']['candidate_ids'])&set(row['relevant_chunk_ids'])) for row in rows)
            retained=sum(len(set(row['ids'])&set(row['relevant_chunk_ids'])) for row in rows)
            agg['labelled_candidate_rejection_rate']=1-retained/judged_candidates if judged_candidates else None
            grid.append({'threshold':float(threshold),'aggregate':agg})
        def objective(item):
            a=item['aggregate']
            balanced=1-(a['false_rejection_rate']+a['false_acceptance_rate'])/2
            return (balanced,a['ndcg_at_3'],a['recall_at_5'],-item['threshold'])
        chosen=max(grid,key=objective)
        tables.append({'experiment':name,'grid':grid,'selected_threshold':chosen['threshold']})
        e=BGEEncoder(device='cpu',local_files_only=True) if name=='E7_bge_rerank' else MiniLMEncoder(device='cpu',local_files_only=True)
        idx=load_index(KNOWLEDGE_DIR,RUNTIME/'bge' if name=='E7_bge_rerank' else ROOT/'runtime/rag_index',e)
        config=replace(RetrievalConfig(**raw['config']),rerank_min_score=chosen['threshold'])
        candidates.append(run(name+'_filtered',GuidanceRetriever(idx,e,config,CrossEncoderReranker()),OUT/'dev.json'))
    save(OUT/'filter_calibration.json',{'dataset_sha256':sha(OUT/'dev.json'),
        'objective':'Max balanced query detection accuracy, then nDCG@3, Recall@5, lowest threshold. Grid -11 to 3 in 0.5 raw-logit steps. No held-out queries used.',
        'latency_note':'Grid replay reuses saved scores; latency belongs to original unfiltered run. Selected configurations separately timed with real inference.',
        'experiments':tables})
    best=choose(candidates)
    selection={'selection_version':1,'experiment':best['experiment'],
               'objective':'Ranking objective applied after development-only query-detection calibration; all four calibrated candidates achieve zero false accept/reject on dev.',
               'config':best['config'],'encoder':best['encoder'],'reranker':best['reranker'],
               'dev_sha256':sha(OUT/'dev.json'),'heldout_sha256':sha(OUT/'test.json'),
               'corpus':best['corpus'],'dev_report_sha256':sha(OUT/'dev'/f'{best["experiment"]}.json'),
               'heldout_accessed':False,'recommendation':'Opt-in advanced profile pending independent human label review; retain legacy low-latency fallback.'}
    save(OUT/'selection.json',selection)
    export_tables('dev')
    print('Frozen selection before held-out evaluation:',selection['experiment'],selection['config'])

if __name__=='__main__':main()
