"""One-shot held-out and legacy audit after freezing development selection."""
import argparse
import json
from compare_retrievers import OUT,ROOT,RUNTIME,run,save,sha,export_tables
from rag_metrics import paired_bootstrap
from mindsync.rag.index import MiniLMEncoder,BGEEncoder,load_index
from mindsync.rag.ingest import KNOWLEDGE_DIR
from mindsync.rag.retrieval import GuidanceRetriever,RetrievalConfig
from mindsync.rag.reranker import CrossEncoderReranker


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reproduce',action='store_true',help='Explicitly reproduce an already frozen validation run; never retune from it.')
    args=parser.parse_args()
    selection=json.loads((OUT/'selection.json').read_text())
    if (OUT/'heldout_audit.json').exists() and not args.reproduce:
        raise SystemExit('Held-out already evaluated; use --reproduce only to verify the frozen configuration.')
    if sha(OUT/'dev.json')!=selection['dev_sha256'] or sha(OUT/'test.json')!=selection['heldout_sha256']:
        raise ValueError('Frozen data changed')
    names=['E0_bm25','E1_semantic','E2_hybrid','E3_weighted','E4_hybrid_rerank',
           'E5_weighted_rerank','E5b_broad_rerank','E6_bge_hybrid','E7_bge_rerank',selection['experiment']]
    plan={name:sha(OUT/'dev'/f'{name}.json') for name in names}
    plan['selection_sha256']=sha(OUT/'selection.json')
    plan['test_sha256']=sha(OUT/'test.json')
    if not (OUT/'heldout_plan.json').exists():save(OUT/'heldout_plan.json',plan)
    elif json.loads((OUT/'heldout_plan.json').read_text())!=plan:raise ValueError('Held-out experiment plan changed')
    mini=MiniLMEncoder(device='cpu',local_files_only=True)
    bge=BGEEncoder(device='cpu',local_files_only=True)
    indexes={'mini':load_index(KNOWLEDGE_DIR,ROOT/'runtime/rag_index',mini),'bge':load_index(KNOWLEDGE_DIR,RUNTIME/'bge',bge)}
    ce=CrossEncoderReranker()
    reports={}
    for dataset in (OUT/'test.json',ROOT/'evaluation/rag_tests.json'):
        reports[dataset.stem]={}
        for name in names:
            dev=json.loads((OUT/'dev'/f'{name}.json').read_text())
            is_bge=dev['encoder']['name']==bge.model_name
            r=GuidanceRetriever(indexes['bge' if is_bge else 'mini'],bge if is_bge else mini,
                                RetrievalConfig(**dev['config']),ce if dev['reranker'] else None)
            reports[dataset.stem][name]=run(name,r,dataset,method=dev['method'])
        export_tables(dataset.stem)
    audit={'selection_sha256':sha(OUT/'selection.json'),'plan_sha256':sha(OUT/'heldout_plan.json'),
           'selected_before_test':selection['experiment'],'selection_changed_after_test':False,
           'uncertainty':{split:[paired_bootstrap(rs['E2_hybrid']['queries'],rs[selection['experiment']]['queries'],metric)
                                for metric in ['recall_at_3','recall_at_5','ndcg_at_3']]
                          for split,rs in reports.items()},
           'limitations':'Only 12 held-out positive and 4 negative queries. Model-assisted provisional labels; source/intent overlap. Legacy set was diagnosed earlier, so is a regression audit, not independent held-out validation.'}
    save(OUT/'heldout_audit.json',audit)

if __name__=='__main__':main()
