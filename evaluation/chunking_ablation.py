"""Dev-only chunk-size ablation with explicit, coarser section-level judgments."""
import json
import shutil
import time
from pathlib import Path
from compare_retrievers import OUT,RUNTIME,ROOT,save,sha
from rag_metrics import metrics
from mindsync.rag.chunking import chunk_sections,token_count
from mindsync.rag.ingest import KNOWLEDGE_DIR,load_sections,load_passages,write_jsonl
from mindsync.rag.sources import load_sources
from mindsync.rag.index import MiniLMEncoder,build_index,load_index
from mindsync.rag.retrieval import GuidanceRetriever,RetrievalConfig
import numpy as np


def section_key(p):
    return json.dumps([p.source_id,p.section,p.page])


def main():
    sources=load_sources(KNOWLEDGE_DIR/'sources.json')
    sections=load_sections(KNOWLEDGE_DIR/'verified_sections.jsonl',sources)
    original={p.chunk_id:p for p in load_passages(KNOWLEDGE_DIR/'passages.jsonl',sources)}
    dataset=json.loads((OUT/'dev.json').read_text())
    reports=[]
    encoder=MiniLMEncoder(device='cpu',local_files_only=True)
    for size in (225,350,500):
        directory=RUNTIME/f'chunk_{size}'
        directory.mkdir(parents=True,exist_ok=True)
        (directory/'.gitignore').write_text('*\n')
        shutil.copyfile(KNOWLEDGE_DIR/'sources.json',directory/'sources.json')
        passages=chunk_sections(sections,sources,target_tokens=size,overlap_tokens=50)
        write_jsonl(directory/'passages.jsonl',passages)
        start=time.perf_counter()
        build_index(directory,directory/'index',encoder)
        indexing=time.perf_counter()-start
        r=GuidanceRetriever(load_index(directory,directory/'index',encoder),encoder)
        byid={p.chunk_id:p for p in passages}
        rows=[]
        for case in dataset['cases']:
            if not case['relevant_chunk_ids']: continue
            expected={section_key(original[key]) for key in case['relevant_chunk_ids']}
            start=time.perf_counter();hits,trace=r.search_with_trace(case['query'],min(len(passages),100))
            elapsed=(time.perf_counter()-start)*1000
            ids=list(dict.fromkeys(section_key(h) for h in hits))
            candidates=list(dict.fromkeys(section_key(byid[key]) for key in trace['candidate_ids']))
            rows.append({'id':case['id'],'expected_sections':sorted(expected),'retrieved_chunk_ids':[h.chunk_id for h in hits],
                         'metrics':metrics(ids,expected,candidates),'latency_ms':elapsed})
        summary={key:float(np.mean([row['metrics'][key] for row in rows])) for key in ['recall_at_3','recall_at_5','ndcg_at_3','mrr_at_10']}
        who_unchanged=all(original[key] in passages for key in original if key.startswith('who-stress-guide:'))
        reports.append({'target_tokens':size,'overlap_tokens':50,'chunk_count':len(passages),'source_content_unchanged':True,
                        'who_exercises_intact':who_unchanged,'tiny_chunks_under_60':sum(token_count(p.text)<60 for p in passages),
                        'dangling_lead_ins':sum(p.text.endswith(':') for p in passages),'max_tokens':max(token_count(p.text) for p in passages),
                        'corpus':r.index.manifest['corpus'],'encoder':encoder.fingerprint,'index_seconds':indexing,
                        'average_latency_ms':float(np.mean([row['latency_ms'] for row in rows])),
                        'section_level_metrics':summary,'queries':rows})
    save(OUT/'chunking_ablation.json',{'dataset_sha256':sha(OUT/'dev.json'),
         'warning':'Section-level relevance projected from unchanged original chunk labels. Coarser task, NOT directly comparable to chunk-level benchmark. Rechunking changes IDs; original gold IDs and corpus preserved. Variants need fresh human chunk judgments before promotion.',
         'experiments':reports})
    print([(r['target_tokens'],r['chunk_count'],r['dangling_lead_ins'],r['section_level_metrics']) for r in reports])

if __name__=='__main__':main()
