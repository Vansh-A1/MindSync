"""Fresh-process CPU load/first-inference measurements; cached local files only."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def worker(name):
    start=time.perf_counter()
    from mindsync.rag.index import MiniLMEncoder,BGEEncoder
    from mindsync.rag.reranker import CrossEncoderReranker
    from mindsync.rag.ingest import load_passages,KNOWLEDGE_DIR
    from mindsync.rag.sources import load_sources
    import resource
    if name=='reranker':
        model=CrossEncoderReranker()
        p=load_passages(KNOWLEDGE_DIR/'passages.jsonl',load_sources(KNOWLEDGE_DIR/'sources.json'))[0]
        model.score('How do thoughts influence feelings?',[p])
        parameters=model.load().model.parameters()
    else:
        model=(MiniLMEncoder if name=='minilm' else BGEEncoder)(device='cpu',local_files_only=True)
        model.encode_queries(['support wellbeing'])
        parameters=model._model().parameters()
    elapsed=time.perf_counter()-start
    rss=int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmRSS:')))/1024
    print(json.dumps({'model':name,'fresh_process_import_load_first_inference_seconds':elapsed,
                      'rss_after_mib':rss,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                      'parameter_mib':sum(p.numel()*p.element_size() for p in parameters)/2**20}))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',choices=['minilm','reranker','bge']);args=parser.parse_args()
    if args.worker:worker(args.worker);return
    results=[]
    for name in ['minilm','reranker','bge']:
        r=subprocess.run([sys.executable,__file__,'--worker',name],text=True,capture_output=True,check=True)
        results.append(json.loads(r.stdout.strip().splitlines()[-1]))
    report={'conditions':'Sequential fresh CPU processes, cached local weights, includes imports and first inference; OS file cache may be warm. Download time excluded. RSS includes Python/Torch/library overhead; parameter bytes are not total memory.', 'models':results}
    (ROOT/'evaluation/optimization/isolated_model_resources.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
