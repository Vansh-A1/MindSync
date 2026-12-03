"""Reproduce per-query diagnosis without changing original relevance judgments."""
import json
import statistics
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from mindsync.rag.index import corpus_signature, MiniLMEncoder, load_index
from mindsync.rag.ingest import PROJECT_ROOT, KNOWLEDGE_DIR
from mindsync.rag.retrieval import GuidanceRetriever, tokenize
from mindsync.rag.chunking import token_count

NOTES = {
'exam-stress': ('ACEG', 'No exam-specific protocol. General stress title dominates; trigger planning and unhooking are plausible but unlabelled. Labels are narrow and need independent adjudication.'),
'overwhelmed': ('BCEG', 'Broad ambiguous query; general self-care list spans several topics. Values/priorities and grounding compete with other plausible worry guidance.'),
'grounding': ('', 'Complete WHO summary is present and ranked first.'),
'persistent-worries': ('EFG', 'Several overlapping NHS worry techniques compete; the problem-solving worry-time passage is relevant but absent from the original judgments.'),
'sleep': ('BG', 'General NIMH self-care list includes sleep within a broad chunk. Other thought-management passages may help but are less direct.'),
'unhelpful-thoughts': ('EG', 'The highly relevant NHS catching-thoughts passage is unlabelled. Original metrics underestimate useful retrieval; original labels remain unchanged.'),
'everyday-stress': ('BCEG', 'Broad stress request; title/section embeddings favor WHO tools. NIMH list covers multiple self-care topics and labels are not exhaustive.'),
'professional-help': ('', 'Correct NIMH section is retrieved first. Duration guidance is evidence, not an urgent-care gate.'),
'concentration': ('CDEG', 'Concentrating maps to a symptom list lexically; refocus and distracted occur in relevant WHO guidance. Action planning can also be useful but is unlabelled.'),
'daily-routine': ('BG', 'Self-care list is broad; multiple routine tips share the same title. Strong label overlap within a single source is counted as separate chunk relevance.'),
'exercise-unhelpful': ('ABCDEG', 'Exercise is ambiguous between physical activity and a coping exercise. Trial-and-error context is a small trailing NIMH chunk. No full troubleshooting protocol.'),
'support-friend': ('ACEG', 'Only generic WHO kindness is labelled; the corpus has limited advice specifically about supporting a friend. Fusion demotes the dense first hit.'),
'negative-code': ('DH', 'Lexical sleep overlap produces false evidence in BM25; dense/hybrid reject.'),
'negative-food': ('H', 'Outside corpus: no recipe evidence.'),
'negative-geography': ('H', 'Outside corpus: no geography evidence.'),
'negative-finance': ('H', 'Outside corpus: no tax evidence.'),
}

def main():
 root=PROJECT_ROOT/'evaluation';out=root/'optimization';out.mkdir(exist_ok=True)
 dataset=json.loads((root/'rag_tests.json').read_text());baseline=json.loads((out/'baseline_reproduction/rag_results.json').read_text())
 encoder=MiniLMEncoder(device='cpu',local_files_only=True)
 r=GuidanceRetriever(load_index(KNOWLEDGE_DIR,PROJECT_ROOT/'runtime/rag_index',encoder),encoder)
 ids=list(r.passages);passages=list(r.passages.values())
 rows=[]
 for case in dataset['cases']:
  q=case['query'];gold=set(case['relevant_chunk_ids']);dense=r.index.vectors@r.encoder.encode([q])[0];lex=r.bm25.get_scores(tokenize(q))
  order=lambda values:[ids[i] for i in sorted(range(len(ids)),key=lambda i:(-float(values[i]),ids[i]))]
  raw_dense=order(dense);raw_bm25=[x for x in order(lex) if lex[ids.index(x)]>0]
  union=set(raw_dense[:20]+raw_bm25[:20]);methods={}
  for name,result in baseline['methods'].items():
   row=next(x for x in result['queries'] if x['id']==case['id']);ranking=row['retrieved_chunk_ids']
   methods[name]={'top10':ranking[:10],'first_relevant_position':next((i for i,x in enumerate(ranking,1) if x in gold),None),'expected_in_top20':sorted(gold&set(ranking[:20])),'missing_from_top20':sorted(gold-set(ranking[:20]))}
  categories,note=NOTES[case['id']]
  rows.append({'id':case['id'],'query':q,'expected_relevant_chunk_ids':sorted(gold),'all_expected_in_index':gold<=r.passages.keys(),'missing_from_index':sorted(gold-r.passages.keys()),'methods':methods,'ungated_union20_per_method_relevant':sorted(gold&union),'ungated_union20_per_method_recall':len(gold&union)/len(gold) if gold else None,'label_incompleteness_suspected':'G' in categories,'failure_categories':list(categories),'reason':note})
 sizes=[token_count(p.text) for p in passages];near=[]
 for i,a in enumerate(passages):
  aa=set(tokenize(a.text))
  for b in passages[i+1:]:
   bb=set(tokenize(b.text));j=len(aa&bb)/len(aa|bb)
   if j>.65:near.append({'a':a.chunk_id,'b':b.chunk_id,'token_jaccard':j})
 report={'corpus':corpus_signature(KNOWLEDGE_DIR),'documents':len({p.source_id for p in passages}),'chunks':len(passages),'queries':len(rows),'positive_queries':sum(bool(x['expected_relevant_chunk_ids']) for x in rows),'judgments':sum(len(x['expected_relevant_chunk_ids']) for x in rows),'chunk_tokens':{'min':min(sizes),'median':statistics.median(sizes),'max':max(sizes)},'exact_duplicate_text_count':len(passages)-len({p.content_hash for p in passages}),'near_duplicates_above_0_65_jaccard':near,'source_statuses':{k:v.verification_status for k,v in r.index.sources.items()},'queries_detail':rows}
 (out/'failure_analysis.json').write_text(json.dumps(report,indent=2)+'\n')
 lines=['# Baseline failure analysis','','The original 16 cases and 40 positive chunk judgments are unchanged. All expected chunks exist. Labels are provisional, conservative and not independently human validated.','',f"Corpus: {report['documents']} documents / {report['chunks']} chunks. Chunk sizes {min(sizes)}–{max(sizes)} estimated tokens (median {statistics.median(sizes)}). Exact duplicates: {report['exact_duplicate_text_count']}.",'','A coverage gap; B chunk/context; C embedding mismatch; D lexical mismatch; E ranking/fusion; F overlapping passages; G label ambiguity/incompleteness; H out of domain.','']
 for row in rows:
  lines += [f"## {row['id']}: {row['query']}",'',f"Expected: {', '.join(row['expected_relevant_chunk_ids']) or '(none)'}",f"All in index: {row['all_expected_in_index']}. Categories: {','.join(row['failure_categories']) or 'none'}. Label concerns: {row['label_incompleteness_suspected']}.",row['reason'],'']
  for method,m in row['methods'].items():lines += [f"- {method}: first relevant {m['first_relevant_position']}; expected in top20: {len(m['expected_in_top20'])}/{len(row['expected_relevant_chunk_ids'])}. Top10: {', '.join(m['top10']) or '(none)'}. Missing expected: {', '.join(m['missing_from_top20']) or '(none)' }."]
  lines += [f"- Ungated union of top20 per retriever covers {len(row['ungated_union20_per_method_relevant'])}/{len(row['expected_relevant_chunk_ids'])} expected chunks.",'']
 lines += ['## Diagnosis and next experiments','','No evidence of broken PDF summary order, missing source references, or navigation in the indexed corpus. Five complete WHO exercises fit below the chunk target. The NIMH list is split from introductory/trial-and-error context; a single short lead-in repeats at a boundary. Test coherent 225/350/500-token variants and a parent-context variant without overwriting original chunks.','', 'Ranking and incomplete labels are material problems. Compare ungated candidate union with the current candidate gates before reranking. Reranking cannot recover omitted candidates. Keep original labels/results fixed; prepare a separate provisional development/test dataset. Chunk variants require explicit original-evidence mapping and cannot be compared by raw chunk IDs.']
 (out/'failure_analysis.md').write_text('\n'.join(lines)+'\n')
 print('Saved diagnosis. Ungated union20 mean recall:',statistics.mean(x['ungated_union20_per_method_recall'] for x in rows if x['ungated_union20_per_method_recall'] is not None))
if __name__=='__main__':main()
