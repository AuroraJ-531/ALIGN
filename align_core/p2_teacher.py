"""Prepare and count CPU-only P2 jobs; infer only on explicit bounded invocation."""
import argparse
import csv
import json
from collections import Counter, defaultdict

from data import (Candidate, HERE, export_relation_cache, graph, jsonl, load,
                  prepare_relation_cache, relation_cache)
from p2_semantic import CACHE_PATH, Cache, Qwen, identity, jobs

COHORT=HERE/'P2_VISIBLE_COHORT.jsonl'
REPORT=HERE/'P2_CACHE_COVERAGE.csv'

def candidates():
    inputs,targets,status=load()
    with COHORT.open('w',encoding='utf8') as f:
        for rid,x in inputs.items():
            if status[rid]=='ADMITTED':
                t=targets[rid]
                f.write(json.dumps(dict(candidate=vars(x),source=t.source,family=t.family),ensure_ascii=False)+'\n')

def iterate(rows,legacy,version):
    for row in rows:
        x=Candidate(**row['candidate'])
        g=graph(x,legacy.get(x.row_id,{}))
        yield row,g,jobs(x,g,version)

def coverage(store,legacy,version):
    candidates()
    counts=defaultdict(Counter)
    missing=defaultdict(set)
    unique=defaultdict(set)
    for row,g,requests in iterate(jsonl(COHORT),legacy,version):
        source=row['source']
        c=counts[source]
        c['rows']+=1
        c['phase5_ast_rows']+=g['phase5_ast_reused']
        c['phase5_ast_nodes']+=len(g['spans']) if g['phase5_ast_reused'] else 0
        c['statement_nodes']+=len(g['spans'])
        c['phase5_exact_atoms']+=g['phase5_exact_atoms']
        c['atoms']+=len(g['atoms'])
        c['archived_atoms_reused']+=len(g['atoms']) if g['archived_atoms_reused'] else 0
        c['phase5_bundles']+=sum(len(x) for x in g['phase5_bundles'].values())
        for edge,job in zip(g['edges'],requests,strict=True):
            c['candidate_edges']+=1
            c['historical_qwen_rerank_hits']+=edge['historical_qwen_rerank']
            c['phase5_candidate_edges']+=edge['phase5_candidate']
            hit=store.preferred(job)
            historical=hit is None and edge.get('phase6t_prior') is not None
            c['phase6t_compatible_semantic_hits']+=historical
            c['current_semantic_hits']+=hit is not None
            c['uniform_prior_edges']+=0
            c['uncertain_fallback_edges']+=hit is None and not historical
            c['teacher_uncertain_edges']+=hit is not None and hit['relation']=='uncertain'
            unique[source].add(job['key'])
            if hit is None and not historical:
                missing[source].add(job['key'])
        if sum(v['rows'] for v in counts.values())%250==0:
            print('coverage rows',sum(v['rows'] for v in counts.values()),flush=True)
    result=[]
    for source,c in sorted(counts.items()):
        result.append(dict(source=source,**c,unique_jobs=len(unique[source]),
                           new_inference_tasks=len(missing[source])))
    total=Counter()
    for c in counts.values():
        total.update(c)
    result.append(dict(source='TOTAL',**total,unique_jobs=len(set().union(*unique.values())),
                       new_inference_tasks=len(set().union(*missing.values()))))
    with REPORT.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[-1]))
        writer.writeheader()
        writer.writerows(result)
    print(json.dumps(result[-1]),flush=True)

def infer(args,store,legacy,version):
    if not COHORT.is_file():
        raise FileNotFoundError('Run coverage to prepare the prediction-visible cohort')
    rows=[r for r in jsonl(COHORT)
          if (not args.source or r['source']==args.source) and (not args.family or r['family'] in args.family)]
    rows.sort(key=lambda r:(r['source'],r['family'],r['candidate']['row_id']))
    if not rows:
        raise ValueError('No matching Family')
    qwen=None
    attempted=set()
    failures=hits=successes=0
    for row,g,requests in iterate(rows,legacy,version):
        for edge,job in zip(g['edges'],requests,strict=True):
            k=job['key']
            if k in attempted:
                continue
            if store.preferred(job) is not None or edge.get('phase6t_prior') is not None:
                hits+=1
                continue
            if len(attempted)>=args.max_requests:
                print(json.dumps(dict(successes=successes,failed=failures,cache_hits=hits)))
                return
            if qwen is None:
                qwen=Qwen(args.base_url)
            attempted.add(k)
            try:
                store.put(job,qwen(job))
                successes+=1
            except (OSError,ValueError,KeyError,IndexError,TypeError) as exc:
                store.fail(job,exc)
                failures+=1
                print(json.dumps(dict(family=row['family'],key=k,error=str(exc)),ensure_ascii=False),flush=True)
    print(json.dumps(dict(successes=successes,failed=failures,cache_hits=hits)))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['coverage','infer'])
    p.add_argument('--cache',type=str,default=str(CACHE_PATH))
    p.add_argument('--source',choices=['SWE','CoCo','CodeContests','APPS'])
    p.add_argument('--family',action='append')
    p.add_argument('--base-url',default='http://127.0.0.1:18081/v1')
    p.add_argument('--max-requests',type=int)
    args=p.parse_args()
    if args.action=='infer' and (args.max_requests is None or args.max_requests<=0):
        p.error('infer requires a positive --max-requests budget')
    store=Cache(args.cache,write=args.action=='infer')
    try:
        version=identity()
        if args.action=='coverage':
            legacy=prepare_relation_cache()
            export_relation_cache(legacy)
            coverage(store,legacy,version)
        else:
            infer(args,store,relation_cache(),version)
    finally:
        store.close()

if __name__=='__main__':
    main()
