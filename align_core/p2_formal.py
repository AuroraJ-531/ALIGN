import csv
import itertools
import json
import os
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data import HERE, jsonl, relation_cache, table
from p2_teacher import COHORT, iterate
from p2_semantic import topk_indices, BATCH_SUFFIX, CACHE_PATH, MODEL, SYSTEM, Cache, SNAPSHOT, canonical, identity, validate

ROOT=HERE/'formal'
PROGRESS=HERE/'P2_INFERENCE_PROGRESS.csv'
URL='http://127.0.0.1:18081/v1'
CONCURRENCY=8
PREFIX=SYSTEM+"""
Return a JSON object with key judgments containing an array. For every candidate emit an independent object
with atom_id, statement_id, relation, confidence, reason (at most eight words) and evidence_lines.
Keep IDs exactly as supplied. No Markdown. Evidence lines are candidate-relative."""
VERSION=identity()+BATCH_SUFFIX
# Cache keys stay attached to the original model-visible per-edge contexts.
# Transport version and original job payload are recorded separately in the result ledger.

def submit(pack):
    first=pack[0]['payload']
    atoms={'atom_id':'a0','requirement_atom':first['requirement_atom'],'atom_truncated':first['atom_truncated']}
    items=[]
    for i,j in enumerate(pack):
        ctx={k:v for k,v in j['payload'].items() if k not in ('requirement_atom','atom_truncated')}
        items.append(dict(statement_id=f's{i}',**ctx))
    user=canonical(dict(**atoms,candidates=items))
    body=dict(model=MODEL,messages=[dict(role='system',content=PREFIX),dict(role='user',content=user)],
              temperature=0,max_tokens=min(768,len(pack)*145+32),chat_template_kwargs={'enable_thinking':False})
    request=urllib.request.Request(URL+'/chat/completions',data=canonical(body).encode(),
                                    headers={'Content-Type':'application/json'})
    t=time.monotonic()
    try:
        with urllib.request.urlopen(request,timeout=110) as response:
            r=json.load(response)
        if r['model']!=MODEL:
            raise ValueError('unexpected model')
        content=r['choices'][0]['message']['content'].strip()
        if content.startswith('```') and content.endswith('```'):
            content=content.split('\n',1)[1].rsplit('```',1)[0]
        results=json.loads(content)['judgments']
        by_id={x['statement_id']:x for x in results if x['atom_id']=='a0'}
        if len(by_id)!=len(results):
            raise ValueError('duplicate IDs or invalid atom ID')
        good={}
        errors={}
        for i,j in enumerate(pack):
            try:
                good[j['key']]=validate(by_id[f's{i}'],j)
            except (KeyError,ValueError,TypeError,AttributeError) as exc:
                errors[j['key']]=str(exc)
        return good,errors,r.get('usage',{}),r.get('peak_cuda_mib'),time.monotonic()-t
    except (OSError,ValueError,KeyError,IndexError,TypeError,AttributeError) as exc:
        return {},{j['key']:str(exc) for j in pack},{},None,time.monotonic()-t

def row_order(scope="all"):
    roles={r['row_id']:r['split'] for r in table(HERE/'DATASET_MANIFEST.csv')}
    source_rows=jsonl(COHORT)
    # Round-robin complete Families across sources; prioritize TRAIN within each source.
    priority={'TRAIN':0,'DEVELOPMENT':1,'EVALUATION':2,'POSITIVE_ONLY':3}
    grouped=defaultdict(list)
    for r in source_rows:
        split=roles.get(r['candidate']['row_id'])
        if scope=='fit' and split not in ('TRAIN','DEVELOPMENT'):
            continue
        if scope=='eval' and split not in ('EVALUATION','POSITIVE_ONLY'):
            continue
        grouped[r['source'],r['family']].append(r)
    queues=defaultdict(list)
    for (source,family),items in grouped.items():
        split=roles.get(items[0]['candidate']['row_id'])
        queues[source].append((priority.get(split,4),len(items),family,items))
    queues=[iter(sorted(items,key=lambda r:r[:3])) for _,items in sorted(queues.items())]
    return [row for round_ in itertools.zip_longest(*queues) for family in round_
            if family for row in family[3]]

def main():
    started=time.monotonic()
    max_attempts=3
    scope=os.environ.get('P2_SCOPE','fit')
    k_llm=int(os.environ.get('P2_K','3'))
    if k_llm not in (1,3,5):
        raise ValueError('K_LLM must be 1, 3 or 5')
    failures_path=ROOT/f'p2_top{k_llm}_{scope}_terminal_failures.jsonl'
    outcome='BLOCKED'
    terminal={}
    bad_windows=0
    with urllib.request.urlopen(URL+'/models',timeout=5) as response:
        listed=json.load(response)['data']
    if not any(r['id']==MODEL and r.get('root')==str(SNAPSHOT) for r in listed):
        raise ValueError('Service model or local weight path differs')
    store=Cache(CACHE_PATH,write=True)
    hist=relation_cache()
    rows=row_order(scope)
    version=VERSION
    seen=set()
    totals=Counter()
    peak=0
    done=set()
    attempts=dict(store.db.execute('SELECT key,attempts FROM failures'))
    mode=2
    ledger=(HERE/'P2_SEMANTIC_PRIORS.jsonl').open('a',encoding='utf8',buffering=1)
    progress=PROGRESS.open('a',encoding='utf8',newline='',buffering=1)
    names=['stage','timestamp','requests','attempted_edges','cached_edges','failed_edges','input_tokens','output_tokens','peak_cuda_mib','elapsed_seconds']
    writer=csv.DictWriter(progress,fieldnames=names)
    if PROGRESS.stat().st_size==0:
        writer.writeheader()

    def run_window(executor,packs,stage,retry=False):
        nonlocal peak
        t=time.monotonic()
        pending=[executor.submit(submit,p) for p in packs]
        c=Counter()
        retry_packs=[]
        for pack,future in zip(packs,pending):
            good,errors,usage,mem,elapsed=future.result()
            peak=max(peak,mem or 0)
            c.update(dict(requests=1,attempted_edges=len(pack),cached_edges=len(good),
                failed_edges=len(errors),input_tokens=usage.get('prompt_tokens',0),output_tokens=usage.get('completion_tokens',0)))
            for j in pack:
                k=j['key']
                if k in good:
                    store.put(j,good[k])
                    ledger.write(json.dumps(dict(key=k,model=MODEL,prompt_version=VERSION,
                        atom_sha256=j['atom_sha256'],code_sha256=j['code_sha256'],context_sha256=j['context_sha256'],
                        family=j['family'],source=j['source'],cache_source='LOCAL_QWEN3_8B',**good[k]),ensure_ascii=False)+'\n')
                    done.add(k)
                else:
                    error=errors.get(k,'invalid response')
                    store.fail(j,error)
                    attempts[k]=attempts.get(k,0)+1
                    if attempts[k]<max_attempts:
                        retry_packs.append([j])
                    else:
                        terminal[k]=dict(key=k,source=j['source'],family=j['family'],
                            attempts=attempts[k],error=error,status='UNCERTAIN_FALLBACK')
        totals.update(c)
        writer.writerow(dict(stage=stage,timestamp=int(time.time()),peak_cuda_mib=peak,
                             elapsed_seconds=round(time.monotonic()-t,3),**c))
        if retry and retry_packs and peak<23500:
            c.update(run_window(executor,retry_packs,stage+'_retry',retry=True))
        return c

    def packs():
        for row,g,requests in iterate(rows,hist,version):
            pending=[]
            last=None
            selected=set(topk_indices(g['edges'],k_llm))
            for n,(edge,j) in enumerate(zip(g['edges'],requests,strict=True)):
                if n not in selected:
                    continue
                k=j['key']
                if k in seen or edge.get('phase6t_prior') or store.get(j):
                    continue
                seen.add(k)
                if attempts.get(k,0)>=max_attempts:
                    terminal[k]=dict(key=k,source=row['source'],family=row['family'],
                        attempts=attempts[k],status='UNCERTAIN_FALLBACK')
                    continue
                if pending and (last!=edge['atom'] or len(pending)==mode):
                    yield pending
                    pending=[]
                j.update(family=row['family'],source=row['source'])
                pending.append(j)
                last=edge['atom']
            if pending:
                yield pending

    try:
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as ex:
            seq=packs()
            with PROGRESS.open() as f:
                prior_gate=any(r['stage'].startswith('preflight_')
                    and int(r['attempted_edges'])>0
                    and int(r['cached_edges'])>=.95*int(r['attempted_edges'])
                    and int(r['peak_cuda_mib'])<23500 for r in csv.DictReader(f))
            for attempt in range(3 if not prior_gate else 1):
                if prior_gate:
                    break
                probe=[]
                available=20
                while available:
                    p=next(seq,None)
                    if p is None:
                        break
                    probe.append(p[:available])
                    if len(p)>available:
                        seq=itertools.chain([p[available:]],seq)
                    available-=len(probe[-1])
                if not probe:
                    break
                c=run_window(ex,probe,f'preflight_{attempt+1}')
                if c['cached_edges']>=.95*c['attempted_edges'] and peak<23500:
                    break
                # Narrow the prompt and generation budget for the next attempt.
                mode=max(1,mode//2)
                seq=itertools.chain(([j] for p in probe for j in p if j['key'] not in done),seq)
            else:
                raise RuntimeError('real Qwen preflight remained below gate')
            while True:
                if (ROOT/'p2_pause').exists():
                    outcome='PAUSED'
                    break
                window=list(itertools.islice(seq,CONCURRENCY))
                if not window:
                    outcome='COMPLETE_WITH_UNCERTAIN' if terminal else 'COMPLETE'
                    break
                stats=run_window(ex,window,f'top{k_llm}_'+scope,retry=True)
                bad_windows=bad_windows+1 if not stats['cached_edges'] else 0
                if peak>=23500 or bad_windows>=3:
                    print(json.dumps(dict(event='SAFETY_PAUSE',bad_windows=bad_windows,peak_cuda_mib=peak)),flush=True)
                    break
    finally:
        with failures_path.open('w',encoding='utf8') as f:
            for entry in terminal.values():
                f.write(json.dumps(entry,ensure_ascii=False)+'\n')
        summary=dict(outcome=outcome,totals=totals,peak_cuda_mib=peak,
            elapsed_seconds=round(time.monotonic()-started,1),terminal_failures=len(terminal),
            finished_epoch=int(time.time()))
        path=ROOT/f'p2_top{k_llm}_{scope}_summary.json'
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(summary,indent=2))
        tmp.replace(path)
        ledger.close()
        progress.close()
        store.close()

if __name__=='__main__':
    main()
