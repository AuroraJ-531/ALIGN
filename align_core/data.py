from __future__ import annotations

import ast
import csv
import gzip
import hashlib
import json
import math
from bisect import bisect_right
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent
E=HERE.parent/'experiments'
ARTIFACTS=E/'reqalign_edgemil_constraint_full'
from atomize import RequirementAtom, split_requirement

atomize_once=lru_cache(maxsize=1024)(split_requirement)
from retrieval import terms
from spans import CodeSpan, extract_spans

def jsonl(p):
    with p.open(encoding='utf-8-sig') as f:
        return [json.loads(x) for x in f if x.strip()]

def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def normalized(s):
    return ' '.join(s.split())

@dataclass(frozen=True)
class Candidate:
    row_id: str
    requirement: str
    code: str

@dataclass(frozen=True)
class Target:
    source: str
    family: str
    split: str
    label: int
    history: str
    provenance: str
    project: str = ''

def load():
    inputs,targets={},{}
    def add(x,source,family,split,label,history,path,project=''):
        rid=x['row_id']
        if rid in inputs:
            raise ValueError(f'duplicate ID {rid}')
        inputs[rid]=Candidate(rid,x['requirement'],x['candidate_code'])
        targets[rid]=Target(source,family,split,int(label),history,str(path.relative_to(E)),project)

    e4=E/'e4_cross_project_v1'
    e4_index={r['row_id']:r for r in table(e4/'e4_eligible_manifest.csv')}
    mixed={r['row_id']:r['mixed_split'] for r in table(E/'a1_mixed_performance_v3/SWE_MIXED_MANIFEST.csv')}
    for path in sorted((e4/'batches').glob('*/targets.jsonl')):
        visible={r['row_id']:r for r in jsonl(path.parent/'data/coco_prediction_inputs.jsonl')}
        for r in jsonl(path):
            index=e4_index[r['row_id']]
            role=index['old_split'].upper()
            add(visible[r['row_id']],'SWE',r['pair_id'],{'TRAIN':'TRAIN','VALIDATION':'DEVELOPMENT','TEST':'EVALUATION'}[role],
                r['label'],f"E4 historical {role}; SWE mixed {mixed.get(r['row_id'],'UNKNOWN')}; previously observed",path,r['project'])
    c=E/'phase17_relation_contribution_pilot_v1/data'
    vis={r['row_id']:r for r in jsonl(c/'coco_prediction_inputs.jsonl')}
    for r in jsonl(c/'coco_targets.jsonl'):
        add(vis[r['row_id']],'CoCo',r['family_id'],r['split'],r['label'],r['historical_exposure'],c/'coco_targets.jsonl')
    c=E/'final_evaluation_v1/independent_test_v1'
    vis={r['row_id']:r for r in jsonl(c/'prediction_inputs.jsonl')}
    for r in jsonl(c/'targets.jsonl'):
        add(vis[r['row_id']],'CoCo',r['task_id'],'EVALUATION',r['label'],
            'Historical frozen 29-row evaluation; previously observed',c/'targets.jsonl')
    phase=E/'phase16_relation_repair_and_benchmark_v1/data'
    vis={r['row_id']:r for r in jsonl(phase/'phase14c_prediction_inputs.jsonl')}
    originals={'PUBLIC_ACCEPTED_SUBMISSION','PUBLIC_REJECTED_SUBMISSION'}
    for r in jsonl(phase/'phase14c_targets.jsonl'):
        if r['setting']=='ordinary' and r['candidate_origin'] in originals:
            add(vis[r['row_id']],'CodeContests',r['family_id'],r['split'],r['label'],
                'Phase14C historical '+r['split'],phase/'phase14c_targets.jsonl')
    ext=E/'phase14c_extended_evaluation/extended_rows.jsonl'
    for r in jsonl(ext):
        if r['setting']=='ordinary' and r['candidate_origin'] in originals and r['verification_status']=='VERIFIED':
            add(r,'CodeContests',r['family_id'],'EVALUATION',r['label'],'Extended historical evaluation',ext)
    pilot=E/'real_atomic_constraint_pilot/02_UNIFIED_MANIFEST.csv'
    for r in table(pilot):
        if r['source']=='APPS':
            r['row_id']=r['sample_id']
            add(r,'APPS',r['family_id'],'POSITIVE_ONLY',0,'; '.join(json.loads(r['historical_roles'])),pilot)

    status={rid:'ADMITTED' for rid in inputs}
    by_family=defaultdict(list)
    for rid,t in targets.items():
        by_family[(t.source,t.family)].append(rid)
    for members in by_family.values():
        roles={targets[r].split for r in members}
        by_code=defaultdict(set)
        for rid in members:
            by_code[normalized(inputs[rid].code)].add(targets[rid].label)
        if len(roles)>1 or any(len(v)>1 for v in by_code.values()):
            for rid in members:
                status[rid]='QUARANTINED_FAMILY_EXPOSURE_OR_IDENTICAL_OPPOSITE_LABELS'
    # Exact normalized problem and candidate matches across the two contest sources.
    contest=defaultdict(list)
    for rid,x in inputs.items():
        if targets[rid].source in ('APPS','CodeContests'):
            contest['requirement',normalized(x.requirement)].append(rid)
            contest['code',normalized(x.code)].append(rid)
    for members in contest.values():
        if len({targets[r].source for r in members})>1:
            for rid in members:
                status[rid]='QUARANTINED_CONTEST_OVERLAP'
    by_identity=defaultdict(list)
    for rid,x in inputs.items():
        if status[rid]=='ADMITTED':
            by_identity[targets[rid].source, normalized(x.code),normalized(x.requirement)].append(rid)
    for members in by_identity.values():
        if len({targets[r].split for r in members})>1:
            for rid in members:
                status[rid]='QUARANTINED_EXACT_CROSS_SPLIT'
    projects=defaultdict(set)
    for rid,t in targets.items():
        if status[rid]=='ADMITTED' and t.source=='SWE':
            projects[t.project].add(t.split)
    assert all(len(v)==1 for v in projects.values())
    return inputs,targets,status

def write_manifest(inputs,targets,status):
    fields=['row_id','source','family','split','label','history','provenance','project',
            'status','code_sha256','requirement_sha256','independent_test']
    with (ARTIFACTS/'DATASET_MANIFEST.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for rid,t in targets.items():
            x=inputs[rid]
            w.writerow(dict(row_id=rid,**vars(t),status=status[rid],
                code_sha256=digest(x.code),requirement_sha256=digest(x.requirement),independent_test=False))

HISTORICAL_VISIBLE=ARTIFACTS/'P2_HISTORICAL_VISIBLE.jsonl.gz'

def prepare_relation_cache():
    """Offline projection from historical assets into a label-free graph cache."""
    paths=[E/'phase17_relation_contribution_pilot_v1/data/coco_graphs_qwen.jsonl',
           E/'final_evaluation_v1/independent_test_v1/data/coco_graphs_qwen.jsonl',
           E/'phase16_relation_repair_and_benchmark_v1/data/phase14c_graphs_qwen.jsonl',
           E/'phase14c_extended_evaluation/data/phase14c_graphs_qwen.jsonl']
    paths+=sorted((E/'e4_cross_project_v1/batches').glob('*/data/coco_graphs_qwen.jsonl'))
    result={}
    for p in paths:
        if p.is_file():
            name='phase14c_prediction_inputs.jsonl' if p.name.startswith('phase14c') else 'coco_prediction_inputs.jsonl'
            visible=p.parent/name
            if not visible.is_file() and p.parent.parent.name=='independent_test_v1':
                visible=p.parent.parent/'prediction_inputs.jsonl'
            visible_rows={x['row_id']:x for x in jsonl(visible)} if visible.is_file() else {}
            for r in jsonl(p):
                atoms={a['atom_id']:normalized(a['text']) for a in r['atoms']}
                spans={s['span_id']:normalized(s['text']) for s in r['spans']}
                matches=defaultdict(dict)
                for method,relation in r.get('relations',{}).items():
                    if method not in ('R2_HYBRID','R3_QWEN'):
                        continue
                    for edge in relation.get('edges',()):
                        key=(atoms[edge['atom_id']],spans[edge['span_id']])
                        matches[key][method]=float(edge['score'])
                prior=visible_rows.get(r['row_id'])
                req=prior['requirement'] if prior else None
                archived=None
                if req is not None and r['atoms'] and all(
                    'raw_text' in a and req[a['char_start']:a['char_end']]==a['raw_text']
                    for a in r['atoms']):
                    archived=[RequirementAtom(**a) for a in r['atoms']]
                result[r['row_id']]=dict(matches=matches,archived_atoms=archived,
                    fingerprints=(digest(req),digest(prior['candidate_code'])) if prior else None)
    d2=E/'phase5cj_corrected_graph_dataset_v1/versions/D2/graphs.jsonl'
    p6=E/'phase6t_full_framework_final_v1'
    requests=defaultdict(list)
    for request in jsonl(p6/'teacher_requests.jsonl'):
        requests[request['sample_id']].extend(zip(request['edge_ids'],json.loads(request['user'])['edges'],strict=True))
    observed={(x['sample_id'],x['edge_id']):[float(x[k]) for k in
                ('p_support','p_contradict','p_insufficient')]
              for x in table(p6/'teacher_relation_manifest.csv')
              if x['observed_mask']=='1' and x['prompt_contains_label']=='False'}
    with d2.open(encoding='utf8') as f:
        for line in f:
            old=json.loads(line)
            sid=old['sample_id']
            row_id='coco|'+sid
            if row_id not in result:
                continue
            expected=(digest(old['requirement_text']),old['program_source_sha256'])
            if (result[row_id]['fingerprints']!=expected
                or expected!=(old['source_provenance']['requirement_sha256'],digest(old['program_source']))):
                continue
            packed=phase5_graph(old)
            if packed is None:
                continue
            result[row_id]['phase5']=packed
            matches=result[row_id]['matches']
            atoms={x['atom_id']:x['text'] for x in old['atom_nodes']}
            nodes={x['code_node_id']:x for x in old['code_nodes']}
            old_edges={x['edge_id']:x for x in old['candidate_edges']}
            children=defaultdict(list)
            for e in old['structural_edges']:
                children[e['source_node_id']].append(e['target_node_id'])
            for eid,request in requests[sid]:
                prior=observed.get((sid,eid))
                if prior is None or eid not in old_edges:
                    continue
                e=old_edges[eid]
                atom=normalized(atoms[e['atom_id']])
                span=normalized(nodes[e['code_node_id']]['text'])
                context=[normalized(nodes[k]['text'])[:220]
                         for k in children[e['code_node_id']][:2] if k in nodes]
                if (request['atom'],request['code'],request['ast_context'])!=(atom,span,context):
                    continue
                if any(not math.isfinite(x) or x<0 for x in prior) or not math.isclose(sum(prior),1,abs_tol=.002):
                    continue
                payload=dict(atom=atom,statement=span,context=context)
                matches[atom,span]['PHASE6T_HISTORICAL']=dict(probabilities=[x/sum(prior) for x in prior],
                    atom_sha256=digest(atom),code_sha256=expected[1],
                    context_sha256=digest(json.dumps(payload,sort_keys=True,ensure_ascii=False)),
                    source='Qwen3-4B-Phase6T',edge_id=eid)
    return result

def export_relation_cache(rows):
    tmp=HISTORICAL_VISIBLE.with_suffix('.tmp')
    with gzip.open(tmp,'wt',encoding='utf8',compresslevel=3) as f:
        for rid,old in rows.items():
            r=dict(row_id=rid,fingerprints=old['fingerprints'],
                matches=[[a,b,v] for (a,b),v in old['matches'].items()],
                archived_atoms=[asdict(a) for a in old['archived_atoms']] if old['archived_atoms'] else None)
            phase5=old.get('phase5')
            if phase5:
                r['phase5']=dict(phase5,atoms=sorted(phase5['atoms']),
                                 spans=[asdict(x) for x in phase5['spans']])
            f.write(json.dumps(r,ensure_ascii=False)+'\n')
    tmp.replace(HISTORICAL_VISIBLE)

def relation_cache():
    """Inference uses only the offline label-free projection."""
    if not HISTORICAL_VISIBLE.is_file():
        return {}
    result={}
    with gzip.open(HISTORICAL_VISIBLE,'rt',encoding='utf8') as f:
        for line in f:
            r=json.loads(line)
            rid=r.pop('row_id')
            if r['fingerprints']:
                r['fingerprints']=tuple(r['fingerprints'])
            r['matches']={(a,b):v for a,b,v in r['matches']}
            if r['archived_atoms']:
                r['archived_atoms']=[RequirementAtom(**x) for x in r['archived_atoms']]
            phase5=r.get('phase5')
            if phase5:
                phase5['atoms']=set(phase5['atoms'])
                phase5['spans']=[CodeSpan(**x) for x in phase5['spans']]
                phase5['candidates']={a:{int(j):v for j,v in d.items()}
                                      for a,d in phase5['candidates'].items()}
            result[rid]=r
    return result

def phase5_graph(old):
    code=old['program_source']
    code_hash=old['program_source_sha256']
    newlines=[m.start() for m in re.finditer('\n',code)]
    spans=[]
    indexes={}
    for node in sorted(old['code_nodes'],key=lambda x:x['local_index']):
        source=node.get('source_span') or {}
        a,b=source.get('start'),source.get('end')
        if (source.get('unit')!='unicode_codepoint' or not isinstance(a,int)
            or not isinstance(b,int) or not 0<=a<b<=len(code)):
            return None
        span=code[a:b]
        if span!=node['text'] or digest(span)!=node['source_text_sha256']:
            return None
        i=len(spans)
        indexes[node['code_node_id']]=i
        spans.append(CodeSpan(i,span,node['kind'],1+bisect_right(newlines,a-1),
            1+bisect_right(newlines,b-2),a,b,len(node.get('branch_path',[])),len(terms(span)),
            'AST_STATEMENT',node['function_scope'] or '<module>',(),(),
            tuple(x['callee'] for x in node.get('call_sites',[]))))
    if not spans:
        return None
    ast_edges=tuple((indexes[e['source_node_id']],indexes[e['target_node_id']])
        for e in old['structural_edges'] if e['edge_type']=='AST_PARENT'
        and e['source_node_id'] in indexes and e['target_node_id'] in indexes)
    atoms={x['atom_id']:x['text'] for x in old['atom_nodes']}
    candidates=defaultdict(dict)
    for e in old['candidate_edges']:
        if e['code_node_id'] not in indexes or e['atom_id'] not in atoms:
            continue
        score=e.get('retrieval_score')
        if e['retrieval_method']=='BM25_LEXICAL' and isinstance(score,(int,float)) and score>0:
            candidates[atoms[e['atom_id']]][indexes[e['code_node_id']]]=float(score)
    bundles=defaultdict(list)
    for bundle in old['evidence_bundles']:
        atom=atoms.get(bundle['atom_id'])
        if atom is None:
            continue
        fragments=[]
        for frag in bundle['context_fragments']:
            j=indexes.get(frag['code_node_id'])
            if (j is not None and frag['source_code_sha256']==code_hash
                and frag['text']==spans[j].text and frag['source_text_hash']==digest(frag['text'])):
                fragments.append(j)
        if fragments and len(fragments)==len(bundle['context_fragments']):
            bundles[atom].append(dict(bundle_id=bundle['bundle_id'],spans=fragments))
    return dict(spans=spans,ast=ast_edges,atoms=set(atoms.values()),candidates=candidates,bundles=bundles)

def bm25_corpus(spans):
    # Same Phase16 formula, with the document-only terms calculated once per graph.
    docs=[Counter(terms(s.text)) for s in spans]
    if not docs:
        return []
    avg=max(1,sum(sum(d.values()) for d in docs)/len(docs))
    df=Counter(t for d in docs for t in d)
    idf={t:math.log(1.+(len(docs)-n+.5)/(n+.5)) for t,n in df.items()}
    weights=[]
    for d in docs:
        length=1.5*(.25+.75*sum(d.values())/avg)
        weights.append({t:idf[t]*n*2.5/(n+length) for t,n in d.items()})
    return weights

def structured_edges(code,spans):
    """Explicit CFG branch/loop entries and straight-line local reaching definitions."""
    tree=ast.parse(code)
    by_location=defaultdict(list)
    for span in spans:
        by_location[span.start_line,span.end_line,span.statement_type].append(span.span_id)
    def index(node):
        hits=by_location[node.lineno,node.end_lineno,type(node).__name__]
        return hits[0] if len(hits)==1 else None
    cfg,ddg=set(),set()
    for node in ast.walk(tree):
        if isinstance(node,(ast.If,ast.While,ast.For,ast.AsyncFor)):
            for suite in (node.body,node.orelse):
                if suite:
                    i,j=index(node),index(suite[0])
                    if i is not None and j is not None:
                        cfg.add((i,j))
        for attr in ('body','orelse','finalbody'):
            suite=getattr(node,attr,())
            if not isinstance(suite,list):
                continue
            definitions={}
            for statement in suite:
                if isinstance(statement,ast.Assign) and all(isinstance(t,ast.Name) for t in statement.targets):
                    value=statement.value
                    writes=[t.id for t in statement.targets]
                elif isinstance(statement,(ast.Expr,ast.Return)):
                    value=statement.value
                    writes=[]
                else:
                    definitions.clear()
                    continue
                i=index(statement)
                if i is None or value is None or any(isinstance(n,(ast.Lambda,ast.NamedExpr,ast.ListComp,
                    ast.SetComp,ast.DictComp,ast.GeneratorExp)) for n in ast.walk(value)):
                    definitions.clear()
                    continue
                reads={n.id for n in ast.walk(value) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}
                ddg.update((definitions[name],i) for name in reads & definitions.keys())
                # Calls can mutate state or globals; do not propagate older definitions across calls.
                if any(isinstance(n,ast.Call) for n in ast.walk(value)):
                    definitions.clear()
                definitions.update((name,i) for name in writes)
    return tuple(sorted(cfg)),tuple(sorted(ddg))

def graph(candidate,cache,top_k=5):
    req,code=candidate.requirement,candidate.code
    same=cache.get('fingerprints')==(digest(req),digest(code))
    phase5=cache.get('phase5') if same else None
    archived=cache.get('archived_atoms') if same else None
    cache=cache['matches'] if same else {}
    atoms=archived if archived else atomize_once(req)
    ex=None if phase5 else extract_spans(code)
    spans=phase5['spans'] if phase5 else ex.spans
    ast_edges=phase5['ast'] if phase5 else ex.ast_parent_edges
    parsed=True if phase5 else ex.parser_success
    corpus=bm25_corpus(spans)
    bundle_matches={}
    edges=[]
    span_texts=[normalized(s.text) for s in spans]
    span_counts=Counter(span_texts)
    atom_counts=Counter(normalized(a.raw_text) for a in atoms)
    for i,atom in enumerate(atoms):
        query=terms(atom.raw_text)
        scores=[sum(d.get(t,0.) for t in query) for d in corpus]
        historical=phase5['candidates'].get(atom.raw_text,{}) if phase5 else {}
        if phase5 and atom.raw_text in phase5['bundles']:
            bundle_matches[i]=phase5['bundles'][atom.raw_text]
        archived_best=max(historical.values(),default=1.)
        best=max(scores,default=0.)
        ranking=[]
        query_text=normalized(atom.raw_text)
        for j in range(len(spans)):
            key=query_text,span_texts[j]
            historic=(cache.get(key,{}) if atom_counts[key[0]]==span_counts[key[1]]==1 else {})
            lexical=scores[j]/best if best>0 else 0.
            if not lexical and j not in historical and not any(k in historic for k in ('R2_HYBRID','R3_QWEN')):
                continue
            method=('QWEN_CACHE' if 'R3_QWEN' in historic
                    else 'HYBRID_CACHE' if 'R2_HYBRID' in historic
                    else 'PHASE5_BM25' if j in historical else 'BM25')
            weight=historic.get('R2_HYBRID',historical[j]/archived_best if j in historical else lexical)
            confidence={'QWEN_CACHE':1.,'HYBRID_CACHE':.6,'PHASE5_BM25':.25,'BM25':.25}[method]
            ranking.append((j,method,weight,confidence,lexical,historic))
        ranks={'QWEN_CACHE':0,'HYBRID_CACHE':1,'PHASE5_BM25':2,'BM25':3}
        for rank,(j,method,weight,confidence,lexical,historic) in enumerate(sorted(
                ranking,key=lambda r:(ranks[r[1]],-r[2],r[0]))[:top_k],1):
            edges.append(dict(atom=i,span=j,rank=rank,source=method,score=weight,reliability=confidence,bm25=lexical,
                historical_qwen_rerank='R3_QWEN' in historic,
                phase5_candidate=j in historical,phase6t_prior=historic.get('PHASE6T_HISTORICAL')))
    cfg,ddg=structured_edges(code,spans) if parsed else ((),())
    return dict(atoms=atoms,spans=spans,edges=edges,ast=ast_edges,
        def_use=ddg,cfg=cfg,ast_present=parsed,phase5_ast_reused=phase5 is not None,archived_atoms_reused=bool(archived),
        phase5_exact_atoms=sum(a.raw_text in phase5['atoms'] for a in atoms) if phase5 else 0,
        phase5_bundles=bundle_matches,def_use_available=bool(ddg),cfg_available=bool(cfg))
