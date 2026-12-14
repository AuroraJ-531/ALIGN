from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import yaml
from sklearn.metrics import (average_precision_score,classification_report,
    f1_score,matthews_corrcoef,precision_score,recall_score,roc_auc_score)

from data import ARTIFACTS, E, HERE, Candidate, digest, jsonl, load, normalized, relation_cache, write_manifest
from model import Model, RelationTeacher, loss

ARMS=('full','original','no_verifier','bypass','verifier_only','no_hgt','no_teacher','no_llm',
      'no_atomic_loss','no_lora','no_cfg_dfg','random_rewire','no_validity_mask')

def offline_atoms(inputs):
    # Frozen decision evaluator artifacts are used for training targets only.
    # The model/verifier forward never receives this mapping.
    root=E/'atomic_verifier_decision_pilot'
    with (root/'01_FIXED_CASES.csv').open(encoding='utf-8-sig',newline='') as f:
        ids={x['case_id']:x for x in csv.DictReader(f)}
    validated={x['case_id'] for x in jsonl(root/'EVALUATOR_EXECUTION_LOG.jsonl')
               if x['kind']=='FROZEN_GENERATED_WITNESS_REPLAY' and x['evaluation']=='VERIFIED_REPLAY'}
    predictions=root/'05_VERIFIER_PREDICTIONS.jsonl'
    assert hashlib.sha256(predictions.read_bytes()).hexdigest()==(root/'PREDICTIONS.sha256').read_text().split()[0]
    atoms={x['case_id']:x for x in jsonl(root/'03_REQUIREMENT_ATOMS.jsonl')}
    mapping={}
    for p in jsonl(predictions):
        if p['case_id'] not in validated:
            continue
        m=ids[p['case_id']]
        rid=m['sample_id']
        if rid in inputs and digest(inputs[rid].code)==m['code_sha256']:
            a=atoms[p['case_id']]
            span=a['requirement_span']
            if inputs[rid].requirement[span['start']:span['end']]==span['text']:
                mapping[rid]=(span['start'],span['end'],tuple(p['code_location']))
    return mapping

def atomic_target(output,review):
    values=torch.full_like(output['edge_violation_logits'],-1)
    if review:
        start,end,lines=review
        g=output['graph']
        for k,e in enumerate(g['edges']):
            a=g['atoms'][e['atom']]
            s=g['spans'][e['span']]
            if (a.char_start<=end-1 and a.char_end>start
                and lines[0]<=s.start_line<=lines[1] and s.end_line<=lines[1]
                and s.parser_mode=='AST_STATEMENT'):
                values[k]=1.
    return values

def params(model):
    return {k:p for k,p in model.named_parameters() if p.requires_grad}

def restore(model,payload):
    own=params(model)
    if own.keys()!=payload.keys():
        raise ValueError('Checkpoint trainable parameter set differs')
    with torch.no_grad():
        for k,value in payload.items():
            own[k].copy_(value)

def config(args):
    cfg=yaml.safe_load((HERE/'MODEL_CONFIG.yaml').read_text())
    cfg['arm']=args.arm
    if args.llm_k is not None: cfg['llm_k']=args.llm_k
    if args.arm=='no_lora':
        cfg['lora']['enabled']=False
    for key in ('rank','alpha','layers','heads','atom_temperature','program_temperature','evidence_weight','edge_pool'):
        val=getattr(args,key)
        if val is not None:
            (cfg['lora'] if key in ('rank','alpha') else cfg)[key]=val
    training=yaml.safe_load((HERE/'TRAINING_CONFIG.yaml').read_text())
    for key in ('lambda_atomic','lambda_consistency'):
        val=getattr(args,key)
        if val is not None:
            training[key]=val
    return cfg,training

def metrics(rows):
    result={}
    for source in sorted({r['source'] for r in rows}):
        subset=[r for r in rows if r['source']==source]
        y=[r['label'] for r in subset]
        p=[r['probability'] for r in subset]
        evidence=[e for r in subset for e in r['evidence']]
        m=dict(n=len(y),families=len({r['family'] for r in subset}),
            support_CONFORM=y.count(0),support_VIOLATE=y.count(1),
            evidence_coverage=(sum(e['evidence_valid'] for e in evidence)/len(evidence) if evidence else None),
            unknown_ratio=(sum(e['status']=='UNKNOWN' for e in evidence)/len(evidence) if evidence else None),
            verified_violation_precision=None,witness_replay_rate=None,location_accuracy=None)
        if set(y)=={0,1} and all(x is not None for x in p):
            pred=[r['prediction'] for r in subset]
            report=classification_report(y,pred,labels=[0,1],output_dict=True,zero_division=0)
            m.update(MCC=matthews_corrcoef(y,pred),Macro_F1=f1_score(y,pred,average='macro',zero_division=0),
                F1_CONFORM=report['0']['f1-score'],F1_VIOLATE=report['1']['f1-score'],
                Precision=precision_score(y,pred,zero_division=0),Recall=recall_score(y,pred,zero_division=0),
                ROC_AUC=roc_auc_score(y,p),PR_AUC=average_precision_score(y,p))
        else:
            m['binary_status']='NOT_COMPUTABLE'
        deltas=[r['atomic_logit_delta'] for r in subset if 'atomic_logit_delta' in r]
        m['atomic_contribution_rows']=len(deltas)
        m['atomic_mean_abs_logit_delta']=sum(map(abs,deltas))/len(deltas) if deltas else None
        m['verified_static_violations']=sum(e['evidence_valid'] and e['status']=='VIOLATE' for e in evidence)
        result[source]=m
    return result

@torch.no_grad()
def evaluate(model,inputs,targets,ids,cache,threshold,detail=False):
    model.eval()
    rows=[]
    for rid in ids:
        t=targets[rid]
        out=model(inputs[rid],cache.get(rid))
        p=float(out['program_probability_violate'][0])
        if model.cfg['arm']=='verifier_only':
            # Unknown remains an abstention. Complete proof is needed for SAT.
            states=[e['status'] for e in out['evidence'] if e['evidence_valid']]
            p=1. if 'VIOLATE' in states else 0. if 'SAT' in states else None
        row=dict(row_id=rid,label=t.label,source=t.source,family=t.family,split=t.split,
            probability=p,prediction=int(p>=threshold) if p is not None else None,evidence=out['evidence'])
        if detail:
            row['requirements']=[x.to_dict() for x in out['graph']['atoms']]
            row['statements']=[x.to_dict() for x in out['graph']['spans']]
            row['candidates']=[dict(e,violation_probability=float(risk)) for e,risk in
                               zip(out['graph']['edges'],out['edge_violation_risk'])]
            row['structure_masks']={k:out['graph'][k] for k in ('ast_present','def_use_available','cfg_available')}
        if detail and model.cfg['arm']=='full' and bool(out['evidence_valid'].any()):
            model.cfg['arm']='bypass'
            try:
                bypass=model(inputs[rid],cache.get(rid))
            finally:
                model.cfg['arm']='full'
            row['atomic_logit_delta']=float(out['program_logit'][0]-bypass['program_logit'][0])
        rows.append(row)
    return rows,metrics(rows)

def save(path,value):
    tmp=path.with_suffix('.tmp')
    torch.save(value,tmp)
    tmp.replace(path)

def train(args,cfg,training,model,inputs,targets,status,cache):
    root=args.run
    root.mkdir(parents=True,exist_ok=True)
    if (root/'last.pt').exists() and not args.resume:
        raise FileExistsError('Existing checkpoint; pass --resume')
    ids=[r for r,t in targets.items() if status[r]=='ADMITTED' and t.split=='TRAIN']
    dev=[r for r,t in targets.items() if status[r]=='ADMITTED' and t.split=='DEVELOPMENT']
    grouped=defaultdict(list)
    for rid in ids:
        t=targets[rid]
        grouped[t.source,t.family].append(rid)
    groups=list(grouped.values())
    reviewed=offline_atoms({r:inputs[r] for r in ids}) if cfg['arm']!='random_rewire' else {}
    trainable=params(model)
    lora=[v for k,v in trainable.items() if 'lora_' in k]
    other=[v for k,v in trainable.items() if 'lora_' not in k]
    opt=torch.optim.AdamW([dict(params=lora,lr=training['encoder_lr']),
                           dict(params=other,lr=training['head_lr'])],weight_decay=training['weight_decay'])
    epochs=training['epochs']
    batch=training['batch_families']
    steps_per_epoch=(len(groups)+batch-1)//batch
    from transformers import get_cosine_schedule_with_warmup
    schedule=get_cosine_schedule_with_warmup(opt,int(.1*epochs*steps_per_epoch),epochs*steps_per_epoch)
    teacher=RelationTeacher(training['teacher_eta'])
    manifest=hashlib.sha256((ARTIFACTS/'DATASET_MANIFEST.csv').read_bytes()).hexdigest()
    q0_path=os.environ.get('REQALIGN_P2_CACHE')
    q0_sha256=hashlib.sha256(Path(q0_path).read_bytes()).hexdigest() if q0_path else None
    spec=dict(model=cfg,training=training,seed=args.seed,manifest=manifest,q0_sha256=q0_sha256,
              warmstart_phase6t_lora=args.warmstart_phase6t_lora)
    first,best=0,float('-inf')
    next_batch=0
    if args.resume:
        ck=torch.load(root/'last.pt',map_location='cpu',weights_only=True)
        if ck['spec']!=spec:
            raise ValueError('Resume config or dataset manifest changed')
        restore(model,ck['weights'])
        opt.load_state_dict(ck['optimizer'])
        schedule.load_state_dict(ck['schedule'])
        teacher.state=ck['teacher']
        first,best=ck['epoch'],ck['best']
        next_batch=ck.get('next_batch',0)
        torch.set_rng_state(ck['cpu_rng'])
        if args.device=='cuda':
            torch.cuda.set_rng_state(ck['cuda_rng'])
    for epoch in range(first,epochs):
        model.train()
        order=list(groups)
        random.Random(args.seed+epoch).shuffle(order)
        for start in range(next_batch if epoch==first else 0,len(order),batch):
            family_batch=order[start:start+batch]
            opt.zero_grad(set_to_none=True)
            for members in family_batch:
                losses,negative,positive=[],[],[]
                for rid in members:
                    out=model(inputs[rid],cache.get(rid),teacher.state.get(rid))
                    target=targets[rid].label
                    (positive if target else negative).append(out['program_logit'].reshape(()))
                    lam=0. if cfg['arm']=='no_atomic_loss' else training['lambda_atomic']
                    losses.append(loss(out,target,atomic_target(out,reviewed.get(rid)),lam,
                                       training['lambda_consistency']))
                value=torch.stack(losses).mean()
                if positive and negative:
                    difference=torch.stack(positive).mean()-torch.stack(negative).mean()
                    value=value+training['lambda_pair']*torch.nn.functional.softplus(-difference)
                (value/len(family_batch)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),training['clip'])
            opt.step()
            schedule.step()
            if (start//batch+1)%50==0:
                print(json.dumps(dict(epoch=epoch+1,families_done=min(start+batch,len(order)),
                    families_total=len(order))),flush=True)
                save(root/'last.pt',dict(spec=spec,epoch=epoch,next_batch=start+batch,best=best,
                    weights={k:p.detach().cpu() for k,p in trainable.items()},
                    optimizer=opt.state_dict(),schedule=schedule.state_dict(),teacher=teacher.state,
                    cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if args.device=='cuda' else None))
        model.eval()
        changes=[]
        if cfg['arm']!='no_teacher':
            with torch.no_grad():
                for rid in ids:
                    changes.append(teacher.update(rid,model(inputs[rid],cache.get(rid),teacher.state.get(rid))))
        (root/f'teacher_epoch_{epoch+1}.json').write_text(json.dumps(changes,indent=2))
        _,report=evaluate(model,inputs,targets,dev,cache,training['threshold'])
        (root/f'development_epoch_{epoch+1}.json').write_text(json.dumps(report,indent=2))
        values=[r['MCC'] for r in report.values() if 'MCC' in r]
        score=float(sum(values)/len(values)) if values else float('-inf')
        weights={k:p.detach().cpu() for k,p in trainable.items()}
        if score>best or (epoch==first and not (root/'best.pt').exists()):
            best=score
            save(root/'best.pt',dict(spec=spec,epoch=epoch+1,weights=weights,best=best))
        save(root/'last.pt',dict(spec=spec,epoch=epoch+1,weights=weights,best=best,
             optimizer=opt.state_dict(),schedule=schedule.state_dict(),teacher=teacher.state,
             cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if args.device=='cuda' else None))
        print(json.dumps(dict(epoch=epoch+1,development=report)),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['manifest','train','evaluate','predict'])
    p.add_argument('--arm',choices=ARMS,default='full')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--seed',type=int,default=20261020)
    p.add_argument('--run',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--warmstart-phase6t-lora',action='store_true')
    p.add_argument('--input',type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--llm-k',type=int,choices=(1,3,5))
    p.add_argument('--edge-pool',choices=['logmeanexp','max'])
    p.add_argument('--split',choices=['DEVELOPMENT','EVALUATION','POSITIVE_ONLY'],default='EVALUATION')
    for k in ('rank','alpha','layers','heads'):
        p.add_argument('--'+k,type=int)
    for k in ('atom_temperature','program_temperature','evidence_weight','lambda_atomic','lambda_consistency'):
        p.add_argument('--'+k.replace('_','-'),dest=k,type=float)
    args=p.parse_args()
    if args.action in ('train','evaluate') and args.run is None:
        p.error('--run required')
    if args.action=='predict' and args.input is None:
        p.error('--input required')
    if args.action=='train' and args.arm in ('bypass','verifier_only'):
        p.error('bypass and verifier_only are inference methods')
    if args.action=='train' and args.seed not in yaml.safe_load((HERE/'TRAINING_CONFIG.yaml').read_text())['seeds']:
        p.error('Seed must be declared in TRAINING_CONFIG.yaml')
    cfg,tr=config(args)
    if args.action!='predict':
        inputs,targets,status=load()
        if args.action=='manifest':
            write_manifest(inputs,targets,status)
            return
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    cache=relation_cache()
    ck=None
    if args.action in ('evaluate','predict'):
        checkpoint=args.checkpoint or (args.run/'best.pt' if args.run is not None else None)
        if checkpoint:
            ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
            cfg=ck['spec']['model'].copy()
            tr=ck['spec']['training']
        elif args.arm!='verifier_only':
            p.error('--checkpoint required')
    model=Model(cfg).to(args.device)
    if ck:
        restore(model,ck['weights'])
    if args.warmstart_phase6t_lora and args.action=='train' and not args.resume:
        path=E/'phase6t_full_framework_final_v1/t0_full_epoch_3.pt'
        from model import load_phase6t_lora
        print(json.dumps(dict(warmstart=str(path),tensors=load_phase6t_lora(model,path))),flush=True)
    if args.action in ('evaluate','predict') and args.arm in ('bypass','verifier_only'):
        model.cfg['arm']=args.arm
    if args.action=='train':
        train(args,cfg,tr,model,inputs,targets,status,cache)
    elif args.action=='evaluate':
        if ck and hashlib.sha256((ARTIFACTS/'DATASET_MANIFEST.csv').read_bytes()).hexdigest()!=ck['spec']['manifest']:
            raise ValueError('Evaluation manifest differs from checkpoint')
        ids=[r for r,t in targets.items() if status[r]=='ADMITTED' and t.split==args.split]
        rows,report=evaluate(model,inputs,targets,ids,cache,tr['threshold'],True)
        args.run.mkdir(parents=True,exist_ok=True)
        prefix=args.run/f'{args.arm}_{args.split.lower()}'
        with prefix.with_suffix('.jsonl').open('x') as f:
            for row in rows:
                f.write(json.dumps(row)+'\n')
        prefix.with_suffix('.json').write_text(json.dumps(report,indent=2))
        if args.split=='EVALUATION':
            apps=[r for r,t in targets.items() if status[r]=='ADMITTED' and t.split=='POSITIVE_ONLY']
            apps_rows,apps_report=evaluate(model,inputs,targets,apps,cache,tr['threshold'],True)
            prefix=args.run/f'{args.arm}_positive_only'
            with prefix.with_suffix('.jsonl').open('x') as f:
                for row in apps_rows:
                    f.write(json.dumps(row)+'\n')
            prefix.with_suffix('.json').write_text(json.dumps(apps_report,indent=2))
    else:
        model.eval()
        with torch.no_grad():
            for x in jsonl(args.input):
                if set(x)!={'row_id','requirement','code'}:
                    raise ValueError('Predict input accepts only row_id, requirement, code')
                out=model(Candidate(**x),cache.get(x['row_id']))
                probability=float(out['program_probability_violate'][0])
                if args.arm=='verifier_only':
                    known={e['status'] for e in out['evidence'] if e['evidence_valid']}
                    probability=1. if 'VIOLATE' in known else 0. if 'SAT' in known else None
                print(json.dumps(dict(row_id=x['row_id'],graph_probability=probability,
                    atoms=[a.to_dict() for a in out['graph']['atoms']],spans=[s.to_dict() for s in out['graph']['spans']],
                    edges=out['graph']['edges'],edge_probability=out['edge_violation_risk'].tolist(),
                    evidence=out['evidence'])))

if __name__=='__main__':
    main()
