from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from data import graph
from hgt import RelationConditionedHGT
from mil import HierarchicalEdgeMIL
from verifier import Evidence, verify_graph
from p2_semantic import Cache, UNCERTAIN, distribution, identity, jobs, topk_indices
from rewire import rewire_bipartite

from encoder import CodeT5PlusNodeEncoder, load_codet5_plus_with_lora

class EvidenceFusion(nn.Module):
    def __init__(self,dimension):
        super().__init__()
        self.relation=nn.Linear(4,dimension,bias=False)
        self.evidence=nn.Linear(7,dimension,bias=False)

    def forward(self,q,evidence,valid,weight,use_mask):
        evidence_delta=self.evidence(evidence)*weight
        if use_mask:
            evidence_delta=evidence_delta*valid[:,None]
        return self.relation(q)+evidence_delta

def edge_tensor(values,device):
    return torch.as_tensor(values,dtype=torch.long,device=device).reshape(-1,2).t().contiguous()

class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.cfg=cfg
        self.semantic_cache=Cache()
        self.semantic_version=identity()
        self._formal_graphs={}
        self._formal_tokens={}
        d=cfg['hidden_dim']
        tok,enc,hidden=load_codet5_plus_with_lora(cfg['backbone'],cfg['lora'])
        if not cfg['lora']['enabled']:
            enc.requires_grad_(False)
        self.encoder=CodeT5PlusNodeEncoder(tok,enc,hidden,d,cfg['atom_tokens'],cfg['code_tokens'])
        self.hgt=RelationConditionedHGT(d,cfg['heads'],cfg['layers'],4,cfg['dropout'])
        self.mil=HierarchicalEdgeMIL(d,cfg['atom_temperature'],cfg['program_temperature'],cfg['dropout'],cfg['edge_pool'])
        self.fusion=EvidenceFusion(d)
        self.relation_head=nn.Sequential(nn.Linear(4*d,d),nn.GELU(),nn.Linear(d,3))

    def _encode_bounded(self,candidate,texts,kind,device):
        # Preserve existing per-node truncation and masked pooling. Use local
        # length buckets to avoid padding a whole program to its longest node.
        import os
        if device.type!='cuda' or os.environ.get('REQALIGN_FORMAL_BOUNDED')!='1':
            return self.encoder.forward_texts(texts,kind,device)
        from torch.utils.checkpoint import checkpoint
        key=(candidate,kind)
        if key not in self._formal_tokens:
            tok=self.encoder.tokenizer
            ids=tok(texts,truncation=True,max_length=self.encoder.max_lengths[kind],padding=False)['input_ids']
            lengths=[len(x) for x in ids]
            order=sorted(range(len(texts)),key=lambda i:(lengths[i],i))
            self._formal_tokens[key]=(ids,lengths,order)
        ids,lengths,order=self._formal_tokens[key]
        rows=[]
        for offset in range(0,len(order),24):
            indices=order[offset:offset+24]
            pack=self.encoder.tokenizer.pad({'input_ids':[ids[i] for i in indices]},
                padding=True,return_tensors='pt')
            tokens=pack['input_ids'].to(device)
            mask=pack['attention_mask'].to(device)
            def pool(token_ids,token_mask):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    hidden=self.encoder.encoder(input_ids=token_ids,attention_mask=token_mask).last_hidden_state
                m=token_mask.unsqueeze(-1)
                return (hidden.float()*m).sum(1)/m.sum(1).clamp_min(1)
            chunk=checkpoint(pool,tokens,mask,use_reentrant=False) if self.training else pool(tokens,mask)
            rows.append(chunk)
        vectors=self.encoder.projections[kind](torch.cat(rows)[torch.as_tensor(order,device=device).argsort()])
        present=torch.as_tensor([bool(t.strip()) for t in texts],device=device)
        vectors=torch.where(present[:,None],vectors,self.encoder.missing[kind][None])
        return vectors,dict(node_type=kind,count=len(texts),missing_count=int((~present).sum()),
            max_observed_tokens=max(lengths),configured_max_tokens=self.encoder.max_lengths[kind],
            bounded_encoding=True)

    def forward(self,candidate,cache=None,prior=None):
        import os
        device=next(self.parameters()).device
        use_cache=device.type=='cuda' and os.environ.get('REQALIGN_FORMAL_BOUNDED')=='1' and self.cfg['arm']!='random_rewire'
        g=self._formal_graphs.get(candidate) if use_cache else None
        if g is None:
            g=graph(candidate,cache or {},self.cfg['top_k'])
            if use_cache:
                self._formal_graphs[candidate]=g
        atoms,aa=self._encode_bounded(candidate,[x.raw_text for x in g['atoms']] or [''],
                                      'requirement_atom',device)
        spans,sa=self._encode_bounded(candidate,[x.text for x in g['spans']] or [''],
                                      'code_statement',device)
        pairs=[(x['atom'],x['span']) for x in g['edges']]
        mode=self.cfg['arm']
        if mode=='random_rewire':
            rewired=rewire_bipartite(pairs,len(atoms),len(spans),self.cfg['rewire_seed'])
            pairs=list(rewired.rewired)
            g['rewire_status']=rewired.status
            g['edges']=[dict(atom=i,span=j,source='RANDOM_REWIRE',score=0.,reliability=0.,bm25=0.) for i,j in pairs]
        idx=edge_tensor(pairs,device)
        i,j=idx
        rel=torch.softmax(self.relation_head(torch.cat((atoms[i],spans[j],
            (atoms[i]-spans[j]).abs(),atoms[i]*spans[j]),dim=-1)),dim=-1)
        edges=g['edges']
        reliability=atoms.new_tensor([x['reliability'] for x in edges])
        if mode!='random_rewire' and not g.get('semantic_frozen'):
            selected=set(topk_indices(edges,self.cfg.get('llm_k',3))) if mode!='no_llm' else set()
            for n,(edge,job) in enumerate(zip(edges,jobs(candidate,g,self.semantic_version),strict=True)):
                judgment=self.semantic_cache.preferred(job) if n in selected else None
                historical=edge.get('phase6t_prior') if n in selected and judgment is None else None
                source=('QWEN_SEMANTIC_CACHE' if judgment else 'PHASE6T_SEMANTIC_CACHE'
                        if historical else 'UNCERTAIN_FALLBACK')
                edge.update(semantic_prior=historical['probabilities'] if historical else distribution(judgment),
                    semantic_source=source,
                    llm_judgment=judgment,semantic_key=job['key'],
                    confidence_calibration='HISTORICAL_UNCALIBRATED' if historical else 'FIXED_SOFT_MAP_UNCALIBRATED')
            g['semantic_frozen']=use_cache
        q0=atoms.new_tensor([list(x.get('semantic_prior',UNCERTAIN))+[x['reliability']*x['score']]
                             for x in edges]).reshape(-1,4)
        q_prior=q0[:,:3] if prior is None else prior.to(device)
        q=torch.cat(((q_prior+rel)*.5,q0[:,3:]),dim=1)
        q=torch.where((reliability>0)[:,None],q,torch.zeros_like(q))
        evidence_map=verify_graph(candidate,g) if mode not in ('original','random_rewire','no_verifier','no_llm') else {}
        evidence=[evidence_map.get(pair,Evidence()) for pair in pairs]
        valid=torch.tensor([e.evidence_valid for e in evidence],dtype=torch.bool,device=device)
        ev=atoms.new_tensor([[e.status=='SAT',e.status=='VIOLATE',e.status=='UNKNOWN',
             e.evidence_valid,e.evidence_type=='STATIC_THRESHOLD_PROOF',
             e.witness_reference is not None,e.confidence] for e in evidence]).reshape(-1,7)
        if mode!='no_hgt':
            structured=mode!='no_cfg_dfg'
            nodes=self.hgt(atoms,spans,edge_tensor(g['ast'],device),
                idx,q,reliability>0,edge_tensor(g['def_use'] if structured else (),device),
                edge_tensor(g['cfg'] if structured else (),device))
            a,s=nodes['requirement_atom'],nodes['code_statement']
        else:
            a,s=atoms,spans
        # Preserve the no-evidence relation-aware path and the historical MIL.
        delta=self.fusion(q,ev,valid,self.cfg['evidence_weight'],mode!='no_validity_mask')
        if mode in ('original','no_verifier','bypass'):
            delta=self.fusion.relation(q)
        out=self.mil(a,s,idx,edge_delta=delta)
        return dict(out,graph=g,candidate_index=idx,q0=q0,q_prior=q_prior,
                    relation_probability=rel,reliability=reliability,evidence_valid=valid,
                    evidence=[asdict(e) for e in evidence],evidence_features=ev,
                    encoding_audit={'atom':aa,'statement':sa})

class RelationTeacher:
    """Phase6T-style EMA of per-training-graph relation distributions."""
    def __init__(self,eta):
        self.eta=eta
        self.state={}

    @torch.no_grad()
    def update(self,row_id,out):
        before=out['q_prior'].detach()
        reliability=out['reliability'].detach()
        p=out['relation_probability'].detach()
        ev=out['evidence_features'].detach()
        known=out['evidence_valid']
        proof=torch.stack((ev[:,0],ev[:,1],torch.zeros_like(ev[:,0])),1)
        proposal=torch.where(known[:,None],.5*(p+proof),p)
        rate=self.eta*reliability[:,None]
        after=(1-rate)*before+rate*proposal
        self.state[row_id]=after.cpu()
        return dict(row_id=row_id,edges=len(p),changed_edges=int(((after-before).abs().sum(1)>0).sum()),
                    mean_l1=float((after-before).abs().sum(1).mean()) if len(p) else 0.)

def loss(out,label,atomic_targets,lambda_a,lambda_c):
    edge_logits=out['edge_violation_logits']
    graph_loss=F.binary_cross_entropy_with_logits(out['program_logit'],
        out['program_logit'].new_tensor([label]))
    mask=atomic_targets>=0
    atomic=F.binary_cross_entropy_with_logits(edge_logits[mask],atomic_targets[mask]) if mask.any() else edge_logits.sum()*0
    reliable=out['reliability']>0
    consistency=(F.kl_div(out['relation_probability'][reliable].clamp_min(1e-8).log(),
                          out['q_prior'][reliable].detach(),reduction='none').sum(-1)
                 *out['reliability'][reliable]).mean() if reliable.any() else edge_logits.sum()*0
    return graph_loss+lambda_a*atomic+lambda_c*consistency

def load_phase6t_lora(model,path):
    if model.cfg['lora']!={'enabled':True,'rank':8,'alpha':16,'dropout':.05,'target_modules':['q','v']}:
        raise ValueError('Phase6T adapter requires the original LoRA configuration')
    source=torch.load(path,map_location='cpu',weights_only=True)['trainable_state_dict']
    old={name.removeprefix('node_encoder.'):value for name,value in source.items()
         if name.startswith('node_encoder.') and 'lora_' in name}
    new={name.removeprefix('encoder.'):value for name,value in model.named_parameters()
         if name.startswith('encoder.') and 'lora_' in name}
    if not new or old.keys()!=new.keys() or any(old[n].shape!=new[n].shape for n in new):
        raise ValueError('Phase6T LoRA state incompatible')
    with torch.no_grad():
        for name,parameter in new.items():
            parameter.copy_(old[name])
    return len(new)
