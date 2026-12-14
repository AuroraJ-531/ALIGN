"""Frozen vectors and graphs. This executable only loads prediction-visible rows."""
import os
import sys
from zipfile import is_zipfile
from collections import OrderedDict

import numpy as np
import torch

import fit_bootstrap
from shared import CODER, FORMAL, P2, file_hash, history_for, visible, write_jsonl

data, run = fit_bootstrap.archive()
from p2_semantic import Cache, distribution, identity, jobs, topk_indices
from verifier import Evidence, verify_graph

def graphed(split,k=3,ids=None):
    rows = visible(split,data.Candidate)
    if ids is not None:
        rows = {rid:rows[rid] for rid in ids}
    history = {} if split=="test" else history_for(rows,data)
    for rid in sorted(rows):
        row = rows[rid]
        yield rid,row,data.graph(row,history.get(rid,{}),k)

def semantic(candidate,g,store,version):
    selected = set(topk_indices(g["edges"],1))
    q0 = []
    for n,(edge,job) in enumerate(zip(g["edges"],jobs(candidate,g,version),strict=True)):
        judged = store.preferred(job) if n in selected else None
        historical = edge.get("phase6t_prior") if n in selected and judged is None else None
        q0.append(list(historical["probabilities"] if historical else distribution(judged)) +
                  [edge["reliability"]*edge["score"]])
    return np.asarray(q0,dtype=np.float32).reshape(-1,4)

def create_jobs():
    version = identity()
    items = {}
    for _,candidate,g in graphed("test",5):
        selected = set(topk_indices(g["edges"],1))
        for idx,j in enumerate(jobs(candidate,g,version)):
            if idx in selected:
                items.setdefault(j["key"],j)
    write_jsonl(P2/"teacher_test_jobs.jsonl",items.values())

class Encoder:
    def __init__(self):
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(CODER,local_files_only=True)
        self.model = AutoModel.from_pretrained(
            CODER,torch_dtype=torch.bfloat16,local_files_only=True,device_map={"":0},
            attn_implementation="sdpa").eval().requires_grad_(False)
        self.lru = OrderedDict()

    @torch.inference_mode()
    def vectors(self, keys, tokenized):
        missing = list(dict.fromkeys(k for k in keys if k not in self.lru))
        missing.sort(key=lambda k:len(tokenized[k]))
        vectors = {k:self.lru[k] for k in keys if k in self.lru}
        for i in range(0,len(missing),32):
            group = missing[i:i+32]
            batch = self.tokenizer.pad({"input_ids":[tokenized[k] for k in group]},
                                      padding=True,return_tensors="pt").to("cuda")
            hidden = self.model(**batch,use_cache=False).last_hidden_state
            mask = batch.attention_mask.unsqueeze(-1)
            pooled = (hidden.float()*mask).sum(1)/mask.sum(1).clamp_min(1)
            for key,value in zip(group,pooled.cpu().numpy().astype(np.float16),strict=True):
                vectors[key] = value
        for k in dict.fromkeys(keys):
            self.lru[k] = vectors[k]
            self.lru.move_to_end(k)
        while len(self.lru)>12000:
            self.lru.popitem(last=False)
        return np.stack([vectors[k] for k in keys])

    def encode(self,candidate,g):
        atoms = [a.raw_text for a in g["atoms"]] or [""]
        code = [s.text for s in g["spans"]] or [""]
        tokenized = {}
        def keys(texts,limit):
            ids = [(limit,text) for text in texts]
            missing = list(dict.fromkeys(k for k in ids if k not in self.lru and k not in tokenized))
            if missing:
                batch = self.tokenizer([k[1] for k in missing],max_length=limit,
                                       truncation=True,add_special_tokens=False)["input_ids"]
                tokenized.update({k:v or [self.tokenizer.eos_token_id] for k,v in zip(missing,batch,strict=True)})
            return ids
        a = keys(atoms,128)
        s = keys(code,192)
        p = []
        counts = []
        for text in (candidate.requirement,candidate.code):
            ids = self.tokenizer(text,add_special_tokens=False,verbose=False)["input_ids"]
            if not ids:
                ids = [self.tokenizer.eos_token_id]
            starts = sorted(set(np.linspace(0,max(0,len(ids)-256),min(4,(len(ids)+255)//256),dtype=int)))
            counts.append(len(starts))
            for start in starts:
                chunk = tuple(ids[start:start+256])
                key = ("chunk",chunk)
                p.append(key)
                tokenized[key] = list(chunk)
        vectors = self.vectors(a+s+p,tokenized)
        atom,span,prog = np.split(vectors,[len(a),len(a)+len(s)])
        req,src = np.split(prog,[counts[0]])
        program = np.concatenate([req.mean(axis=0,dtype=np.float32),src.mean(axis=0,dtype=np.float32)])
        return atom,span,program

def arrays(candidate,g,prior):
    pairs = [(e["atom"],e["span"]) for e in g["edges"]]
    found = verify_graph(candidate,g)
    evidence = [found.get(pair,Evidence()) for pair in pairs]
    return dict(pair=np.asarray(pairs,dtype=np.int64).reshape(-1,2),
                ast=np.asarray(g["ast"],dtype=np.int64).reshape(-1,2),
                cfg=np.asarray(g["cfg"],dtype=np.int64).reshape(-1,2),
                dfg=np.asarray(g["def_use"],dtype=np.int64).reshape(-1,2),
                q0=prior, reliability=np.asarray([e["reliability"] for e in g["edges"]],dtype=np.float32),
                ev=np.asarray([[e.status=="SAT",e.status=="VIOLATE",e.status=="UNKNOWN",e.evidence_valid,
                                e.evidence_type=="STATIC_THRESHOLD_PROOF",e.witness_reference is not None,
                                e.confidence] for e in evidence],dtype=np.float32).reshape(-1,7))

def extract(splits):
    q0 = FORMAL/"formal/fair_recovery_20261113_090226/fit.sqlite3"
    assert file_hash(q0)=="db59806556313ee25d05d3e8f7bb422da9ed703235b7f21080adea3de0325728"
    encoder = None
    version = identity()
    for split in splits:
        dir_path = P2/"vectors"/split
        dir_path.mkdir(parents=True,exist_ok=True)
        roster = visible(split,data.Candidate)
        pending = [rid for rid in roster if not is_zipfile(dir_path/(fit_bootstrap.row_key(rid)+".npz"))]
        if not pending:
            continue
        if encoder is None:
            encoder = Encoder()
        store = Cache(P2/"test_q0.sqlite3") if split=="test" else Cache()
        for i,(rid,candidate,g) in enumerate(graphed(split,ids=pending),1):
            # Row filenames are independent of raw code and locators.
            key = fit_bootstrap.row_key(rid)
            target = dir_path/(key+".npz")
            if not is_zipfile(target):
                a,s,p = encoder.encode(candidate,g)
                graph_arrays = arrays(candidate,g,semantic(candidate,g,store,version))
                with target.with_suffix(".partial").open("wb") as out:
                    np.savez(out,atoms=a,statements=s,program=p,**graph_arrays)
                    out.flush()
                    os.fsync(out.fileno())
                target.with_suffix(".partial").replace(target)
            if i%20==0 or i==len(pending):
                print("vectors",split,len(roster)-len(pending)+i,flush=True)
        store.close()

if __name__=="__main__":
    if sys.argv[1]=="jobs":
        create_jobs()
    else:
        extract(sys.argv[1:])
