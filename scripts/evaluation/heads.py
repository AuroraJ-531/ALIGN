"""TRAIN-only fitting and blind scoring of frozen-encoder heads."""
import os
import random
import sys
from collections import defaultdict
from functools import lru_cache

import joblib
import numpy as np
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from shared import P2, SEEDS, admitted, contents, read_blind, write_json, write_jsonl
from dataset import train_folds
from fit_bootstrap import archive,row_key

data,run = archive()
from hgt import RelationConditionedHGT
from mil import HierarchicalEdgeMIL
from model import EvidenceFusion, loss

TRAIN_EPOCHS = 3
LR_GRID = (.01,.1,1.,10.,100.)

@lru_cache(maxsize=None)
def vectors(split,rid):
    with np.load(P2/"vectors"/split/(row_key(rid)+".npz"),allow_pickle=False) as z:
        return {k:torch.from_numpy(z[k]) for k in z.files}

class GraphHead(nn.Module):
    def __init__(self,d_input):
        super().__init__()
        d = 256
        self.atom = nn.Sequential(nn.Linear(d_input,d),nn.LayerNorm(d))
        self.statement = nn.Sequential(nn.Linear(d_input,d),nn.LayerNorm(d))
        self.global_residual = nn.Sequential(nn.LayerNorm(2*d_input),nn.Linear(2*d_input,1))
        self.hgt = RelationConditionedHGT(d,4,2,4,.1)
        self.mil = HierarchicalEdgeMIL(d,1.,.5,.1,"logmeanexp")
        self.fusion = EvidenceFusion(d)
        self.relation_head = nn.Sequential(nn.Linear(4*d,d),nn.GELU(),nn.Linear(d,3))

    def forward(self,row):
        a = self.atom(row["atoms"].float())
        s = self.statement(row["statements"].float())
        pairs = row["pair"].t().contiguous()
        i,j = pairs
        x,y = a[i],s[j]
        relation = self.relation_head(torch.cat((x,y,(x-y).abs(),x*y),dim=-1)).softmax(-1)
        q0 = row["q0"]
        p = q0[:,:3]
        reliability = row["reliability"]
        reliable = reliability>0
        q = torch.cat(((p+relation)*.5,q0[:,3:]),dim=-1)
        q = torch.where(reliable[:,None],q,torch.zeros_like(q))
        valid = row["ev"][:,3].bool()
        evidence_delta = self.fusion(q,row["ev"],valid,1.,True)
        nodes = self.hgt(a,s,row["ast"].t().contiguous(),pairs,q,reliable,
                         row["dfg"].t().contiguous(),row["cfg"].t().contiguous())
        result = self.mil(nodes["requirement_atom"],nodes["code_statement"],pairs,edge_delta=evidence_delta)
        result["program_logit"] = result["program_logit"] + self.global_residual(row["program"].float())[0]
        return dict(result,relation_probability=relation,q_prior=p,reliability=reliability)

def batch(split,rid,device):
    return {k:v.to(device) for k,v in vectors(split,rid).items()}

@torch.inference_mode()
def predict(model,split,ids,device):
    model.eval()
    return {rid:float(model(batch(split,rid,device))["program_logit"].item()) for rid in ids}

def save_pt(path,record):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        torch.save(record,stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)

def train_one(seed,fold,rows,folds,width,device):
    root = P2/"heads"/f"{seed}_{fold}"
    root.mkdir(parents=True,exist_ok=True)
    path = root/"weights.pt"
    fit_ids = [rid for rid in rows if folds[rid]!=fold]
    held_ids = [rid for rid in rows if folds[rid]==fold]
    groups = defaultdict(list)
    for rid in fit_ids:
        key = rows[rid]["source"],rows[rid]["family"]
        groups[key].append(rid)
    assert not set(fit_ids)&set(held_ids)
    model = GraphHead(width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.01)
    batches = (len(groups)+3)//4
    from transformers import get_cosine_schedule_with_warmup
    steps = TRAIN_EPOCHS*batches
    schedule = get_cosine_schedule_with_warmup(optimizer,max(1,int(.1*steps)),steps)
    start_epoch = 0
    if path.exists():
        ck = torch.load(path,map_location="cpu",weights_only=True)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        schedule.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"]
    for epoch in range(start_epoch,TRAIN_EPOCHS):
        model.train()
        torch.manual_seed(seed+epoch)
        keys = sorted(groups)
        random.Random(seed+epoch).shuffle(keys)
        for i in range(0,len(keys),4):
            group_batch = keys[i:i+4]
            optimizer.zero_grad(set_to_none=True)
            for key in group_batch:
                group = groups[key]
                for rid in group:
                    out = model(batch("train",rid,device))
                    target = torch.full_like(out["edge_violation_logits"],-1)
                    value = loss(out,rows[rid]["label"],target,0.,.05)/(len(group)*len(group_batch))
                    if not torch.isfinite(value):
                        raise ValueError(f"Nonfinite objective at {seed}/{fold}/{epoch}/{i}")
                    value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
        save_pt(path,dict(epoch=epoch+1,model=model.state_dict(),optimizer=optimizer.state_dict(),
                          scheduler=schedule.state_dict()))
        print("graph fit",seed,fold,epoch+1,flush=True)
    if held_ids and not (root/"oof.json").exists():
        write_json(root/"oof.json",predict(model,"train",held_ids,device))
    return model

def optimal_threshold(y,x):
    order = np.argsort(-x,kind="stable")
    y,x = y[order],x[order]
    boundaries = np.r_[np.flatnonzero(x[:-1]!=x[1:]),len(x)-1]
    tp = y.cumsum()[boundaries]
    fp = boundaries+1-tp
    fn = y.sum()-tp
    tn = len(y)-y.sum()-fp
    score = tp/np.maximum(1,2*tp+fp+fn)+tn/np.maximum(1,2*tn+fp+fn)
    choices = [(float(v),float(t)) for v,t in zip(score,x[boundaries],strict=True)]
    choices.append(((len(y)-y.sum())/(2*len(y)-y.sum()),float(np.nextafter(x.max(),np.inf))))
    _,threshold = max(choices,key=lambda pair:(pair[0],-abs(pair[1]),pair[1]))
    return threshold

def graph_fit():
    rows = admitted("TRAIN",with_labels=True)
    folds = train_folds(rows)
    write_json(P2/"TRAIN_FOLDS.json",folds)
    width = int(vectors("train",next(iter(rows)))["atoms"].shape[1])
    device = torch.device("cuda")
    ids = list(rows)
    y = np.array([rows[rid]["label"] for rid in ids])
    for seed in SEEDS:
        oof = {}
        for fold in range(5):
            path = P2/"heads"/f"{seed}_{fold}"/"oof.json"
            if not path.exists():
                torch.manual_seed(seed)
                train_one(seed,fold,rows,folds,width,device)
            oof.update(contents(path))
        assert oof.keys()==rows.keys()
        z = np.array([oof[rid] for rid in ids])
        platt = LogisticRegression(solver="lbfgs",random_state=seed).fit(z[:,None],y)
        slope,intercept = float(platt.coef_[0,0]),float(platt.intercept_[0])
        # Preserve score ordering if the OOF calibrator gives a nonpositive slope.
        if slope<=0:
            slope,intercept = 1.,0.
        threshold = optimal_threshold(y,slope*z+intercept)
        write_json(P2/f"calibration_{seed}.json",dict(slope=slope,intercept=intercept,
                   threshold_logit=threshold,oof_n=len(y),seed=seed))
        torch.manual_seed(seed)
        train_one(seed,-1,rows,folds,width,device)

def graph_predict():
    device = torch.device("cuda")
    for split in ("dev","test"):
        roster = read_blind(split)
        width = int(vectors(split,next(iter(roster)))["atoms"].shape[1])
        for seed in SEEDS:
            lock = contents(P2/f"calibration_{seed}.json")
            model = GraphHead(width).to(device)
            states = torch.load(P2/"heads"/f"{seed}_-1"/"weights.pt",map_location="cpu",weights_only=True)
            model.load_state_dict(states["model"])
            z = predict(model,split,roster,device)
            def stream():
                for rid,score in z.items():
                    adj = lock["slope"]*score+lock["intercept"]
                    yield dict(row_id=rid,probability=float(expit(adj)),prediction=int(adj>=lock["threshold_logit"]))
            write_jsonl(P2/f"ALIGN-Qwen7B_{seed}_{split}.jsonl",stream())

def linear_features(split,ids):
    rows = []
    for rid in ids:
        z = vectors(split,rid)
        rows.append(np.concatenate([z["program"].numpy(),
                                    *[z[key].float().mean(0).numpy() for key in ("atoms","statements")]]))
    return np.stack(rows)

def linear():
    rows = admitted("TRAIN",with_labels=True)
    train = list(rows)
    folds = train_folds(rows)
    fold_ids = np.array([folds[rid] for rid in train])
    y = np.array([rows[rid]["label"] for rid in train])
    x = linear_features("train",train)
    oof_scores = {}
    for normalized in (False,True):
        for use_nodes in (False,True):
            cols = x.shape[1] if use_nodes else x.shape[1]//2
            values = x[:,:cols]
            for fold in range(5):
                held = fold_ids==fold
                a,b = values[~held], values[held]
                if normalized:
                    scaler = StandardScaler().fit(a)
                    a,b = scaler.transform(a),scaler.transform(b)
                for c in LR_GRID:
                    lr = LogisticRegression(C=c,solver="liblinear",max_iter=2000,random_state=SEEDS[0]).fit(a,y[~held])
                    oof_scores.setdefault((normalized,use_nodes,c),np.empty(len(y)))[held] = lr.decision_function(b)
    candidates = []
    for key,z in oof_scores.items():
        t = optimal_threshold(y,z)
        candidates.append((f1_score(y,z>=t,average="macro"),key,t))
    score,(normalized,use_nodes,c),threshold = max(candidates)
    cols = x.shape[1] if use_nodes else x.shape[1]//2
    scaler = StandardScaler().fit(x[:,:cols]) if normalized else None
    lr = LogisticRegression(C=c,solver="liblinear",max_iter=2000,random_state=SEEDS[0])
    lr.fit(scaler.transform(x[:,:cols]) if scaler else x[:,:cols],y)
    joblib.dump(dict(classifier=lr,scaler=scaler,threshold_logit=threshold,columns=cols),P2/"Qwen7B_LR.joblib")
    write_json(P2/"Qwen7B_LR_SELECTION.json",dict(train_oof_macro_f1=score,C=c,use_node_means=use_nodes,
               standardized=normalized,threshold_logit=threshold,
               train_oof_grid=[dict(macro_f1=s,standardized=k[0],node_means=k[1],C=k[2],threshold_logit=t)
                               for s,k,t in candidates]))
    for split in ("dev","test"):
        ids = list(read_blind(split))
        matrix = linear_features(split,ids)[:,:cols]
        z = lr.decision_function(scaler.transform(matrix) if scaler else matrix)
        write_jsonl(P2/f"Qwen7B_LR_{split}.jsonl",
                    (dict(row_id=rid,probability=float(expit(v)),prediction=int(v>=threshold)) for rid,v in zip(ids,z)))

if __name__=="__main__":
    torch.set_float32_matmul_precision("high")
    {"fit":graph_fit,"predict":graph_predict,"linear":linear}[sys.argv[1]]()
