import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import get_cosine_schedule_with_warmup
import yaml

OUT = Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"prompt2"))
from shared import FORMAL, RQ3, SEEDS, admitted, contents, file_hash, read_blind, write_json, write_jsonl
from features import Cache, graphed, identity, semantic
from fit_bootstrap import archive
from dataset import train_folds
from heads import optimal_threshold

data, run = archive()
from hgt import _edge_softmax
from model import Model, edge_tensor
sys.path.insert(0,str(Path("experiments/phase6t_full_framework_final_v1").resolve()))
import full_model as archived


class TypedGraph(archived.RelationGraphEncoder):
    def __init__(self, dim):
        super().__init__(dim)
        for relation in ("CFG","DEF_USE","DEF_USE_REVERSE"):
            for attr in ("query","key","value","mean_value"):
                getattr(self,attr)[relation] = nn.Linear(dim,dim,bias=False)

    def forward(self, atoms, codes, ast, candidates, semantic_values, mode="hgt"):
        n = len(atoms)
        combined = torch.cat((atoms,codes),0)
        candidates = torch.stack((candidates[0],candidates[1]+n))
        relations = dict(AST_PARENT=ast+n,AST_CHILD=ast.flip(0)+n,
            CANDIDATE_ATOM_TO_CODE=candidates,CANDIDATE_CODE_TO_ATOM=candidates.flip(0),
            CFG=self.cfg_edges+n,DEF_USE=self.dfg+n,DEF_USE_REVERSE=self.dfg.flip(0)+n)
        total = torch.zeros_like(combined)
        for kind, pair in relations.items():
            if pair.shape[1]==0:
                continue
            src,dst = pair
            if mode=="mean":
                vals = self.mean_value[kind](combined[src])
                weight = torch.bincount(dst,minlength=len(combined))[dst].reciprocal()
            else:
                vals = self.value[kind](combined[src])
                q = self.query[kind](combined[dst])
                k = self.key[kind](combined[src])
                weight = _edge_softmax(((q*k).sum(1)/combined.shape[1]**.5)[:,None],dst)[:,0]
            total = total.index_add(0,dst,vals*weight[:,None])
        hidden = self.norm(combined+.1*F.gelu(total))
        return hidden[:n],hidden[n:]


class Adapted(archived.FullReqAlign):
    def __init__(self,cfg,arm):
        seed_encoder = Model(cfg)
        seed_encoder.semantic_cache.close()
        super().__init__(type("Base",(),{"node_encoder":seed_encoder.encoder})(),arm,None,cfg["hidden_dim"])
        self.graph_encoder = TypedGraph(cfg["hidden_dim"])
        self.node_forward = seed_encoder._encode_bounded
        # A bound method does not register an unused T1 head as a model child.
        # Only the shared node encoder and archived adaptation are optimized.

    def forward(self,candidate,g):
        device = next(self.parameters()).device
        a,_ = self.node_forward(candidate,[r.raw_text for r in g["atoms"]] or [""],"requirement_atom",device)
        s,_ = self.node_forward(candidate,[r.text for r in g["spans"]] or [""],"code_statement",device)
        pair = edge_tensor([(x["atom"],x["span"]) for x in g["edges"]],device)
        self.graph_encoder.cfg_edges = edge_tensor(g["cfg"],device)
        self.graph_encoder.dfg = edge_tensor(g["def_use"],device)
        # Archive semantics: both structural adaptations mask the teacher.
        q = a.new_full((pair.shape[1],3),1/3)
        mask = a.new_zeros(pair.shape[1])
        return self.forward_encoded(a,s,edge_tensor(g["ast"],device),pair,q,mask)["program_logit"].reshape(())

    def train(self,mode=True):
        super().train(mode)
        self.node_forward.__self__.training = mode
        return self


def predict(model,graphs,ids):
    model.eval()
    with torch.no_grad():
        for i,rid in enumerate(ids,1):
            score = float(model(*graphs[rid]))
            if i%100==0:
                print("predicted",i,flush=True)
            yield dict(row_id=rid,logit=score,probability=float(torch.sigmoid(torch.tensor(score,dtype=torch.float64))))


def save(path,state):
    part = path.with_suffix(".partial")
    with part.open("wb") as f:
        torch.save(state,f)
        f.flush()
        os.fsync(f.fileno())
    part.replace(path)


def train(arm,seed,fold,train_ids,graphs,labels,config,training):
    folder = OUT/"runs"/arm/f"{seed}_{fold}"
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/"last.pt"
    torch.manual_seed(seed)
    model = Adapted(config,arm).cuda()
    weights = run.params(model)
    lo = [v for k,v in weights.items() if "lora_" in k]
    other = [v for k,v in weights.items() if "lora_" not in k]
    optimizer = torch.optim.AdamW([dict(params=lo,lr=training["encoder_lr"]),
                                  dict(params=other,lr=training["head_lr"])],
                                 weight_decay=training["weight_decay"])
    groups = defaultdict(list)
    for rid in train_ids:
        groups[labels[rid]["source"],labels[rid]["family"]].append(rid)
    groups = list(groups.values())
    steps = 3*len(groups)
    schedule = get_cosine_schedule_with_warmup(optimizer,int(.1*steps),steps)
    spec = dict(arm=arm,seed=seed,fold=fold,ids=sorted(train_ids),code_sha256=file_hash(Path(__file__)))
    epoch0,batch0 = 0,0
    if path.exists():
        state = torch.load(path,map_location="cpu",weights_only=True)
        assert state["spec"]==spec
        run.restore(model,state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        epoch0,batch0 = state["epoch"],state["batch"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
    def snapshot(epoch,batch):
        save(path,dict(spec=spec,epoch=epoch,batch=batch,weights={k:p.detach().cpu() for k,p in weights.items()},
                    optimizer=optimizer.state_dict(),schedule=schedule.state_dict(),
                    cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
    for epoch in range(epoch0,3):
        model.train()
        order = list(groups)
        random.Random(seed+epoch).shuffle(order)
        for step,members in enumerate(order,1):
            if epoch==epoch0 and step<=batch0:
                continue
            optimizer.zero_grad(set_to_none=True)
            z = torch.stack([model(*graphs[rid]) for rid in members])
            y = torch.tensor([labels[rid]["label"] for rid in members],device=z.device,dtype=z.dtype)
            value = F.binary_cross_entropy_with_logits(z,y)
            if (y==0).any() and (y==1).any():
                value = value+training["lambda_pair"]*F.softplus(z[y==0].mean()-z[y==1].mean())
            if value.requires_grad:
                value.backward()
                torch.nn.utils.clip_grad_norm_(weights.values(),training["clip"],error_if_nonfinite=True)
                optimizer.step()
            schedule.step()
            if step%50==0:
                snapshot(epoch,step)
                print(arm,seed,fold,epoch+1,step,len(order),flush=True)
        snapshot(epoch+1,0)
    return model


def graph_rows(split):
    store = Cache(OUT.parent/"prompt2/test_q0.sqlite3") if split=="test" else Cache()
    v = identity()
    out = {}
    for rid,x,g in graphed(split,5):
        g["archival_q0"] = semantic(x,g,store,v)
        out[rid] = (x,g)
    store.close()
    return out


def main(arm):
    assert arm in ("HANTRACER_ADAPTED","HGNNLINK_ADAPTED")
    torch.set_num_threads(2)
    train_rows = admitted("TRAIN",with_labels=True)
    folds = train_folds(train_rows)
    write_json(OUT/f"{arm}_TRAIN_FOLDS.json",folds)
    graphs = graph_rows("train")
    assert graphs.keys()==train_rows.keys()
    config = torch.load(RQ3/"T1/best.pt",map_location="cpu",weights_only=True)["spec"]["model"]
    training = yaml.safe_load((FORMAL/"TRAINING_CONFIG.yaml").read_text())
    # Finish all fitting before opening either held-out input file.
    ids = list(folds)
    for seed in SEEDS:
        oof = {}
        for fold in range(5):
            path = OUT/"runs"/arm/f"{seed}_{fold}"/"oof.jsonl"
            subset = [rid for rid in ids if folds[rid]==fold]
            if not path.exists():
                model = train(arm,seed,fold,[rid for rid in ids if folds[rid]!=fold],graphs,train_rows,config,training)
                write_jsonl(path,predict(model,graphs,subset))
                del model
                torch.cuda.empty_cache()
            for line in path.open():
                row = __import__("json").loads(line)
                assert row["row_id"] not in oof
                oof[row["row_id"]] = row["logit"]
        assert oof.keys()==train_rows.keys()
        z = np.asarray([oof[rid] for rid in ids])
        y = np.asarray([train_rows[rid]["label"] for rid in ids])
        from sklearn.linear_model import LogisticRegression
        calibration = LogisticRegression(solver="lbfgs",random_state=seed).fit(z[:,None],y)
        slope,intercept = float(calibration.coef_[0,0]),float(calibration.intercept_[0])
        if slope<=0:
            slope,intercept = 1.,0.
        threshold = optimal_threshold(y,slope*z+intercept)
        write_json(OUT/f"{arm}_{seed}_calibration.json",dict(slope=slope,intercept=intercept,
            threshold_logit=threshold,train_n=len(ids),seed=seed))
        model = train(arm,seed,-1,ids,graphs,train_rows,config,training)
        del model
        torch.cuda.empty_cache()
    del graphs
    for split in ("dev","test"):
        graphs = graph_rows(split)
        for seed in SEEDS:
            path = OUT/f"{arm}_{seed}_{split}.jsonl"
            if path.exists():
                continue
            model = Adapted(config,arm).cuda()
            state = torch.load(OUT/"runs"/arm/f"{seed}_-1"/"last.pt",map_location="cpu",weights_only=True)
            assert state["epoch"]==3
            run.restore(model,state["weights"])
            write_jsonl(path,predict(model,graphs,sorted(graphs)))
            del model
            torch.cuda.empty_cache()

if __name__=="__main__":
    main(sys.argv[1])
