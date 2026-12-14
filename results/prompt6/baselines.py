import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.special import expit
from sklearn.base import clone

from worker import OUT,P1,P2,SEEDS,admitted,fit,write_jsonl
from shared import RQ3,read_blind

P3=P1/"prompt3"
CF=Path("experiments/paper_reviewer_audit_20261126/fixed_code_inputs.json")
ROOT=OUT/"baselines"


def linear(arm):
    model=joblib.load(P2/f"{arm}_LR.joblib")
    labels=admitted("TRAIN",with_labels=True)
    folds=fit.train_folds(labels)
    ids=sorted(labels)
    train=read_blind("train")
    assert train.keys()==labels.keys()
    dst=ROOT/arm
    dst.mkdir(parents=True,exist_ok=True)
    cf={r["row_id"]:r for r in json.loads(CF.read_text(encoding="utf-8"))}
    assert len(cf)==80
    vec=model.get("vectorizer")
    encoder=None
    if arm in ("CodeBERT","CodeT5plus") and (not (dst/"oof.jsonl").exists() or (arm=="CodeT5plus" and not (dst/"cf.jsonl").exists())):
        from transformers import AutoModel,AutoTokenizer
        snapshots={"CodeBERT":Path.home()/".cache/huggingface/hub/models--microsoft--codebert-base/snapshots/3b0952feddeffad0063f274080e3c23d75e7eb39",
                   "CodeT5plus":Path("models/snapshots/2b92f36e2782341a50551759fdba0dd15e821f99").resolve()}
        tokenizer=AutoTokenizer.from_pretrained(snapshots[arm],local_files_only=True,trust_remote_code=True)
        encoder=AutoModel.from_pretrained(snapshots[arm],local_files_only=True,trust_remote_code=True).eval()
        if hasattr(encoder,"encoder") and getattr(encoder.config,"is_encoder_decoder",False):
            encoder=encoder.encoder
        encoder.requires_grad_(False).cuda()
    @torch.inference_mode()
    def dense(rows,keys):
        arrays=[]
        for offset in range(0,len(keys),12):
            batch=[rows[rid][f] for rid in keys[offset:offset+12] for f in ("requirement","code")]
            packed=tokenizer(batch,padding=True,truncation=True,max_length=128,return_tensors="pt").to("cuda")
            h=encoder(**packed).last_hidden_state
            mask=packed["attention_mask"].unsqueeze(-1)
            z=(h*mask).sum(1)/mask.sum(1).clamp_min(1)
            arrays.append(z.reshape(len(batch)//2,-1).cpu().numpy())
        return np.vstack(arrays)
    def texts(rows,keys):
        return [rows[k]["requirement"]+"\n"+rows[k]["code"] for k in keys]
    if not (dst/"oof.jsonl").exists():
        if arm=="Qwen7B":
            import heads
            features=heads.linear_features("train",ids)[:,:model["columns"]]
        elif vec is None:
            features=dense(train,ids)
        else:
            features=None
        oof={}
        y=np.array([labels[rid]["label"] for rid in ids])
        for fold in range(5):
            held=np.array([folds[rid]==fold for rid in ids])
            fit_ids=[r for r,h in zip(ids,held) if not h]
            held_ids=[r for r,h in zip(ids,held) if h]
            if vec is not None:
                fitted=clone(vec)
                a=fitted.fit_transform(texts(train,fit_ids))
                b=fitted.transform(texts(train,held_ids))
            else:
                a,b=features[~held],features[held]
                if model.get("scaler") is not None:
                    scaler=clone(model["scaler"]).fit(a)
                    a,b=scaler.transform(a),scaler.transform(b)
            clf=clone(model["classifier"]).fit(a,y[~held])
            oof.update((r,dict(row_id=r,logit=float(z),fold=fold)) for r,z in zip(held_ids,clf.decision_function(b),strict=True))
        assert oof.keys()==labels.keys()
        write_jsonl(dst/"oof.jsonl",oof.values())
    if arm in ("TFIDF","CodeT5plus") and not (dst/"cf.jsonl").exists():
        keys=sorted(cf)
        x=vec.transform(texts(cf,keys)) if vec is not None else dense(cf,keys)
        p=model["classifier"].predict_proba(x)[:,1]
        write_jsonl(dst/"cf.jsonl",(dict(row_id=r,probability=float(v)) for r,v in zip(keys,p,strict=True)))


def graph_cf(arm):
    spec=importlib.util.spec_from_file_location("archived_graph_arms",P3/"graph_arms.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg=torch.load(RQ3/"T1/best.pt",map_location="cpu",weights_only=True)["spec"]["model"]
    source=json.loads(CF.read_text(encoding="utf-8"))
    inputs={r["row_id"]:module.data.Candidate(**r) for r in source}
    assert len(inputs)==80
    graphs={r:(x,module.data.graph(x,{},5)) for r,x in inputs.items()}
    for seed in SEEDS:
        dst=ROOT/arm/f"cf_{seed}.jsonl"
        dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists():
            continue
        ck=torch.load(P3/"runs"/arm/f"{seed}_-1/last.pt",map_location="cpu",weights_only=True)
        assert ck["epoch"]==3 and ck["spec"]["seed"]==seed and ck["spec"]["fold"]==-1
        torch.manual_seed(seed)
        model=module.Adapted(cfg,arm).cuda()
        module.run.restore(model,ck["weights"])
        write_jsonl(dst,module.predict(model,graphs,graphs))
        del model
        torch.cuda.empty_cache()


if __name__=="__main__":
    torch.set_num_threads(2)
    arm=sys.argv[1]
    if arm in ("TFIDF","CodeBERT","CodeT5plus","Qwen7B"):
        linear(arm)
    else:
        graph_cf(arm)
