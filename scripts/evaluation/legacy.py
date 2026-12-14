"""Replay each available TRAIN-only baseline using its archived protocol."""
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from shared import E, P2, RQ3, admitted, csv_rows, file_hash, read_blind, visible, write_json, write_jsonl
from fit_bootstrap import archive

def lr_arm(arm):
    train = admitted("TRAIN",with_labels=True)
    x = read_blind("train")
    assert train.keys()==x.keys()
    y = [train[rid]["label"] for rid in sorted(train)]
    if arm=="TFIDF":
        def texts(rows,keys):
            return ("\n".join((rows[k]["requirement"],rows[k]["code"])) for k in keys)
        vec = TfidfVectorizer(analyzer="char",ngram_range=(3,5),min_df=2,max_features=30000,sublinear_tf=True)
        training = vec.fit_transform(texts(x,sorted(x)))
        def encode(rows,ids):
            return vec.transform(texts(rows,ids))
    else:
        from transformers import AutoModel,AutoTokenizer
        snapshots = {
            "CodeBERT":Path.home()/".cache/huggingface/hub/models--microsoft--codebert-base/snapshots/3b0952feddeffad0063f274080e3c23d75e7eb39",
            "CodeT5plus":Path("models/snapshots/2b92f36e2782341a50551759fdba0dd15e821f99").resolve()}
        tok = AutoTokenizer.from_pretrained(snapshots[arm],local_files_only=True,trust_remote_code=True)
        net = AutoModel.from_pretrained(snapshots[arm],local_files_only=True,trust_remote_code=True).eval()
        if hasattr(net,"encoder") and getattr(net.config,"is_encoder_decoder",False):
            net = net.encoder
        net.requires_grad_(False).to("cuda")
        @torch.inference_mode()
        def encode(rows,ids):
            values = []
            for i in range(0,len(ids),12):
                batch = [rows[k][field] for k in ids[i:i+12] for field in ("requirement","code")]
                inputs = tok(batch,padding=True,truncation=True,max_length=128,return_tensors="pt").to("cuda")
                h = net(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1)
                pooled = (h*mask).sum(1)/mask.sum(1).clamp_min(1)
                values.append(pooled.reshape(len(batch)//2,-1).cpu().numpy())
            return np.vstack(values)
        training = encode(x,sorted(x))
        vec = None
    clf = LogisticRegression(solver="liblinear",C=1,max_iter=1000,random_state=20261020)
    clf.fit(training,y)
    joblib.dump(dict(classifier=clf,vectorizer=vec,threshold=.5),P2/f"{arm}_LR.joblib")
    for split in ("dev","test"):
        rows = read_blind(split)
        ids = sorted(rows)
        z = clf.predict_proba(encode(rows,ids))[:,1]
        write_jsonl(P2/f"{arm}_LR_{split}.jsonl",
                    (dict(row_id=rid,probability=float(p),prediction=int(p>=.5)) for rid,p in zip(ids,z,strict=True)))
        if split=="dev":
            old = {r["row_id"]:r for r in csv_rows(E/"baseline_threshold_counterfactual_completion_20261116"/
                                                    f"{arm}_DEVELOPMENT_PREDICTIONS.csv")}
            assert old.keys()==rows.keys()
            write_json(P2/f"{arm}_replay.json",
                       dict(max_probability_delta=max(abs(float(old[rid]["probability"])-p) for rid,p in zip(ids,z)),
                            hard_agreement=sum(int(old[rid]["prediction"])==int(p>=.5) for rid,p in zip(ids,z)),
                            n=len(ids)))

def align():
    data,run = archive()
    from p2_semantic import Cache
    checkpoint = RQ3/"T1/best.pt"
    assert file_hash(checkpoint)=="61d4d3de42854f25c1d9bf4597e15cc5117f172961adef74fc558cb9f8285bff"
    payload = torch.load(checkpoint,map_location="cpu",weights_only=True)
    assert payload["epoch"]==3 and payload["spec"]["model"]["llm_k"]==1
    torch.manual_seed(payload["spec"]["seed"])
    model = run.Model(payload["spec"]["model"]).cuda().eval()
    model.semantic_cache.close()
    model.semantic_cache = Cache(P2/"test_q0.sqlite3")
    run.restore(model,payload["weights"])
    @torch.inference_mode()
    def rows():
        for rid,candidate in visible("test",data.Candidate).items():
            out = model(candidate,{})
            p = out["program_probability_violate"].item()
            yield dict(row_id=rid,probability=p,prediction=int(p>=.5))
            model._formal_graphs.clear()
            model._formal_tokens.clear()
    write_jsonl(P2/"ALIGN_T1_test.jsonl",rows())

if __name__=="__main__":
    arm = sys.argv[1]
    align() if arm=="ALIGN" else lr_arm(arm)
