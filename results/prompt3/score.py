import csv
import json
import math
import os
import sys
from pathlib import Path
from statistics import mean,stdev

import numpy as np
from sklearn.metrics import average_precision_score,f1_score,matthews_corrcoef,precision_score,recall_score,roc_auc_score

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"prompt2"))
from shared import ARCHIVE,FROZEN_TEST,P2,RQ3,SEEDS,admitted,csv_rows,file_hash,frozen_test_path,read_blind,records,write_json

ARMS={"HANTRACER_ADAPTED":"HANTracer-Adapted","HGNNLINK_ADAPTED":"HGNNLink-Adapted",
      "LISSA_ADAPTED":"LiSSA-Adapted","T1":"ALIGN (CodeT5+, T1)"}


def read_predictions():
    data={}
    deps=set()
    for split in ("dev","test"):
        ids=read_blind(split).keys()
        for arm in ARMS:
            seed_ids=SEEDS if arm in ("HANTRACER_ADAPTED","HGNNLINK_ADAPTED") else (20261020,)
            for seed in seed_ids:
                if arm=="T1":
                    path=RQ3/"T1/full_development.jsonl" if split=="dev" else P2/"ALIGN_T1_test.jsonl"
                    cal=None
                elif arm=="LISSA_ADAPTED":
                    path=OUT/f"{arm}_{split}.jsonl"
                    cal=OUT/f"{arm}_calibration.json"
                else:
                    path=OUT/f"{arm}_{seed}_{split}.jsonl"
                    cal=OUT/f"{arm}_{seed}_calibration.json"
                    deps.add(OUT/"runs"/arm/f"{seed}_-1"/"last.pt")
                vals=records(path)
                lookup={r["row_id"]:r for r in vals}
                assert len(vals)==len(ids)==len(lookup) and lookup.keys()==ids,(arm,split,seed)
                assert all(math.isfinite(r["probability"]) and 0<=r["probability"]<=1 for r in vals)
                if arm!="T1":
                    assert all("label" not in r and "gold" not in r for r in vals)
                data[split,arm,seed]=(lookup,json.loads(cal.read_text()) if cal else None)
                deps.add(path)
                if cal:
                    deps.add(cal)
    return data,deps


def lock():
    path=OUT/"PROMPT3_LOCK_BEFORE_TEST.json"
    if path.exists():
        return
    _,dependencies=read_predictions()
    dependencies.update(OUT/name for name in ("part_a.py","graph_arms.py","lissa.py","score.py","run_graphs.sh",
          "PROMPT3_PROTOCOL.md","LISSA_PROVENANCE.json","HANTRACER_ADAPTED_TRAIN_FOLDS.json","HGNNLINK_ADAPTED_TRAIN_FOLDS.json"))
    dependencies.update((frozen_test_path(),P2/"LOCK_BEFORE_TEST.json",P2/"test_q0.sqlite3"))
    write_json(path,dict(frozen_test_sha256=FROZEN_TEST,artifacts={str(p):file_hash(p) for p in sorted(dependencies)},
              methods=ARMS,seeds=list(SEEDS),score_once=True))
    path.chmod(0o444)


def one(rows,cal,ids,labels,mode):
    y=np.array([int(labels[k]["label"]) for k in ids])
    z=np.array([rows[k]["probability"] for k in ids])
    p=z>=.5
    if mode=="train_oof":
        if "threshold_probability" in cal:
            p=z>=cal["threshold_probability"]
        else:
            logits=np.array([rows[k]["logit"] for k in ids])
            p=cal["slope"]*logits+cal["intercept"]>=cal["threshold_logit"]
    return dict(macro_f1=f1_score(y,p,average="macro",zero_division=0),precision=precision_score(y,p,zero_division=0),
             recall=recall_score(y,p,zero_division=0),f1_violate=f1_score(y,p,zero_division=0),
             f1_conform=f1_score(y,p,pos_label=0,zero_division=0),mcc=matthews_corrcoef(y,p),
             auroc=roc_auc_score(y,z),pr_auc=average_precision_score(y,z),fp=int(np.sum((y==0)&p)))


def scope(data,labels,split,name,ids,source="ALL"):
    arm_data={arm:[(seed,rs,cal) for (s,a,seed),(rs,cal) in data.items() if (s,a)==(split,arm)] for arm in ARMS}
    for arm,sets in arm_data.items():
        for mode in (("fixed_0.50",) if arm=="T1" else ("fixed_0.50","train_oof")):
            vals=[one(rows,cal,ids,labels,mode) for _,rows,cal in sets]
            info=dict(method=ARMS[arm],adaptation_tag="REFERENCE_LOCKED" if arm=="T1" else "INSPIRED_ADAPTATION",
                      split=name,source=source,threshold_mode=mode,seeds=" ".join(str(seed) for seed,_,_ in sets),
                      runs=len(vals),n_programs=len(ids),n_violate=sum(int(labels[k]["label"]) for k in ids),
                      pr_auc_definition="average_precision")
            yield dict(**info,**{f"{k}_mean":float(mean([r[k] for r in vals])) for k in vals[0]},
                       macro_f1_std=stdev(r["macro_f1"] for r in vals) if len(vals)>1 else None)


def save(name,rows):
    path=OUT/name
    temp=path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    temp.replace(path)


def score():
    path=OUT/"PROMPT3_LOCK_BEFORE_TEST.json"
    locked=json.loads(path.read_text())
    assert locked["frozen_test_sha256"]==FROZEN_TEST
    for artifact,digest in locked["artifacts"].items():
        assert file_hash(Path(artifact))==digest,artifact
    data,_=read_predictions()
    marker=OUT/"PROMPT3_SCORE_STARTED.json"
    with marker.open("x") as f:
        json.dump(dict(lock_sha256=file_hash(path)),f)
        f.flush()
        os.fsync(f.fileno())
    dev=admitted("DEVELOPMENT",with_labels=True)
    common=sorted(r["row_id"] for r in csv_rows(ARCHIVE/"COHORT_MEMBERSHIP.csv") if r["common_262"]=="1")
    test={r["row_id"]:r for r in csv_rows(frozen_test_path())}
    assert len(dev)==323 and len(common)==262 and len(test)==200 and set(common)<=dev.keys()
    groups=(("dev","Dev-323",dev,sorted(dev)),("dev","Common-262",dev,common),("test","TEST-200",test,sorted(test)))
    rows=[]; sources=[]
    for split,name,labels,ids in groups:
        rows.extend(scope(data,labels,split,name,ids))
        if name=="Common-262":
            continue
        for source in sorted({labels[k]["source"] for k in ids}):
            members=[k for k in ids if labels[k]["source"]==source]
            sources.extend(scope(data,labels,split,name,members,source))
    save("EXTERNAL_BASELINES_TEST200.csv",rows)
    save("EXTERNAL_BASELINES_BY_SOURCE.csv",sources)
    names=("EXTERNAL_BASELINES_TEST200.csv","EXTERNAL_BASELINES_BY_SOURCE.csv",
           "MOTIVATION_OBS1_STRUCTURE.csv","MOTIVATION_OBS2_PRIOR_AND_POOLING.csv","MOTIVATION_OBS2_HIST.csv",
           "MOTIVATION_SUMMARY.json")
    write_json(OUT/"PROMPT3_SUMMARY.json",dict(status="COMPLETE",lock_sha256=file_hash(path),
              output_sha256={name:file_hash(OUT/name) for name in names},external_baselines=rows))

if __name__=="__main__":
    {"lock":lock,"score":score}[sys.argv[1]]()
