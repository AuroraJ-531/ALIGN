import csv
import json

import numpy as np
from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score

from run_prompt4 import ARMS, ARCHIVE, OUT, admitted, csv_rows, file_hash, records, write_json


def save(name,rows):
    path=OUT/name
    tmp=path.with_suffix(".partial")
    with tmp.open("w",newline="",encoding="utf-8") as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def metrics(ids,prob,labels):
    y=np.asarray([labels[k]["label"] for k in ids])
    score=np.asarray([prob[k] for k in ids])
    p=score>=.5
    return dict(n=len(y),macro_f1=f1_score(y,p,average="macro",zero_division=0),
        precision=precision_score(y,p,zero_division=0),violate_f1=f1_score(y,p,zero_division=0),
        violate_recall=recall_score(y,p,zero_division=0),conform_f1=f1_score(y,p,pos_label=0,zero_division=0),
        mcc=matthews_corrcoef(y,p),auroc=roc_auc_score(y,score),fp=int(np.sum((y==0)&p)))


def roster():
    labels=admitted("DEVELOPMENT",with_labels=True)
    common={r["row_id"] for r in csv_rows(ARCHIVE/"COHORT_MEMBERSHIP.csv") if r["common_262"]=="1"}
    assert len(labels)==323 and len(common)==262 and common<=labels.keys()
    return labels,(("Dev-323",sorted(labels)),("Common-262",sorted(common)))


def read(path, labels):
    ledger=records(path)
    p={r["row_id"]:float(r["probability"]) for r in ledger}
    assert len(ledger)==len(p) and p.keys()==labels.keys()
    assert all(0<=score<=1 for score in p.values())
    return p


def timing_report():
    labels,scopes=roster()
    p=read(OUT/"UNCACHED_DEV_PREDICTIONS.jsonl",labels)
    timing=json.loads((OUT/"uncached_timing_stats.json").read_text())
    timing.update({name.lower().replace("-","")+"_macro_f1":metrics(ids,p,labels)["macro_f1"] for name,ids in scopes})
    save("UNCACHED_FALLBACK_TIMING.csv",[timing])
    return timing


def main():
    labels,scopes=roster()
    models=[(m,f"K_R=5; K_T={k}",OUT/arm/"dev.jsonl") for arm,(m,k) in ARMS.items()]
    models.extend(("ALIGN LogMeanExp",f"K_R=5; K_T={k}",OUT/f"T{k}_dev.jsonl") for k in (1,3))
    models.extend((("w/o HGT","K_R=5; K_T=3; archived epoch 3",OUT/"B2_epoch3_dev.jsonl"),
                   ("Max pooling","K_R=5; K_T=3; archived epoch 3",OUT/"MAX_epoch3_dev.jsonl")))
    rows=[]
    for method,cfg,path in models:
        p=read(path,labels)
        rows.extend(dict(method=method,config=cfg,split=name,**metrics(ids,p,labels)) for name,ids in scopes)
    save("ABLATION_MECHANISM_ISOLATION.csv",rows)
    timing=timing_report()
    names=("ABLATION_MECHANISM_ISOLATION.csv","COUNTERFACTUAL_20FAMILIES_DIRECTION.csv",
            "COUNTERFACTUAL_SUMMARY.json","UNCACHED_FALLBACK_TIMING.csv")
    counterfactual=json.loads((OUT/"COUNTERFACTUAL_SUMMARY.json").read_text(encoding="utf-8"))
    write_json(OUT/"PROMPT4_SUMMARY.json",dict(status="COMPLETE",ablation=rows,timing=timing,
       counterfactual=counterfactual,
       output_sha256={name:file_hash(OUT/name) for name in names}))
    (OUT/"SHA256SUMS").write_text("".join(f"{file_hash(OUT/name)}  {name}\n" for name in (*names,"PROMPT4_SUMMARY.json")))

if __name__=="__main__":
    import sys
    timing_report() if len(sys.argv)>1 and sys.argv[1]=="timing" else main()
