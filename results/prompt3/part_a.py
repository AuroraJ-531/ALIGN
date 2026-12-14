import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "prompt2"))
from shared import admitted, file_hash, FORMAL
from features import graphed, semantic, Cache, identity


def save(name, rows):
    path = OUT/name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def count_pct(n, total):
    return 100*n/total if total else None


def summarize(rows, source):
    n = len(rows)
    atoms = [len(r["atoms"]) for r in rows]
    statements = [len(r["stmts"]) for r in rows]
    edges = [len(r["q"]) for r in rows]
    shared = [v for r in rows for v in r["stmts"] if len(v) >= 2]
    def opposite(states):
        return 0 in states and 1 in states
    structure = dict(source=source,n_programs=n,mean_atoms=np.mean(atoms),median_atoms=np.median(atoms),
        mean_statements=np.mean(statements),median_statements=np.median(statements),mean_candidate_edges=np.mean(edges),
        n_atoms=sum(atoms),n_statements=sum(statements),n_candidate_edges=sum(edges),n_shared_stmts=len(shared),
        pct_programs_multi_atom=count_pct(sum(x>=2 for x in atoms),n),
        pct_atoms_multi_stmt=count_pct(sum(len(v)>=2 for r in rows for v in r["atoms"]),sum(atoms)),
        pct_stmts_shared_multi_atom=count_pct(len(shared),sum(statements)),
        pct_programs_with_shared_stmt=count_pct(sum(any(len(v)>=2 for v in r["stmts"]) for r in rows),n),
        pct_programs_with_conflicting_priors=count_pct(sum(opposite(r["state"]) for r in rows),n),
        pct_shared_stmts_opposite_priors=count_pct(sum(opposite(v.values()) for v in shared),len(shared)),
        pct_programs_with_shared_stmt_conflict=count_pct(sum(any(len(v)>=2 and opposite(v.values()) for v in r["stmts"]) for r in rows),n))
    q = np.concatenate([r["q"] for r in rows])
    state = q.argmax(axis=1)
    y = np.array([r["label"] for r in rows])
    mean, peak, top3, ratio = (np.array([r[k] for r in rows]) for k in ("mean","peak","top3","ratio"))
    vratio = ratio[y==1]
    conform_argmax = sum(r["label"]==0 and 1 in r["state"] for r in rows)
    fixed = dict(source=source,n_programs=n,n_edges=len(q),n_no_edges=sum(e==0 for e in edges),
                 n_conform=int((y==0).sum()),n_violate=int(y.sum()),
                 **{f"pct_edges_{key}":count_pct(int((state==j).sum()),len(q))
                    for j,key in enumerate(("support","contradict","uncertain"))},
                 mean_prior_entropy=float((-q*np.log(np.clip(q,1e-12,None))).sum(axis=1).mean()),
                 pct_conform_with_false_contradict_edge=count_pct(int((peak[y==0]>=.5).sum()),int((y==0).sum())),
                 pct_conform_with_argmax_contradict=count_pct(conform_argmax,int((y==0).sum())),
                 violate_high_contradict_edge_ratio_mean=float(vratio.mean()),
                 violate_high_contradict_edge_ratio_median=float(np.median(vratio)),
                 violate_max_minus_mean_p_contradict_mean=float((peak-mean)[y==1].mean()))
    return structure,fixed,y,mean,peak,top3,vratio


def pools(source, groups, thresholds):
    structure,fixed,y,mean,peak,top3,vratio = groups
    table = []
    for method,x,mode,t in (("Teacher-Mean",mean,"fixed_0.50",.5),
                         ("Teacher-Mean",mean,"train_median",thresholds[0]),
                         ("Teacher-Mean",mean,"train_max_macro_f1",thresholds[1]),
                         ("Teacher-Max",peak,"fixed_0.50",.5),
                         ("Teacher-Top3-Mean",top3,"fixed_0.50",.5)):
        p = x>=t
        _,fp,fn,_ = confusion_matrix(y,p,labels=[0,1]).ravel()
        table.append(dict(**fixed,method=method,threshold_mode=mode,threshold=t,
            macro_f1=f1_score(y,p,average="macro",zero_division=0),
            precision=precision_score(y,p,zero_division=0),recall=recall_score(y,p,zero_division=0),fp=fp,fn=fn))
    hist = []
    bins = (("0%",-1,0),("(0,10%]",0,.1),("(10,20%]",.1,.2),("(20,30%]",.2,.3),
            ("(30,50%]",.3,.5),(">50%",.5,1.))
    for label,lo,hi in bins:
        hist.append(dict(source=source,panel="a",class_label="VIOLATE",statistic="high_contradict_edge_ratio",
            bin=label,count=int(((vratio>lo)&(vratio<=hi)).sum()),n=len(vratio)))
    for label,k in (("CONFORM",0),("VIOLATE",1)):
        for name,x in (("max_p_contradict",peak),("mean_p_contradict",mean)):
            z = x[y==k]
            hist.append(dict(source=source,panel="b",class_label=label,statistic=name,n=len(z),
                mean=z.mean(),std=z.std(ddof=1),**{f"q{q:02}":np.percentile(z,q) for q in (10,25,50,75,90)}))
    return structure,table,hist


def main():
    admitted_rows = admitted("TRAIN",with_labels=True)
    assert len(admitted_rows)==1162
    cache_path = FORMAL/"formal/fair_recovery_20261113_090226/fit.sqlite3"
    assert file_hash(cache_path)=="db59806556313ee25d05d3e8f7bb422da9ed703235b7f21080adea3de0325728"
    results = {}
    version = identity()
    store = Cache()
    for rid,candidate,g in graphed("train",5,ids=admitted_rows):
        q = semantic(candidate,g,store,version)[:,:3].astype(float)
        assert np.allclose(q.sum(axis=1),1)
        state = q.argmax(axis=1)
        atoms = [set() for _ in g["atoms"]]
        stmts = [{} for _ in g["spans"]]
        for edge,k in zip(g["edges"],state,strict=True):
            a,s = edge["atom"],edge["span"]
            atoms[a].add(s)
            stmts[s][a] = k
        p = q[:,1]
        results[rid] = dict(**admitted_rows[rid],q=q,state=state,atoms=atoms,stmts=stmts,
            mean=p.mean() if len(p) else .2,peak=p.max() if len(p) else .2,
            top3=np.sort(p)[-3:].mean() if len(p) else .2,ratio=(p>=.5).mean() if len(p) else 0.)
    store.close()
    assert results.keys()==admitted_rows.keys()
    rows = list(results.values())
    y = np.array([r["label"] for r in rows])
    x = np.array([r["mean"] for r in rows])
    options = np.r_[np.unique(x),np.nextafter(x.max(),np.inf)]
    best = max(options,key=lambda t:(f1_score(y,x>=t,average="macro",zero_division=0),-abs(t-.5),-t))
    thresholds = [float(np.median(x)),float(best)]
    structure,table,hist = [],[],[]
    for source in ("ALL","SWE","CoCo","CodeContests"):
        s,t,h = pools(source,summarize([r for r in rows if source=="ALL" or source==r["source"]],source),thresholds)
        structure.append(s)
        table.extend(t)
        hist.extend(h)
    save("MOTIVATION_OBS1_STRUCTURE.csv",structure)
    save("MOTIVATION_OBS2_PRIOR_AND_POOLING.csv",table)
    save("MOTIVATION_OBS2_HIST.csv",hist)
    (OUT/"MOTIVATION_SUMMARY.json").write_text(json.dumps(dict(n=len(rows),k_r=5,k_t=1,
        q0_sha256=file_hash(cache_path),entropy_unit="nats",no_edge_probability=.2,
        no_edge_ratio=0.,mean_train_threshold_median=thresholds[0],mean_train_threshold_best=thresholds[1],
        structure=structure[0],prior={k:float(v) if isinstance(v,np.generic) else v for k,v in table[0].items()}),
        indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
