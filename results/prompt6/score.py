import hashlib
import json
import subprocess
from collections import defaultdict

import numpy as np
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,f1_score,matthews_corrcoef,precision_score,recall_score,roc_auc_score

from diagnostics import save
from worker import ARCH,MODELS,OUT,P1,P2,P4,SEEDS,admitted,csv_rows,fit,job_dir,records
from shared import frozen_test_path,write_json

P3=P1/"prompt3"
P5=P1/"prompt5"
BASE=OUT/"baselines"
MAIN={"full":"ALIGN","compact":"ALIGN-Compact","cross":"ALIGN-Cross"}
ABL=MAIN|{"unconditioned":"Unconditioned HGT","no_hgt":"Same-coverage w/o HGT","mean":"Mean-only EdgeMIL",
    "max":"Max-only EdgeMIL","no_residual":"w/o Global Residual","rewire":"Degree-Matched Rewiring"}
LR={"TFIDF":"TF-IDF + LR","CodeBERT":"CodeBERT + LR","CodeT5plus":"CodeT5+ + LR","Qwen7B":"Qwen2.5-Coder-7B + LR"}
EXT={"HANTRACER_ADAPTED":"HANTracer-Adapted","HGNNLINK_ADAPTED":"HGNNLink-Adapted"}
FIXED="fixed_0.50"
OOF="train_oof"


def values(paths,keys,want_logit=False):
    actual={}
    for path in paths:
        for r in records(path):
            rid=r["row_id"]
            assert rid not in actual,(path,rid)
            v=float(r["logit"]) if "logit" in r else float(logit(np.clip(r["probability"],1e-12,1-1e-12)))
            if not want_logit and "probability" in r:
                v=float(r["probability"])
            elif not want_logit:
                v=float(expit(v))
            assert np.isfinite(v)
            actual[rid]=v
    assert set(keys)==actual.keys(),(paths,len(keys),len(actual))
    return actual


def optimal(y,z):
    order=np.argsort(-z,kind="stable")
    y,z=y[order],z[order]
    ends=np.r_[np.flatnonzero(z[1:]!=z[:-1]),len(z)-1]
    tp=y.cumsum()[ends]
    fp=ends+1-tp
    fn=y.sum()-tp
    tn=len(y)-y.sum()-fp
    scores=tp/np.maximum(1,2*tp+fp+fn)+tn/np.maximum(1,2*tn+fp+fn)
    choices=list(zip(scores,z[ends]))
    choices.append(((len(y)-y.sum())/(2*len(y)-y.sum()),np.nextafter(z.max(),np.inf)))
    return float(max(choices,key=lambda v:(v[0],-abs(v[1]),v[1]))[1])


def calibrations():
    train=admitted("TRAIN",with_labels=True)
    folds=fit.train_folds(train)
    ids=sorted(train)
    y=np.array([train[r]["label"] for r in ids])
    assert len(ids)==1162

    def calibrate(paths,seed,folded=True):
        if folded:
            assert len(paths)==5
            for i,path in enumerate(paths):
                values([path],{r for r in ids if folds[r]==i},True)
        zdict=values(paths,ids,True)
        z=np.array([zdict[r] for r in ids])
        lr=LogisticRegression(solver="lbfgs",random_state=seed).fit(z[:,None],y)
        slope,offset=float(lr.coef_[0,0]),float(lr.intercept_[0])
        if slope<=0:
            slope,offset=1.,0.
        threshold=optimal(y,slope*z+offset)
        return dict(slope=slope,intercept=offset,calibrated_logit_threshold=threshold,
            probability_threshold=float(expit((threshold-offset)/slope)),n_train=len(ids),
            oof_macro_f1=float(f1_score(y,slope*z+offset>=threshold,average="macro")),
            provenance="family_disjoint_5fold" if folded or len(paths)==1 else "deterministic_train")

    out={}
    for arm in ("full","cross"):
        for seed in SEEDS:
            paths=[job_dir(arm,seed,f)/"holdout.jsonl" for f in range(5)]
            for f,path in enumerate(paths):
                roster=json.loads((path.parent/"train_ids.json").read_text())
                assert set(roster)=={r for r in ids if folds[r]!=f}
            out[arm,seed]=calibrate(paths,seed)
    for arm in LR:
        path=BASE/arm/"oof.jsonl"
        rows=records(path)
        assert all(folds[r["row_id"]]==r["fold"] for r in rows)
        out[arm,SEEDS[0]]=calibrate([path],SEEDS[0],False)
    for arm in EXT:
        assert json.loads((P3/f"{arm}_TRAIN_FOLDS.json").read_text())==folds
        for seed in SEEDS:
            out[arm,seed]=calibrate([P3/"runs"/arm/f"{seed}_{f}"/"oof.jsonl" for f in range(5)],seed)
    lissa=calibrate([P3/"LISSA_ADAPTED_train.jsonl"],SEEDS[0],False)
    lissa["provenance"]="deterministic_zero_shot_train_out_of_fit"
    out["LiSSA",SEEDS[0]]=lissa
    write_json(OUT/"TRAIN_OOF_CALIBRATION.json",[dict(arm=a,seed=s,**x) for (a,s),x in out.items()])
    return out


def metrics(y,p,t):
    c=p>=t
    diverse=len(set(y))==2
    return dict(macro_f1=f1_score(y,c,average="macro",labels=[0,1],zero_division=0),
        mcc=matthews_corrcoef(y,c) if diverse else 0.,auroc=roc_auc_score(y,p) if diverse else None,
        ap=average_precision_score(y,p) if diverse else None,precision=precision_score(y,c,zero_division=0),
        violate_recall=recall_score(y,c,zero_division=0),violate_f1=f1_score(y,c,zero_division=0),
        conform_f1=f1_score(y,c,pos_label=0,zero_division=0),
        fp=int(((y==0)&c).sum()),pred_violate_rate=float(c.mean()))


def summarized(rows):
    return {f"{k}_{tag}": None if vals[0] is None else float(np.mean(vals) if tag=="mean" else
        np.std(vals,ddof=1) if len(vals)>1 else 0.) for k in rows[0] for vals in [[r[k] for r in rows]] for tag in ("mean","sd")}


def scores(split,keys):
    table={}
    for arm in MODELS:
        table[arm]={seed:values([job_dir(arm,seed,-1)/f"{split}.jsonl"],keys) for seed in SEEDS}
    for arm in LR:
        table[arm]={SEEDS[0]:values([P2/f"{arm}_LR_{split}.jsonl"],keys)}
    for arm in EXT:
        table[arm]={seed:values([P3/f"{arm}_{seed}_{split}.jsonl"],keys) for seed in SEEDS}
    table["LiSSA"]={SEEDS[0]:values([P3/f"LISSA_ADAPTED_{split}.jsonl"],keys)}
    if split=="dev":
        for arm in ("real","swap","uniform"):
            table["polarity_"+arm]={seed:values([P5/"runs"/arm/str(seed)/"dev.jsonl"],keys) for seed in SEEDS}
    return table


def tag(split):
    return "exploratory_post_unsealing" if split=="TEST-200" else "dev_diagnostic"


def threshold(cal,arm,seed,mode):
    return .5 if mode==FIXED else cal[arm,seed]["probability_threshold"]


def summaries(scopes,table,labels,cal):
    main_rows,source_rows,abl_rows=[],[],[]
    main=MAIN|LR|EXT|{"LiSSA":"LiSSA-Adapted"}
    abl={k:v for k,v in ABL.items() if k not in ("compact","cross")}|{
        "polarity_real":"Real Polarity","polarity_swap":"Polarity-Permuted","polarity_uniform":"Relevance-Only"}
    full_count=json.loads((job_dir("full",SEEDS[0],-1)/"prediction_metadata.json").read_text())["parameter_count"]
    for name,ids in scopes:
        if not ids:
            continue
        st="test" if name=="TEST-200" else "dev"
        arms=main|abl
        for arm,label in arms.items():
            if arm not in table[st]:
                continue
            seeds=table[st][arm]
            for mode in (FIXED,OOF):
                if mode==OOF and not all((arm,s) in cal for s in seeds):
                    continue
                for source in ("ALL",*sorted({labels[r]["source"] for r in ids})):
                    if arm not in main and source!="ALL":
                        continue
                    k=[r for r in ids if source=="ALL" or labels[r]["source"]==source]
                    y=np.array([int(labels[r]["label"]) for r in k])
                    stats=[metrics(y,np.array([p[r] for r in k]),threshold(cal,arm,s,mode)) for s,p in seeds.items()]
                    row=dict(model=label,split=name,source=source,eval_tag=tag(name),threshold_mode=mode,
                        n=len(k),support_violate=int(y.sum()),n_seeds=len(seeds),
                        seeds=" ".join(map(str,seeds)),**summarized(stats))
                    if arm in main:
                        (main_rows if source=="ALL" else source_rows).append(row)
                    if arm in abl and source=="ALL":
                        if arm.startswith("polarity_"):
                            meta=[json.loads((P5/"runs"/arm.removeprefix("polarity_")/str(s)/"fit_metadata.json").read_text()) for s in seeds]
                            count=meta[0]["parameters"]
                            coverage="matched_q0_intervention_prompt5"
                        else:
                            count=json.loads((job_dir(arm,SEEDS[0],-1)/"prediction_metadata.json").read_text())["parameter_count"]
                            coverage="degree_matched_edges_original_semantics_disabled" if arm=="rewire" else "same_candidates_and_q0"
                        abl_rows.append(row|dict(parameter_count=count,parameter_count_matches_full=count==full_count,
                           candidate_coverage_matches_full=arm!="rewire",coverage_protocol=coverage))
    save("UNIFIED_MAIN_CALIBRATED.csv",main_rows)
    save("UNIFIED_BY_SOURCE.csv",source_rows)
    save("ABLATION_K1_MULTISEED.csv",abl_rows)
    return main_rows,abl_rows


def paired(scopes,table,labels,cal):
    rows=[]
    draws=10000
    rng=np.random.default_rng(20261020)
    for name,ids in scopes:
        st="test" if name=="TEST-200" else "dev"
        families=defaultdict(list)
        for rid in ids:
            row=labels[rid]
            families[(row["source"],row.get("canonical_family",row.get("family")))].append(rid)
        allkeys=sorted(families)
        source_groups=[np.array([i for i,k in enumerate(allkeys) if k[0]==s]) for s in sorted({k[0] for k in allkeys})]
        nf=len(allkeys)
        w=np.zeros((draws,nf),dtype=np.float32)
        for ix in source_groups:
            w[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=draws)
        flip=rng.integers(0,2,size=(draws,nf),dtype=np.int8).astype(np.float32)
        def blocks(arm,mode):
            arr=[]
            result=table[st][arm]
            for seed in SEEDS:
                s=seed if seed in result else SEEDS[0]
                p=result[s]
                t=threshold(cal,arm,s,mode)
                row=[]
                for family in allkeys:
                    y=np.array([int(labels[r]["label"]) for r in families[family]])
                    flag=np.array([p[r]>=t for r in families[family]])
                    row.append(np.bincount(2*y+flag,minlength=4))
                arr.append(row)
            return np.asarray(arr,dtype=np.float32)
        def macro(conf):
            tn,fp,fn,tp=np.moveaxis(conf,-1,0)
            return (tp/np.maximum(1,2*tp+fp+fn)+tn/np.maximum(1,2*tn+fp+fn)).mean(axis=0)
        for mode in (FIXED,OOF):
            for a in ("full","cross"):
                for b in ("CodeT5plus","TFIDF","HGNNLINK_ADAPTED"):
                    x,z=blocks(a,mode),blocks(b,mode)
                    da=float(macro(x.sum(axis=1))-macro(z.sum(axis=1)))
                    boot=macro(w@x)-macro(w@z)
                    change=flip@(x-z)
                    perm=macro(x.sum(axis=1)[:,None,:]-change)-macro(z.sum(axis=1)[:,None,:]+change)
                    low,high=np.quantile(boot,[.025,.975])
                    rows.append(dict(split=name,eval_tag=tag(name),threshold_mode=mode,align=MAIN[a],
                        baseline=(LR|EXT)[b],metric="macro_f1_mean_across_seeds",n_rerandomizations=draws,
                        n_families=nf,delta=da,ci95_low=float(low),ci95_high=float(high),
                        p_two_sided=(1+int((abs(perm)+1e-7>=abs(da)).sum()))/(draws+1)))
    save("UNIFIED_PAIRED_TESTS.csv",rows)


def coupling(labels,table,cal):
    data=csv_rows(OUT/"COUPLING_INPUT_LEDGER.csv")
    x={r["row_id"]:float(r["shared_statement_fraction"]) for r in data}
    assert x.keys()==labels.keys()
    median=float(np.median(list(x.values())))
    rows=[]
    for group,ids in (("high",[r for r in x if x[r]>=median]),("low",[r for r in x if x[r]<median])):
        for mode in (FIXED,):
            values2=[]
            if ids:
                y=np.array([int(labels[r]["label"]) for r in ids])
                for seed in SEEDS:
                    a,b=[metrics(y,np.array([table[arm][seed][r] for r in ids]),threshold(cal,arm,seed,mode))
                         for arm in ("full","no_hgt")]
                    values2.append(dict(full_macro_f1=a["macro_f1"],no_hgt_macro_f1=b["macro_f1"],
                        macro_f1_difference=a["macro_f1"]-b["macro_f1"],full_fp=a["fp"],no_hgt_fp=b["fp"],fp_difference=a["fp"]-b["fp"]))
            stub={f"{k}_{s}":None for k in ("full_macro_f1","no_hgt_macro_f1","macro_f1_difference","full_fp","no_hgt_fp","fp_difference") for s in ("mean","sd")}
            rows.append(dict(group=group,n=len(ids),median_shared_candidate_statement_fraction=median,
                threshold_mode=mode,status="ok" if ids else "empty_stratum",**(summarized(values2) if ids else stub)))
    save("COUPLING_STRATIFIED_HGT.csv",rows)
    return rows


def counterfactual(cal):
    roster=csv_rows(P4/"CF_ARCHIVED_ROSTER.csv")
    ids={r["row_id"] for r in roster}
    lookup=defaultdict(dict)
    for r in roster:
        lookup[r["probe_source"],r["family"],r["code_sha256"]][r["wording"]]=r["row_id"]
    assert len(lookup)==20 and len(ids)==80
    entries=[("locked","Locked ALIGN T1",SEEDS[0],P4/"CF_T1_predictions.jsonl")]
    entries.extend((arm,ABL[arm],s,job_dir(arm,s,-1)/"cf.jsonl") for arm in ("full","cross","no_hgt","unconditioned") for s in SEEDS)
    entries.extend((arm,LR[arm],SEEDS[0],BASE/arm/"cf.jsonl") for arm in ("TFIDF","CodeT5plus"))
    entries.extend((arm,name,s,BASE/arm/f"cf_{s}.jsonl") for arm,name in EXT.items() for s in SEEDS)
    run=[]
    groups=defaultdict(list)
    for arm,name,seed,path in entries:
        p=values([path],ids)
        for mode in ((FIXED,OOF) if (arm,seed) in cal else (FIXED,)):
            t=threshold(cal,arm,seed,mode)
            margins=[]; correct=0; para=0
            for d in lookup.values():
                a,b=[p[d[w]] for w in ("conform","violate")]
                ap,bp=[p[d[w]] for w in ("conform_paraphrase","violate_paraphrase")]
                margins.append(b-a)
                correct+=int(a<t<=b)
                para+=int((a>=t)==(ap>=t))+int((b>=t)==(bp>=t))
            stats=dict(score_changed=sum(m!=0 for m in margins),correct_direction=sum(m>0 for m in margins),
                       direction_acc=float(np.mean(np.asarray(margins)>0)),mean_signed_margin=float(np.mean(margins)),
                       paired_both_correct=correct,paraphrase_consistency=para/40)
            groups[name,mode].append(stats)
            run.append(dict(model=name,seed=str(seed),threshold_mode=mode,n_families=20,**stats))
    out=[]
    for row in run:
        out.append(dict(model=row["model"],seed=row["seed"],threshold_mode=row["threshold_mode"],n_families=20,
                        **{k+"_mean":row[k] for k in next(iter(groups.values()))[0]},
                        **{k+"_sd":None for k in next(iter(groups.values()))[0]}))
    out.extend(dict(model=n,seed="aggregate",threshold_mode=m,n_families=20,**summarized(r)) for (n,m),r in groups.items())
    save("COUNTERFACTUAL_ALL_MODELS.csv",out)
    return [r for r in out if r["seed"]=="aggregate"]


def main():
    deferred=[p for p in ("TFIDF","CodeBERT","CodeT5plus","Qwen7B",*EXT) if not (OUT/"jobs"/f"baseline_{p}.done").exists()]
    if deferred:
        raise RuntimeError(f"Missing baseline completions: {deferred}")
    cal=calibrations()
    dev=admitted("DEVELOPMENT",with_labels=True)
    common={r["row_id"] for r in csv_rows(ARCH/"COHORT_MEMBERSHIP.csv") if r["common_262"]=="1"}
    test={r["row_id"]:r for r in csv_rows(frozen_test_path())}
    assert len(dev)==323 and len(test)==200 and len(common)==262
    scopes=(("Dev-323",sorted(dev)),("Common-262",sorted(common)),("TEST-200",sorted(test)))
    table={"dev":scores("dev",dev.keys()),"test":scores("test",test.keys())}
    main_rows,ablation=summaries(scopes,table,dev|test,cal)
    paired(scopes,table,dev|test,cal)
    layers=coupling(dev,table["dev"],cal)
    cf=counterfactual(cal)
    def report(name):
        return json.loads((OUT/name).read_text(encoding="utf-8"))
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free,memory.used",
        "--format=csv,noheader,nounits"],text=True).splitlines()
    gpu_memory=[dict(zip(("gpu","free_mib","used_mib"),map(int,r.split(",")))) for r in gpu]
    write_json(OUT/"PROMPT6_SUMMARY.json",dict(status="complete",test_eval_tag="exploratory_post_unsealing",
        gpu_memory_after_workers_exit=gpu_memory,
        seed_gap=report("SEED_GAP_DIAGNOSIS.json"),main=main_rows,ablation=ablation,coupling=layers,
        counterfactual=cf,localization=csv_rows(OUT/"LOCALIZATION_DECOMPOSITION.csv"),cache=report("CACHE_LIFECYCLE_COST.json")))
    artifacts=sorted(p for p in OUT.iterdir() if p.suffix in (".csv",".json"))
    tmp=OUT/"SHA256SUMS.tmp"
    tmp.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in artifacts),encoding="ascii")
    tmp.replace(OUT/"SHA256SUMS")


if __name__=="__main__":
    main()
