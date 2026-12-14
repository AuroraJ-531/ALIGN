import csv
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
from sklearn.metrics import roc_auc_score
from pathlib import Path

from shared import ARCHIVE, CODER, FORMAL, JUDGE, P1, P2, QWEN3, RQ3, SEEDS, admitted
from shared import contents,csv_rows,file_hash,frozen_test_path,read_blind,records,write_json

LINEAR = {"TF-IDF+LR":"TFIDF","CodeBERT+LR":"CodeBERT","CodeT5++LR":"CodeT5plus",
          "Qwen2.5-Coder-7B+LR":"Qwen7B"}
JUDGES = {"Qwen3-8B Direct":("qwen3","Direct","Direct LLM"),
          "Qwen3-8B CoT":("qwen3","CoT","Structured/CoT LLM"),
          "Qwen3-8B CodeJudge":("qwen3","CodeJudge","CodeJudge-style"),
          "Qwen2.5-Coder-7B Direct":("coder","Direct","Direct LLM"),
          "Qwen2.5-Coder-7B CoT":("coder","CoT","Structured/CoT LLM")}
T1 = "ALIGN (CodeT5+, T1)"
Q7 = "ALIGN-Qwen7B"
METRICS = ("macro_f1","precision","violate_f1","violate_recall","conform_f1","mcc","auroc",
           "false_positives","coverage","mean_latency_s","valid_only_macro_f1")

def csv_write(path,rows):
    tmp = path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as stream:
        keys = list(rows[0])
        out = csv.DictWriter(stream,fieldnames=keys)
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)

def sources(split):
    for name,stem in LINEAR.items():
        yield name,SEEDS[0],P2/f"{stem}_LR_{split}.jsonl",None
    for name,(model,stem,archived) in JUDGES.items():
        if model=="qwen3" and split=="dev":
            yield name,SEEDS[0],JUDGE/"development_completion/predictions.jsonl",archived
        else:
            yield name,SEEDS[0],P2/f"{model}_{stem}_{split}.jsonl",None
    old = RQ3/"T1/full_development.jsonl" if split=="dev" else P2/"ALIGN_T1_test.jsonl"
    yield T1,SEEDS[0],old,None
    for seed in SEEDS:
        yield Q7,seed,P2/f"ALIGN-Qwen7B_{seed}_{split}.jsonl",None

def predictions(split):
    roster = read_blind(split)
    table = {}
    metadata = []
    for method,seed,path,archived in sources(split):
        vals = [r for r in records(path) if archived is None or r["method"]==archived]
        lookup = {r["row_id"]:r for r in vals}
        assert len(vals)==len(lookup) and lookup.keys()==roster.keys(),(method,split,len(vals))
        stripped = {}
        valid = 0
        for rid,row in lookup.items():
            judge = method in JUDGES
            pred = row["prediction"]
            assert pred in (0,1) or (judge and pred is None),(method,rid,pred)
            ok = pred is not None
            if judge:
                assert ok==(row["status"]=="OK")
            valid += ok
            p = float(row["probability"]) if not judge else float(pred or 0)
            assert math.isfinite(p) and 0<=p<=1,(method,rid,p)
            latency = row.get("seconds")
            if judge:
                if archived=="CodeJudge-style" and row.get("stage1",{}).get("status")=="OK":
                    latency = (latency or 0) + (row["stage1"].get("seconds") or 0)
                latency = float(latency or 0)
                assert latency>=0 and math.isfinite(latency)
            stripped[rid] = dict(pred=int(pred or 0),prob=p,valid=ok,latency=latency)
        table[method,seed] = stripped
        metadata.append(dict(method=method,seed=seed,path=str(path),sha256=file_hash(path),
                             attempted=len(vals),valid=valid,archived_filter=archived))
    return table,metadata

def classification(y,p,counts):
    pos = y==1
    flag = p==1
    tp = counts@(pos&flag)
    fp = counts@(~pos&flag)
    tn = counts@(~pos&~flag)
    fn = counts@(pos&~flag)
    def div(a,b):
        return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b>0)
    f1v = div(2*tp,2*tp+fp+fn)
    f1c = div(2*tn,2*tn+fp+fn)
    return dict(macro_f1=(f1v+f1c)/2,precision=div(tp,tp+fp),violate_f1=f1v,
                violate_recall=div(tp,tp+fn),conform_f1=f1c,
                mcc=div(tp*tn-fp*fn,np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))),
                false_positives=fp)

def ordered(ids,labels,rows):
    return np.array([int(labels[k]["label"]) for k in ids]), np.array([rows[k]["pred"] for k in ids])

def evaluate(ids,labels,rows):
    y,p = ordered(ids,labels,rows)
    one = {k:float(v[0]) for k,v in classification(y,p,np.ones((1,len(y)))).items()}
    ok = np.array([rows[rid]["valid"] for rid in ids])
    v_f1 = classification(y[ok],p[ok],np.ones((1,int(ok.sum()))))["macro_f1"][0] if ok.any() else None
    latency = [rows[rid]["latency"] for rid in ids if rows[rid]["latency"] is not None]
    one.update(auroc=roc_auc_score(y,[rows[rid]["prob"] for rid in ids]) if len(set(y))==2 else None,
               coverage=float(ok.mean()),mean_latency_s=mean(latency) if latency else None,
               valid_only_macro_f1=v_f1)
    return one

def aggregate(cohort,ids,labels,table):
    groups = defaultdict(list)
    for (name,seed),rows in table.items():
        groups[name].append((seed,evaluate(ids,labels,rows)))
    out = []
    for name,results in groups.items():
        item = dict(cohort=cohort,method=name,n=len(ids),violate=sum(int(labels[rid]["label"]) for rid in ids),
                    seeds=" ".join(str(s) for s,_ in results),runs=len(results),
                    auroc_score_kind="hard verdict incl. fallback" if name in JUDGES else "continuous")
        for key in METRICS:
            values = [r[key] for _,r in results if r[key] is not None]
            item[key+"_mean"] = mean(values) if values else None
            item[key+"_std"] = stdev(values) if len(values)>1 else None
        out.append(item)
    return out

def pinned_weights(model):
    identifier = str(model)
    model = Path(model)
    if not model.is_dir():
        from huggingface_hub import snapshot_download
        model = Path(snapshot_download(identifier, local_files_only=True))
    index = model/"model.safetensors.index.json"
    parts = sorted(set(contents(index)["weight_map"].values()))
    return {"model":identifier if not Path(identifier).is_absolute() else Path(identifier).name,"config_sha256":file_hash(model/"config.json"),
            "tokenizer_sha256":file_hash(model/"tokenizer.json"),"index_sha256":file_hash(index),
            "shards":[dict(file=n,bytes=(model/n).stat().st_size,sha256=file_hash(model/n))
                      for n in parts]}

def lock():
    path = P2/"LOCK_BEFORE_TEST.json"
    if path.exists():
        return
    test, test_meta = predictions("test")
    assert all(len(rows)==200 for rows in test.values())
    frozen_test_path()
    dev,dev_meta = predictions("dev")
    assert len(dev)==len(test) and all(len(rows)==323 for rows in dev.values())
    dev_summary = P2/"DEV_LOCKED_METRICS.json"
    if dev_summary.exists():
        full = [row for row in contents(dev_summary) if row["cohort"]=="Dev-323"]
        assert {row["method"] for row in full} == {method for method, _ in dev}
    else:
        labels = admitted("DEVELOPMENT",with_labels=True)
        common = [r["row_id"] for r in csv_rows(ARCHIVE/"COHORT_MEMBERSHIP.csv") if r["common_262"]=="1"]
        assert len(common)==262
        full = aggregate("Dev-323",sorted(labels),labels,dev)
        matched = aggregate("Common-262",sorted(common),labels,dev)
        write_json(dev_summary,full+matched)
    def choose(methods):
        return sorted((r for r in full if r["method"] in methods),
                      key=lambda r:(-r["macro_f1_mean"],r["method"]))[0]["method"]
    dev_selection = dict(strongest_linear=choose(LINEAR),strongest_judge=choose(JUDGES))
    checkpoints = [P2/f"{stem}_LR.joblib" for stem in LINEAR.values()]+[RQ3/"T1/best.pt"]
    checkpoints += [P2/"heads"/f"{seed}_-1"/"weights.pt" for seed in SEEDS]
    configs = [P2/name for name in ("shared.py","gpu_qwen.py","gpu_qwen_hf_v1.py","accelerated.py","features.py","legacy.py","heads.py",
             "finalize.py","pipeline.sh","PROTOCOL.md","TRAIN_FOLDS.json","Qwen7B_LR_SELECTION.json",
             "DEV_LOCKED_METRICS.json","test_q0.sqlite3","teacher_test_jobs.jsonl","teacher_test_receipts.jsonl",
             "inputs_train.jsonl","inputs_dev.jsonl","inputs_test.jsonl")]
    configs += [P2/f"calibration_{seed}.json" for seed in SEEDS]
    codejudge_source = JUDGE/"codejudge_pilot/run_codejudge.py"
    source_dir = JUDGE/"codejudge_pilot/upstream"
    configs.extend(source_dir/name for name in ("prompts.py","utils.py"))
    configs += [JUDGE/"pilot.py",codejudge_source,
                P1/"TEST_LEAKAGE_AUDIT.json",ARCHIVE/"COHORT_MEMBERSHIP.csv"]
    configs += [P2/"fit_bootstrap.py",P2/"resume.sh",P2/"gpu.sh",P2/"train_queue.sh",
                P2/"CodeBERT_replay.json",P2/"CodeT5plus_replay.json",P2/"TFIDF_replay.json"]
    configs += [FORMAL/name for name in ("data.py","p2_formal.py","p2_semantic.py","verifier.py",
                "model.py","mil.py","hgt.py","MODEL_CONFIG.yaml","TRAINING_CONFIG.yaml",
                "formal/fair_recovery_20261113_090226/fit.sqlite3")]
    codebert = Path.home()/".cache/huggingface/hub/models--microsoft--codebert-base/snapshots/3b0952feddeffad0063f274080e3c23d75e7eb39"
    codet5 = Path("models/snapshots/2b92f36e2782341a50551759fdba0dd15e821f99").resolve()
    for snapshot in (codebert,codet5):
        configs.extend(sorted(p for p in snapshot.iterdir() if p.is_file() and p.suffix in
                              (".json",".bin",".safetensors",".txt")))
    runtimes = {arm:("vLLM BF16" if (P2/f"{arm}_accelerator_started").exists() else "Transformers HF BF16")
                for arm in ("coder","qwen3","teacher")}
    versions = {}
    for interpreter in (".venv_phase5e2/bin/python",".venv_qwen/bin/python",
                        os.environ.get("QWEN_PYTHON")):
        if interpreter and Path(interpreter).is_file():
            code = ("import json,sys,importlib.metadata as m; keep={'vllm','torch','transformers','numpy','scikit-learn','peft'};"
                    "print(json.dumps({'python':sys.version.split()[0],**{d.metadata['Name'].lower():d.version for d in "
                    "m.distributions() if str(d.metadata['Name']).lower() in keep}}))")
            versions[interpreter] = json.loads(subprocess.check_output([interpreter,"-c",code],text=True))
    value = dict(test_manifest_sha256=file_hash(frozen_test_path()),test_n=200,
                 test_predictions=test_meta,dev_predictions=dev_meta,dev_selection=dev_selection,
                 inference_runtimes=runtimes,package_versions=versions,
                 weights={q:pinned_weights(model) for q,model in (("Qwen3-8B",QWEN3),("Qwen2.5-Coder-7B",CODER))},
                 artifact_sha256={str(p):file_hash(p) for p in checkpoints+configs},
                 judge_failure="CONFORM for all-roster metrics; valid-only Macro-F1 also reported",
                 selection="single Dev-323 Macro-F1 comparator selection; predeclared fixed graph epochs",
                 bootstrap=dict(metric="Macro-F1",resamples=10000,seed=20261207,alpha=.05,
                                null="paired Macro-F1 difference is zero",
                                test="two-sided centered source-stratified family-block bootstrap; Holm across four contrasts"))
    write_json(path,value)
    path.chmod(0o444)
    print("TEST PREDICTIONS LOCKED",file_hash(path),flush=True)

def significance(ids,labels,table,settings,selected):
    rng = np.random.default_rng(settings["seed"])
    strata = defaultdict(set)
    for rid in ids:
        row = labels[rid]
        strata[row["source"]].add(row["canonical_family"])
    weights = {}
    for source,names in sorted(strata.items()):
        keys = sorted(names)
        draw = rng.multinomial(len(keys),[1/len(keys)]*len(keys),size=settings["resamples"])
        for j,key in enumerate(keys):
            weights[(source,key)] = draw[:,j]
    counts = np.column_stack([weights[(labels[rid]["source"],labels[rid]["canonical_family"])] for rid in ids]).astype(float)
    draws = defaultdict(list)
    observed = defaultdict(list)
    for (method,seed),rows in table.items():
        y,p = ordered(ids,labels,rows)
        draws[method].append(classification(y,p,counts)["macro_f1"])
        observed[method].append(classification(y,p,np.ones((1,len(ids))))["macro_f1"][0])
    out = []
    for method in (T1,Q7):
        for kind,reference in selected.items():
            delta = np.mean(draws[method],axis=0)-np.mean(draws[reference],axis=0)
            obs = mean(observed[method])-mean(observed[reference])
            low,high = np.quantile(delta,[.025,.975])
            p = (1+np.count_nonzero(np.abs(delta-obs)>=abs(obs)))/(1+len(delta))
            out.append(dict(cohort="TEST-200",metric="Macro-F1",method=method,reference=reference,
                            reference_selection=kind,delta=obs,ci_lower=low,ci_upper=high,p_value=p,
                            p_holm=None,reject_holm=None,resamples=len(delta),families=sum(map(len,strata.values()))))
    previous = 0
    for i,row in enumerate(sorted(out,key=lambda r:r["p_value"])):
        previous = min(1,max(previous,(len(out)-i)*row["p_value"]))
        row.update(p_holm=previous,reject_holm=previous<settings["alpha"])
    return out

def score():
    path = P2/"LOCK_BEFORE_TEST.json"
    locked = contents(path)
    for artifact,digest in locked["artifact_sha256"].items():
        assert file_hash(Path(artifact))==digest,artifact
    table,meta = predictions("test")
    assert meta==locked["test_predictions"]
    test_path = frozen_test_path()
    assert file_hash(test_path)==locked["test_manifest_sha256"]
    marker = P2/"TEST_SCORE_STARTED.json"
    with marker.open("x",encoding="utf-8") as stream:
        json.dump({"test_lock_sha256":file_hash(path)},stream)
        stream.flush()
        os.fsync(stream.fileno())
    # The first access to the independent TEST labels occurs here.
    labels = {r["row_id"]:r for r in csv_rows(test_path)}
    ids = sorted(labels)
    assert len(ids)==200 and len({r["canonical_family"] for r in labels.values()})==100
    assert all(set(rows)==set(ids) for rows in table.values())
    all_metrics = aggregate("TEST-200",ids,labels,table)+contents(P2/"DEV_LOCKED_METRICS.json")
    by_source = []
    for source in sorted({r["source"] for r in labels.values()}):
        selected = [rid for rid in ids if labels[rid]["source"]==source]
        by_source.extend(aggregate(source,selected,labels,table))
    boot = significance(ids,labels,table,locked["bootstrap"],locked["dev_selection"])
    csv_write(P2/"TEST_METRICS_MEAN_STD.csv",all_metrics)
    csv_write(P2/"TEST_BY_SOURCE.csv",by_source)
    csv_write(P2/"TEST_SIGNIFICANCE.csv",boot)
    csv_write(P2/"JUDGE_METRICS.csv",[r for r in all_metrics if r["method"] in JUDGES])
    write_json(P2/"TEST_SCORE_DONE.json",dict(test_lock_sha256=file_hash(path),
               outputs={n:file_hash(P2/n) for n in ("TEST_METRICS_MEAN_STD.csv","TEST_BY_SOURCE.csv","TEST_SIGNIFICANCE.csv")}))
    print("TEST SCORED ONCE",flush=True)

if __name__=="__main__":
    {"lock":lock,"score":score}[sys.argv[1]]()
