import csv
import inspect
import math
import sys
import textwrap
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

OUT = Path(__file__).resolve().parent
P3 = OUT.parent / "prompt3"
P4 = OUT.parent / "prompt4"
sys.path[:0] = [str(OUT.parent / "prompt2"), str(P4)]
import run_prompt4 as base
from shared import SEEDS, frozen_test_path

CONDITIONS = {"real": "Real Polarity", "swap": "Polarity-Permuted", "uniform": "Relevance-Only"}
data, run = base.data, base.run


def csv_save(name, rows):
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def scores(path, roster):
    rows = base.records(path)
    values = {r["row_id"]: float(r["probability"]) for r in rows}
    assert len(rows) == len(values) and values.keys() == roster
    assert all(math.isfinite(p) and 0 <= p <= 1 for p in values.values())
    return values


def dev():
    labels = base.admitted("DEVELOPMENT",with_labels=True)
    common = {r["row_id"] for r in base.csv_rows(base.ARCHIVE / "COHORT_MEMBERSHIP.csv") if r["common_262"]=="1"}
    assert len(labels)==323 and len(common)==262 and common <= labels.keys()
    return {k:int(v["label"]) for k,v in labels.items()}, common


def alert_budget():
    labels, common = dev()
    test = {r["row_id"]:int(r["label"]) for r in base.csv_rows(frozen_test_path())}
    assert len(test)==200
    p2 = OUT.parent / "prompt2"
    result = []
    for name, split, y, ids in (("Dev-323","dev",labels,labels.keys()),
                               ("Common-262","dev",labels,common),
                               ("TEST-200","test",test,test.keys())):
        single = P4/"T1_dev.jsonl" if split=="dev" else p2/"ALIGN_T1_test.jsonl"
        table = {"ALIGN (CodeT5+, T1)":scores(single,y.keys())}
        for tag, method in (("TFIDF","TF-IDF + LR"),("CodeT5plus","CodeT5+ + LR"),("Qwen7B","Qwen2.5-Coder-7B + LR")):
            table[method] = scores(p2/f"{tag}_LR_{split}.jsonl",y.keys())
        for tag, method in (("HANTRACER","HANTracer-Adapted"),("HGNNLINK","HGNNLink-Adapted")):
            seeds = [scores(P3/f"{tag}_ADAPTED_{seed}_{split}.jsonl",y.keys()) for seed in SEEDS]
            table[method] = {rid:sum(s[rid] for s in seeds)/len(seeds) for rid in ids}
        positive = sum(y[rid] for rid in ids)
        for budget in (20,30,40):
            k = budget*len(ids)//100
            tp = {method:sum(y[rid] for rid in sorted(ids,key=lambda rid:(-prob[rid],rid))[:k])
                  for method,prob in table.items()}
            for method,t in tp.items():
                result.append(dict(split=name,analysis_tag="test_exploratory" if split=="test" else "dev_diagnostic",
                    alert_budget_pct=budget,k_flagged=k,method=method,tp=t,fp=k-t,precision=t/k,
                    recall=t/positive,f1_violate=2*t/(k+positive),
                    extra_tp_vs_tfidf=t-tp["TF-IDF + LR"],extra_tp_vs_codet5_lr=t-tp["CodeT5+ + LR"]))
    csv_save("ALERT_BUDGET_COMPARISON.csv",result)


def group_counts():
    # Formal Model.forward omits requirement_index. MIL assigns all atoms to group 0,
    # then marks it eligible only when at least one atom has a candidate edge.
    assert "requirement_index" not in inspect.getsource(run.Model.forward)
    rows = []
    for split,name,n in (("train","TRAIN-1162",1162),("dev","Dev-323",323),("test","TEST-200",200)):
        inputs = base.visible(split,data.Candidate)
        history = {} if split=="test" else base.history_for(inputs,data)
        groups = [int(bool(data.graph(x,history.get(rid,{}),5)["edges"])) for rid,x in inputs.items()]
        assert len(groups)==n
        count = sum(v>1 for v in groups)
        rows.append(dict(split=name,n_programs=n,n_gt1_group=count,pct_gt1_group=100*count/n,
                         max_groups=max(groups)))
    csv_save("REQ_GROUP_COUNTS.csv",rows)


def transform(q0,condition):
    if condition=="swap":
        eligible = q0[:,:3].argmax(dim=1)!=2
        q0[eligible,:3] = q0[eligible][:,[1,0,2]]
    elif condition=="uniform":
        q0[:,:3] = 1/3


def intervene(condition):
    if condition=="real":
        return
    source = textwrap.dedent(inspect.getsource(run.Model.forward))
    anchor = "    q_prior=q0[:,:3] if prior is None else prior.to(device)"
    assert source.count(anchor)==1
    source = source.replace(anchor,f"    _prompt5_transform(q0,{condition!r})\n"+anchor)
    scope = vars(base.model_module)
    scope["_prompt5_transform"] = transform
    exec(compile(source,"<controlled Q0>","exec"),scope)
    run.Model.forward = scope["forward"]


def fit(condition, seed):
    baseline = base.locked(1)["spec"]
    assert baseline["q0_sha256"] == base.file_hash(base.Q0)
    cfg = dict(baseline["model"],prompt5_condition=condition)
    training = baseline["training"]
    assert training["epochs"]==3 and training["threshold"]==.5
    intervene(condition)
    target = OUT / "runs" / condition / str(seed)
    target.mkdir(parents=True,exist_ok=True)
    path = target / "last.pt"
    torch.manual_seed(seed)
    model = run.Model(cfg).cuda()
    if not path.exists() or torch.load(path,map_location="cpu",weights_only=True)["epoch"]<3:
        labels = base.admitted("TRAIN",with_labels=True)
        inputs = base.visible("train",data.Candidate)
        assert len(inputs)==1162 and inputs.keys()==labels.keys()
        targets = {rid:data.Target(r["source"],r["family"],"TRAIN",r["label"],"",r["provenance"])
                   for rid,r in labels.items()}
        run.train(SimpleNamespace(run=target,resume=path.exists(),seed=seed,device="cuda",
                                  warmstart_phase6t_lora=False),cfg,training,model,inputs,targets,
                  dict.fromkeys(inputs,"ADMITTED"),base.history_for(inputs,data))
    last = torch.load(path,map_location="cpu",weights_only=True)
    assert last["epoch"]==3 and last["spec"]["seed"]==seed and last["spec"]["model"]==cfg
    run.restore(model,last["weights"])
    model.eval()
    if not (target/"dev.jsonl").exists():
        inputs = base.visible("dev",data.Candidate)
        base.write_jsonl(target/"dev.jsonl",base.predict(model,inputs,base.history_for(inputs,data)))
    if not (target/"cf20.jsonl").exists():
        src = Path("experiments/paper_reviewer_audit_20261126/fixed_code_inputs.json")
        import json
        roster = {r["row_id"] for r in cf_roster()}
        raw = json.loads(src.read_text(encoding="utf-8"))
        cases = {r["row_id"]:data.Candidate(**r) for r in raw if r["row_id"] in roster}
        assert cases.keys()==roster and len(cases)==40
        base.write_jsonl(target/"cf20.jsonl",base.predict(model,cases,{}))
    base.write_json(target/"fit_metadata.json",dict(condition=condition,seed=seed,
        parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        checkpoint_sha256=base.file_hash(path)))


def cf_roster():
    return [r for r in base.csv_rows(P4/"CF_ARCHIVED_ROSTER.csv") if r["wording"] in ("conform","violate")]


def polarity_report():
    labels,common = dev()
    roster = cf_roster()
    result, details, fits = [], [], []
    fields = ("macro_f1","precision","recall","auroc","fp","cf20_correct_direction_count","cf20_mean_margin")
    for condition,name in CONDITIONS.items():
        for seed in SEEDS:
            target = OUT/"runs"/condition/str(seed)
            import json
            fits.append(json.loads((target/"fit_metadata.json").read_text()))
            p = scores(target/"dev.jsonl",labels.keys())
            cf = scores(target/"cf20.jsonl",{r["row_id"] for r in roster})
            families = defaultdict(dict)
            for r in roster:
                families[r["probe_source"],r["family"],r["code_sha256"]][r["wording"]]=cf[r["row_id"]]
            assert len(families)==20
            margins = []
            for (source,family,_),pair in sorted(families.items()):
                margin = pair["violate"]-pair["conform"]
                margins.append(margin)
                details.append(dict(condition=name,seed=seed,family_id=f"{source}/{family}",
                    p_conform=pair["conform"],p_violate=pair["violate"],margin=margin,correct_direction=margin>0))
            def add(split,**values):
                result.append(dict(condition=name,split=split,seed=seed,
                                   **{f:values.get(f,"") for f in fields}))
            for split,ids in (("Dev-323",labels),("Common-262",sorted(common))):
                y=np.array([labels[r] for r in ids])
                s=np.array([p[r] for r in ids])
                pred=s>=.5
                add(split,macro_f1=f1_score(y,pred,average="macro",zero_division=0),
                    precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),
                    auroc=roc_auc_score(y,s),fp=int(((y==0)&pred).sum()))
            add("CF-20",cf20_correct_direction_count=sum(m>0 for m in margins),
                cf20_mean_margin=sum(margins)/20)
    assert len({(r["parameters"],r["trainable_parameters"]) for r in fits})==1
    summary=[]
    for name in CONDITIONS.values():
        for split in ("Dev-323","Common-262","CF-20"):
            rows=[r for r in result if r["condition"]==name and r["split"]==split]
            for statistic,func in (("mean",np.mean),("std",lambda v:np.std(v,ddof=1))):
                summary.append(dict(condition=name,split=split,seed=statistic,
                    **{f:float(func([r[f] for r in rows])) if rows[0][f]!="" else "" for f in fields}))
    csv_save("POLARITY_CONTROL_K1.csv",result+summary)
    csv_save("POLARITY_CF20_BY_FAMILY.csv",details)
    base.write_json(OUT/"PROMPT5_SUMMARY.json",dict(polarity=summary,fit_metadata=fits))


if __name__ == "__main__":
    torch.set_num_threads(2)
    action=sys.argv[1]
    if action=="fit":
        fit(sys.argv[2],int(sys.argv[3]))
    else:
        {"alerts":alert_budget,"groups":group_counts,"report":polarity_report}[action]()
