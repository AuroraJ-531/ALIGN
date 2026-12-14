import csv
import inspect
import json
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"prompt2"))
from shared import ARCHIVE, FORMAL, RQ3, admitted, csv_rows, file_hash, history_for, records, visible, write_json, write_jsonl
from fit_bootstrap import archive
from finalize import classification

data, run = archive()
import hgt
import mil
import model as model_module

Q0 = FORMAL/"formal/fair_recovery_20261113_090226/fit.sqlite3"
CK = {1:RQ3/"T1/best.pt",3:Q0.parent/"full/best.pt"}
SHA = {1:"61d4d3de42854f25c1d9bf4597e15cc5117f172961adef74fc558cb9f8285bff",
       3:"2f6a249ac53bad6070a402ec2a0a0fc4ddf5ee9bee6da6ba671be33cea817bbb"}
ARMS = {"unconditioned_k3":("Unconditioned HGT",3),
        "unconditioned_k1":("Unconditioned HGT",1),"mean_k3":("Mean-only EdgeMIL",3)}
SEED = 20261020


def intervention(arm):
    if arm.startswith("unconditioned"):
        original = hgt.HGTLayer.forward
        def unconditioned(self,node_x,edge_index,q0_features,q0_evaluated):
            return original(self,node_x,edge_index,q0_features,torch.zeros_like(q0_evaluated))
        hgt.HGTLayer.forward = unconditioned
    else:
        source = textwrap.dedent(inspect.getsource(mil.HierarchicalEdgeMIL.forward))
        original = "_smooth_max(edge_logits[indices], self.atom_temperature)"
        assert source.count(original)==1
        ns = {}
        exec(compile(source.replace(original,"edge_logits[indices].mean()"),
                     "<mean edge peak>","exec"),vars(mil),ns)
        mil.HierarchicalEdgeMIL.forward = ns["forward"]


def locked(k):
    assert file_hash(CK[k])==SHA[k]
    state=torch.load(CK[k],map_location="cpu",weights_only=True)
    assert state["epoch"]==3 and state["spec"]["seed"]==SEED
    assert state["spec"]["model"]["llm_k"]==k and state["spec"]["model"]["top_k"]==5
    return state


def get_model(state):
    torch.manual_seed(SEED)
    config=state["spec"]["model"]
    model=run.Model(config).cuda().eval()
    if config["arm"]=="no_hgt":
        model.hgt.requires_grad_(False)
    run.restore(model,state["weights"])
    return model


@torch.inference_mode()
def predict(model, inputs, history):
    for rid,x in inputs.items():
        p=float(model(x,history.get(rid,{}))["program_probability_violate"][0])
        model._formal_tokens.clear()
        model._formal_graphs.clear()
        yield dict(row_id=rid,probability=p)


def run_ablation(arm):
    _,k=ARMS[arm]
    state = locked(k)
    assert file_hash(Q0)==state["spec"]["q0_sha256"]
    intervention(arm)
    target = OUT/arm
    target.mkdir(exist_ok=True)
    path = target/"last.pt"
    spec = state["spec"]
    cfg = dict(spec["model"],prompt4_arm=arm)
    tr = spec["training"]
    assert tr["epochs"]==3 and tr["threshold"]==.5
    training=admitted("TRAIN",with_labels=True)
    inputs=visible("train",data.Candidate)
    assert len(inputs)==1162 and inputs.keys()==training.keys()
    train_targets={rid:data.Target(r["source"],r["family"],"TRAIN",r["label"],"",
                                   r["provenance"]) for rid,r in training.items()}
    history=history_for(inputs,data)
    torch.manual_seed(SEED)
    model=run.Model(cfg).cuda()
    if not path.exists() or torch.load(path,map_location="cpu",weights_only=True)["epoch"]<3:
        run.train(SimpleNamespace(run=target,resume=path.exists(),seed=SEED,device="cuda",
                    warmstart_phase6t_lora=False),cfg,tr,model,inputs,train_targets,
                    dict.fromkeys(inputs,"ADMITTED"),history)
    last = torch.load(path,map_location="cpu",weights_only=True)
    assert last["epoch"]==3 and last["spec"]["model"]==cfg
    run.restore(model,last["weights"])
    if not (target/"dev.jsonl").exists():
        model.eval()
        dev = visible("dev",data.Candidate)
        write_jsonl(target/"dev.jsonl",predict(model,dev,history_for(dev,data)))


def reference():
    dev=visible("dev",data.Candidate)
    hist=history_for(dev,data)
    for k in (1,3):
        path=OUT/f"T{k}_dev.jsonl"
        if not path.exists():
            model=get_model(locked(k))
            write_jsonl(path,predict(model,dev,hist))
            del model


def archived_controls():
    dev=visible("dev",data.Candidate)
    hist=history_for(dev,data)
    controls=(
        ("B2",RQ3.parent/"rq2_ablation/B2/last.pt","597cbf90bd423bb87ba5295ec4cab418161f6a8b52e70fcdf35a1a7f3dea3c4a"),
        ("MAX",RQ3/"MAX/last.pt","9a17a4ebf8ff6b2bed626c867da15f7431f33c08cfba456157a57c65058f18b3"),
    )
    for name,checkpoint,digest in controls:
        path=OUT/f"{name}_epoch3_dev.jsonl"
        if path.exists():
            continue
        assert file_hash(checkpoint)==digest
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        assert state["epoch"]==3 and state["spec"]["seed"]==SEED
        model=get_model(state)
        write_jsonl(path,predict(model,dev,hist))
        del model


def timing():
    state=locked(1)
    class NullStore:
        def preferred(self,_):
            raise AssertionError("Unexpected teacher cache lookup")
    model_module.Cache=NullStore
    model_module.identity=lambda:"no_teacher"
    model=get_model(state)
    model.cfg=dict(model.cfg,llm_k=0)
    # Disable atom memoization without switching away from the archival GPU
    # encoder path. Each row has fresh graph/token state.
    data.atomize_once=data.split_requirement
    rows=records(OUT.parent/"prompt2/inputs_dev.jsonl")
    common={r["row_id"] for r in csv_rows(ARCHIVE/"COHORT_MEMBERSHIP.csv") if r["common_262"]=="1"}
    assert len(rows)==323 and len(common)==262
    checkpoint = OUT/"uncached_partial.jsonl"
    results={r["row_id"]:r for r in records(checkpoint)} if checkpoint.exists() else {}
    def once(row):
        model._formal_tokens.clear()
        model._formal_graphs.clear()
        torch.cuda.synchronize()
        start=time.perf_counter()
        result=model(data.Candidate(**row),{})
        torch.cuda.synchronize()
        duration=time.perf_counter()-start
        assert all(e["semantic_source"]=="UNCERTAIN_FALLBACK" for e in result["graph"]["edges"])
        return dict(row_id=row["row_id"],probability=float(result["program_probability_violate"][0]),
                    seconds=duration,candidate_edges=len(result["graph"]["edges"]),
                    peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20)
    with torch.inference_mode(), checkpoint.open("a",encoding="utf-8",buffering=1) as stream:
        once(next(row for row in rows if row["row_id"] in common))
        for row in sorted(rows,key=lambda r:(r["row_id"] not in common,r["row_id"])):
            if row["row_id"] in results:
                continue
            torch.cuda.reset_peak_memory_stats()
            entry=once(row)
            results[row["row_id"]]=entry
            stream.write(json.dumps(entry)+"\n")
    assert len(results)==323
    selected=[r for rid,r in results.items() if rid in common]
    z=np.asarray([r["seconds"] for r in selected])
    write_json(OUT/"uncached_timing_stats.json",dict(n_timed=len(selected),mean_s=float(z.mean()),
        median_s=float(np.median(z)),p95_s=float(np.quantile(z,.95)),
        throughput_cand_per_s=len(z)/float(z.sum()),candidate_edges_per_s=sum(r["candidate_edges"] for r in selected)/float(z.sum()),
        peak_gpu_mib=max(r["peak_gpu_mib"] for r in selected),device=torch.cuda.get_device_name(),
        llm_calls=0,teacher_cache_lookups=0,historical_graph_cache_lookups=0))
    write_jsonl(OUT/"UNCACHED_DEV_PREDICTIONS.jsonl",results.values())


if __name__=="__main__":
    torch.set_num_threads(2)
    action=sys.argv[1]
    if action in ARMS:
        run_ablation(action)
    else:
        {"reference":reference,"timing":timing,"archived_controls":archived_controls}[action]()
