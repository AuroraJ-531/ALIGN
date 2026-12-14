import csv
import json
import sqlite3
import sys
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import f1_score

from worker import ARCH, ARCHIVED, OUT, P1, P2, P4, SEEDS, admitted, csv_rows, fit, history_for, records, visible
from shared import FORMAL, RQ3, write_json


def save(name,rows):
    tmp=OUT/(name+".tmp")
    with tmp.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(OUT/name)


def seed_gap(dev):
    common=sorted(r["row_id"] for r in csv_rows(ARCH/"COHORT_MEMBERSHIP.csv") if r["common_262"]=="1")
    assert len(common)==262
    labels=np.array([dev[r]["label"] for r in common])
    runs=[]
    ref=RQ3/"T1/best.pt"
    base=torch.load(ref,map_location="cpu",weights_only=True)["spec"]
    for seed in SEEDS:
        path=ARCHIVED/"baseline"/str(seed)/"spec.json"
        spec=json.loads(path.read_text())
        diffs={k:{"locked":base["model"].get(k),"train_only":v} for k,v in spec["model"].items()
               if base["model"].get(k,v)!=v}
        runs.append(dict(checkpoint_kind="train_only_baseline",seed=seed,model_differences=diffs,
            q0_sha256=spec["q0_sha256"], same_q0=spec["q0_sha256"]==base["q0_sha256"],
            same_optimizer_settings=spec["train"]==base["training"],
            **distribution(ARCH/"runs/locked_v1/dev_blind/baseline"/f"{seed}.jsonl",common,labels)))
    locked=dict(seed=20261020,q0_sha256=base["q0_sha256"],
                **distribution(P4/"T1_dev.jsonl",common,labels))
    values=[r["macro_f1"] for r in runs]
    audit=OUT/"SEED_GAP_CACHE_COUNTS.json"
    counts=json.loads(audit.read_text(encoding="utf-8"))["counts"] if audit.exists() else None
    write_json(OUT/"SEED_GAP_DIAGNOSIS.json",dict(cohort="Common-262",locked_t1=locked,train_only=runs,
       train_only_macro_f1_mean=float(np.mean(values)),train_only_macro_f1_sd=float(np.std(values,ddof=1)),
       graph_and_teacher_cache_exposure="replayed on identical inputs in SEED_GAP_CACHE_COUNTS.json",
       shared_retrieval_and_cache_counts=counts,
       conclusion="Matching model, optimization settings and Q0 are recorded. The reproduced seed stays near the locked score. The other seeds flag substantially more VIOLATE examples at 0.50. This is evidence of seed-level operating-point drift; exact causal attribution requires a controlled retraining comparison."))


def distribution(path,common,labels):
    rows={r["row_id"]:r for r in records(path)}
    p=np.array([float(rows[r]["probability"]) if "probability" in rows[r] else expit(rows[r]["logit"]) for r in common])
    return dict(n=len(p),probability_mean=float(p.mean()),probability_sd=float(p.std()),
        fraction_within_0_01_of_0_50=float(np.mean(abs(p-.5)<=.01)),fraction_within_0_05_of_0_50=float(np.mean(abs(p-.5)<=.05)),
        predicted_violate_rate=float(np.mean(p>=.5)),macro_f1=float(f1_score(labels,p>=.5,average="macro")))


def localization():
    ledger=csv_rows(P1/"EVIDENCE_LOCALIZATION_BY_SAMPLE.csv")
    assert len(ledger)==101
    mapped=[r for r in ledger if r["status"]=="mapped_old_lines" and r["eligible"]=="True"]
    assert len(mapped)==80 and sum(r["status"]=="insertion_only_no_old_line" for r in ledger)==21
    rows=[]
    for name,cases in (("SWE-101",ledger),("SWE-80-non-insertion",mapped)):
        for method,column in (("ALIGN edge logit","ALIGN"),("BM25","BM25"),("Teacher Contradict","Teacher")):
            covered=[int(r[column+"_rank"]) for r in cases if int(r[column+"_rank"])>0]
            n=len(covered)
            assert all((int(r["ALIGN_rank"])>0)==(int(r["BM25_rank"])>0)==(int(r["Teacher_rank"])>0) for r in cases)
            rows.append(dict(scope=name,method=method,n_programs=len(cases),n_candidate_covered=n,
                candidate_recall=n/len(cases),conditional_hit_at_1=sum(r<=1 for r in covered)/n,
                conditional_hit_at_3=sum(r<=3 for r in covered)/n,conditional_hit_at_5=sum(r<=5 for r in covered)/n,
                conditional_mrr=sum(1/r for r in covered)/n))
    save("LOCALIZATION_DECOMPOSITION.csv",rows)
    return (next(r for r in mapped if int(r["ALIGN_rank"])==1),
            next(r for r in mapped if int(r["ALIGN_rank"])>3))


def cases_and_coupling(selected):
    import pyarrow.parquet as pq
    data,_,_=fit.archive()
    from p2_semantic import Cache,identity,jobs,topk_indices
    dev=visible("dev",data.Candidate)
    histories=history_for(dev,data)
    blind={r["row_id"]:r for r in records(P1/"blind_inference.jsonl")}
    selected_map={r["row_id"]:r for r in selected}
    raw=Path("experiments/phase8_swebench_requirement_pilot_v1/raw/verified.parquet")
    patches={r["instance_id"]:r["patch"] for r in pq.read_table(raw,columns=["instance_id","patch"]).to_pylist()}
    import importlib.util
    arg=importlib.util.spec_from_file_location("prompt1_localization",P1/"score.py")
    mod=importlib.util.module_from_spec(arg)
    sys.path.insert(0,str(P1))
    arg.loader.exec_module(mod)
    dev_meta=admitted("DEVELOPMENT",with_labels=False)
    common={r["row_id"] for r in csv_rows(ARCH/"COHORT_MEMBERSHIP.csv") if r["common_262"]=="1"}
    source_count=defaultdict(Counter)
    coupling,examples=[],{}
    with_store=Cache()
    version=identity()
    for rid,x in dev.items():
        g=data.graph(x,histories.get(rid,{}),5)
        edges=g["edges"]
        linked=defaultdict(set)
        for edge in edges:
            linked[edge["span"]].add(edge["atom"])
        n_shared=sum(len(v)>=2 for v in linked.values())
        coupling.append(dict(row_id=rid,n_shared=n_shared,n_candidate_statements=len(linked),
            shared_statement_fraction=n_shared/len(linked) if linked else 0))
        selected_indices=set(topk_indices(edges,1))
        for n,(edge,job) in enumerate(zip(edges,jobs(x,g,version),strict=True)):
            source=("not_selected_fallback" if n not in selected_indices else "semantic_cache_hit" if with_store.preferred(job)
                    else "historical_hit" if edge.get("phase6t_prior") else "selected_cache_miss")
            for cohort in ("Dev-323","Common-262") if rid in common else ("Dev-323",):
                source_count[cohort][source]+=1
                source_count[cohort]["retrieval_"+str(edge["source"])]+=1
        if rid not in selected_map:
            continue
        archived=blind[rid]["edges"]
        assert len(archived)==len(edges)
        for edge,(lo,hi,*_) in zip(edges,archived,strict=True):
            span=g["spans"][edge["span"]]
            assert (span.start_line,span.end_line)==(lo,hi)
        top=max(range(len(archived)),key=lambda i:(archived[i][2],-i))
        edge=edges[top]
        lo,hi,logit,bm25,teacher=archived[top]
        meta=selected_map[rid]
        gold,status=mod.old_hunks(patches[dev_meta[rid]["family"].removeprefix("swe_bench_verified-")],
                                  meta["source_path"],x.code)
        assert status=="mapped_old_lines" and len(gold)==int(meta["n_gold_old_lines"])
        examples[rid]=dict(row_id=rid,case="rank1_hit" if meta["ALIGN_rank"]=="1" else "covered_outside_top3",
            requirement_atom=g["atoms"][edge["atom"]].raw_text,rank1_statement=g["spans"][edge["span"]].text,
            rank1_lines=[lo,hi],gold_old_lines=sorted(gold),rank=int(meta["ALIGN_rank"]),
            edge_logit=logit,bm25=bm25,teacher_contradict=teacher)
    with_store.close()
    save("COUPLING_INPUT_LEDGER.csv",coupling)
    assert len(examples)==2
    write_json(OUT/"LOCALIZATION_CASES.json",[examples[r["row_id"]] for r in selected])
    write_json(OUT/"SEED_GAP_CACHE_COUNTS.json",dict(scope="shared_graph_and_q0_protocol",counts=source_count))


def cache_cost():
    documented=FORMAL/"P2_INFERENCE_PERFORMANCE.md"
    files=[FORMAL/"p2_semantic.sqlite3",FORMAL/"formal/p2_frozen.sqlite3",fit.Q0,
           FORMAL/"formal/fair_recovery_20261113_090226/historical_mutated.sqlite3",
           FORMAL/"formal/topk_start.sqlite3"]
    items=[]
    allocated={}
    for path in files:
        with sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as db:
            keys=db.execute("SELECT count(*) FROM semantic").fetchone()[0]
        stat=path.stat()
        allocated[stat.st_dev,stat.st_ino]=stat.st_blocks*512
        items.append(dict(path=str(path),bytes=stat.st_size,mb=stat.st_size/1e6,semantic_keys=keys))
    stages={}
    for stage in ("fit","eval"):
        source=FORMAL/"formal"/f"p2_top3_{stage}_summary.json"
        run=json.loads(source.read_text())
        stages[stage]=dict(requests=run["totals"]["requests"],seconds=run["elapsed_seconds"],
                           requests_per_s=run["totals"]["requests"]/run["elapsed_seconds"],source=str(source))
    write_json(OUT/"CACHE_LIFECYCLE_COST.json",dict(documented_requests=51945,documented_edge_attempts=77334,
        documented_successful_keys=71852,files=items,n_files=len(items),snapshot_total_mb=sum(r["mb"] for r in items),
        snapshot_allocated_disk_mb=sum(allocated.values())/1e6,
        totals_include_overlapping_snapshots=True,full_wallclock_status="not_logged",logged_stage_windows=stages,measured_window_edges=69599,
        measured_window_seconds=55283.1,measured_window_edges_per_s=69599/55283.1,
        estimated_status="estimated",seconds_using_logged_first_batch_request_latency=51945*26.629/9,
        estimate_note="Uses the archived first batch mean seconds per Qwen3-8B request. Mixed intervals, batching, retries and cache snapshots prevent an exact total.",
        first_batch_requests=9,first_batch_seconds=26.629,reference=str(documented)))


if __name__=="__main__":
    torch.set_num_threads(2)
    action=sys.argv[1] if len(sys.argv)>1 else "all"
    if action=="all":
        seed_gap(admitted("DEVELOPMENT",with_labels=True))
        cache_cost()
    cases_and_coupling(localization())
