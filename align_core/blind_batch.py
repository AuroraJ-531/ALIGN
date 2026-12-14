"""Run and lock DEV predictions without requesting the DEV target column."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from dataset import admitted, file_hash, history_for, read_csv, visible_inputs


HERE = Path(__file__).resolve().parent


def frozen(out, cohort):
    lock_path = out / "LOCK_BEFORE_DEV.json"
    lock = json.loads(lock_path.read_text(encoding="utf8"))
    files = {"protocol_sha256": out / "protocol.json",
             "schedule_sha256": out / "SCHEDULE_V2_TRAIN_ONLY.json",
             "shared_gpu_policy_sha256": out / "SHARED_GPU_POLICY_V4.json",
             "cohort_sha256": cohort}
    for key, file in files.items():
        if lock[key] != file_hash(file):
            raise ValueError(f"Frozen {key} differs")
    schedule = json.loads(files["schedule_sha256"].read_text(encoding="utf8"))
    jobs = [f"{arm}/{seed}" for arm in schedule["ordered_full_arms"] for seed in schedule["seeds"]]
    if len(jobs) != 33 or set(jobs) != lock["checkpoint_sha256"].keys():
        raise ValueError("The lock does not cover all 33 arms and seeds")
    for name in ("fit.py", "dataset.py", "align_model.py"):
        protocol = json.loads(files["protocol_sha256"].read_text(encoding="utf8"))
        if file_hash(HERE/name) != protocol["script_sha256"][name]:
            raise ValueError(f"Frozen code differs: {name}")
    roster = {r["row_id"]:r["source"] for r in read_csv(cohort) if r["development_323"]=="1"}
    if len(roster)!=323:
        raise ValueError("Invalid frozen roster")
    return lock, lock_path, jobs, roster


def validate(path, roster):
    allowed = {"row_id","logit","global_logit","local_logit","edge_count","verifier_valid"}
    with path.open(encoding="utf8") as inp:
        rows = [json.loads(x) for x in inp if x.strip()]
    if len(rows)!=323 or {r["row_id"] for r in rows}!=roster.keys():
        raise ValueError(f"Invalid prediction coverage: {path}")
    for row in rows:
        if set(row)!=allowed or not all(math.isfinite(row[k]) for k in ("logit","global_logit","local_logit")):
            raise ValueError(f"Unexpected fields or nonfinite scores: {path}")


def worker(out, lock, roster, jobs):
    import torch
    import fit
    if file_hash(fit.Q0)!=fit.Q0_HASH:
        raise ValueError("Q0 does not match the frozen cache")
    data,run,cls=fit.archive()
    torch.set_num_threads(2)
    device=torch.device("cuda")
    dev=admitted("DEVELOPMENT",with_labels=False)
    if {r:x["source"] for r,x in dev.items()}!=roster:
        raise ValueError("Prediction-time manifest differs from locked DEV roster")
    inputs=visible_inputs(dev,data)
    history=history_for(dev,data)
    model=None
    previous=None
    for job in jobs:
        arm,seed=job.split("/")
        path=out/"dev_blind"/(job+".jsonl")
        if path.exists():
            validate(path,roster)
            print(json.dumps({"event":"REUSE_BLIND","job":job}),flush=True)
            continue
        start=time.time()
        path.parent.mkdir(parents=True,exist_ok=True)
        cp=out/"full"/job/"epoch3.pt"
        if file_hash(cp)!=lock["checkpoint_sha256"][job]:
            raise ValueError(f"Checkpoint differs from the lock: {job}")
        payload=torch.load(cp,map_location="cpu",weights_only=True)
        spec=payload["spec"]
        if (spec["protocol_sha256"]!=lock["protocol_sha256"] or spec["holdout_fold"]!=-1
                or spec["seed"]!=int(seed) or spec["q0_sha256"]!=fit.Q0_HASH):
            raise ValueError(f"Unexpected provenance for {job}")
        torch.manual_seed(int(seed))
        if previous!=spec["model"]:
            model=None
            torch.cuda.empty_cache()
            model=cls(spec["model"]).to(device)
            previous=spec["model"]
        run.restore(model,payload["weights"])
        print(json.dumps({"event":"BLIND_START","job":job,"time":start}),flush=True)

        def stream():
            for i,row in enumerate(fit.predict(model,inputs,history,dev),1):
                if i%100==0:
                    print(json.dumps({"event":"BLIND_STEP","job":job,"n":i}),flush=True)
                yield row

        fit.write_rows(path,stream())
        validate(path,roster)
        print(json.dumps({"event":"BLIND_DONE","job":job,"seconds":time.time()-start}),flush=True)


def dispatch(out, cohort, lock, jobs, roster):
    root=out/"blind_logs"
    root.mkdir(exist_ok=True)
    current=[j for j in jobs if not (out/"dev_blind"/(j+".jsonl")).exists()]
    if not current:
        return
    devices=[]
    while len(devices)<2:
        lines=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.free",
                                      "--format=csv,noheader,nounits"],text=True).splitlines()
        devices=[(i,u,int(n)) for i,u,n in (tuple(x.strip() for x in line.split(",")) for line in lines)
                 if int(n)>=6144]
        if len(devices)<2:
            print(json.dumps({"event":"BLIND_WAIT_MEMORY","eligible":len(devices)}),flush=True)
            time.sleep(30)
    # Keep each arm's three seeds together, with one process on each card.
    ordered=list(dict.fromkeys(j.split("/")[0] for j in current))
    arms=["cross","cross_on_kr3"]+[a for a in ordered if a not in ("cross","cross_on_kr3")]
    groups=[[j for arm in arms[i::2] for j in current if j.startswith(arm+"/")] for i in (0,1)]
    processes=[]
    for group,(idx,uuid,free) in zip(groups,devices):
        if not group:continue
        env=os.environ | {"CUDA_VISIBLE_DEVICES":uuid,"OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2",
                         "OPENBLAS_NUM_THREADS":"2","TOKENIZERS_PARALLELISM":"false",
                         "PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True"}
        path=root/f"gpu{idx}.log"
        with path.open("a",encoding="utf8") as log:
            proc=subprocess.Popen([sys.executable,"-u",str(Path(__file__)),str(out),str(cohort),
                                   "--worker",*group],env=env,stdout=log,stderr=subprocess.STDOUT)
        processes.append((idx,proc))
        print(json.dumps({"event":"BLIND_WORKER","gpu":idx,"pid":proc.pid,"jobs":len(group)}),flush=True)
    errors=[(idx,status) for idx,proc in processes if (status:=proc.wait())!=0]
    if errors:
        raise RuntimeError(f"Blind GPU workers failed: {errors}")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("cohort",type=Path)
    parser.add_argument("--worker",nargs="+")
    args=parser.parse_args()
    out=args.out.resolve()
    cohort=args.cohort.resolve()
    lock,path,jobs,roster=frozen(out,cohort)
    if args.worker:
        worker(out,lock,roster,args.worker)
        return
    with (out/".blind_batch.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dispatch(out,cohort,lock,jobs,roster)
        for job in jobs:
            validate(out/"dev_blind"/(job+".jsonl"),roster)
        print(json.dumps({"event":"BLIND_BATCH_READY","predictions":len(jobs),"rows_per_file":len(roster),
                          "parent_lock_sha256":file_hash(path)}),flush=True)


if __name__=="__main__":
    main()

