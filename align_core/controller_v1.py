"""Run the locked ALIGN sequence on one empty GPU at a time."""
import argparse
import fcntl
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.optimize import minimize_scalar

from dataset import SEEDS, FOLD_SEED, admitted, check_partitions, file_hash, train_folds

HERE = Path(__file__).resolve().parent
BASE = dict(top_k=5, compact_evidence=False, rank_gate=False, beta=0., margin=None, cross=False)
ARMS = {"baseline": BASE}
PARENTS = {}
for name, parent, change in (
    ("kr2", "baseline", dict(top_k=2)),
    ("kr3", "baseline", dict(top_k=3)),
    ("compact", "kr3", dict(compact_evidence=True)),
    ("gate", "compact", dict(rank_gate=True)),
    ("beta025", "gate", dict(beta=.25)),
    ("beta035", "gate", dict(beta=.35)),
    ("margin030", "beta025", dict(margin=.3)),
    ("margin050", "beta025", dict(margin=.5)),
    ("cross", "margin030", dict(cross=True)),
):
    ARMS[name] = ARMS[parent] | change
    PARENTS[name] = parent
PARENTS["temperature"] = "cross"


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_logits(path):
    with path.open(encoding="utf-8") as stream:
        pairs = [json.loads(line) for line in stream if line.strip()]
    records = {r["row_id"]: r for r in pairs}
    if len(records) != len(pairs):
        raise ValueError(f"Duplicate prediction IDs in {path}")
    return records


def temperatures(out, train, folds):
    result = {}
    for seed in SEEDS:
        oof = {}
        for fold in range(5):
            records = read_logits(out / f"cross_cv/{seed}/fold{fold}/holdout.jsonl")
            expected = {rid for rid, f in folds.items() if fold == f}
            if records.keys() != expected or oof.keys() & expected:
                raise ValueError(f"Incomplete or overlapping held-out fold {fold}, seed {seed}")
            oof.update(records)
        ids = list(train)
        z = np.asarray([oof[rid]["logit"] for rid in ids])
        y = np.asarray([train[rid]["label"] for rid in ids])

        def nll(log_t):
            logits = z * np.exp(-log_t)
            return np.mean(np.logaddexp(0, logits) - y * logits)

        # Explicit bounds prevent a degenerate optimizer from generating an
        # infinite temperature. Bounds and criterion are fixed before scoring.
        opt = minimize_scalar(nll, bounds=(np.log(.05), np.log(20)), method="bounded")
        if not opt.success:
            raise ValueError(f"TRAIN calibration failed for seed {seed}")
        result[str(seed)] = dict(temperature=float(np.exp(opt.x)), train_oof_n=len(ids),
                                 nll_before=float(nll(0)), nll_after=float(opt.fun))
    return result


def idle_gpu(wait):
    last_log = 0.
    while True:
        query = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
                                         "--format=csv,noheader,nounits"], text=True)
        occupied = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid",
                                             "--format=csv,noheader,nounits"], text=True)
        busy = set(occupied.split())
        for index, uid, memory, utilization in (line.split(", ") for line in query.splitlines()):
            if uid not in busy and int(memory) < 1024 and int(utilization) < 10:
                return index
        if not wait:
            return None
        if time.monotonic() - last_log >= 300:
            print(json.dumps(dict(event="WAITING_FOR_IDLE_GPU", time=time.time(),
                                  devices=query.splitlines())), flush=True)
            last_log = time.monotonic()
        time.sleep(45)


def execute(out, name, arguments, wait, use_gpu=True):
    gpu = idle_gpu(wait) if use_gpu else None
    if use_gpu and gpu is None:
        raise RuntimeError("All GPUs have active jobs. Rerun later or pass --wait-gpu.")
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    started = time.time()
    ledger = out / "RUN_LEDGER.jsonl"
    with ledger.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(event="START", name=name, time=started, gpu=gpu)) + "\n")
    log_path = out / "logs" / (name + ".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        done = subprocess.run([sys.executable, "-u", *arguments], env=env, stdout=log, stderr=subprocess.STDOUT)
    with ledger.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(event="END", name=name, time=time.time(), seconds=time.time() - started,
                                     gpu=gpu, returncode=done.returncode, log=str(log_path))) + "\n")
    done.check_returncode()


def configured(out, cohort):
    train = admitted("TRAIN", with_labels=True)
    folds = train_folds(train)
    partition_audit = check_partitions(train, admitted("DEVELOPMENT", with_labels=False))
    protocol = dict(seeds=SEEDS, arms=ARMS, parents=PARENTS, folds=folds, fold_seed=FOLD_SEED,
                    teacher_budget=1, initialization="fresh heads and LoRA on pinned local CodeT5+",
                    epoch=3, threshold=.5, no_dev_selection=True, partition_audit=partition_audit,
                    temperature={"fit": "per-seed TRAIN cross-fitted logits", "bounds": [.05, 20]},
                    bootstrap={"root_seed": 20261201, "reps": 3000, "unit": ["source", "family"]},
                    packages={p: metadata.version(p) for p in
                              ("torch", "transformers", "peft", "scikit-learn", "numpy", "scipy")},
                    script_sha256={name: file_hash(HERE / name) for name in
                                   ("controller.py", "dataset.py", "fit.py", "align_model.py", "evaluate.py")},
                    cohort_sha256=file_hash(cohort))
    path = out / "protocol.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != json.loads(json.dumps(protocol)):
            raise ValueError("Protocol differs. Start a fresh output directory.")
    else:
        save(path, protocol)
    return train, folds, file_hash(path)


def run(out, cohort, wait):
    train, folds, protocol_hash = configured(out, cohort)
    checkpoints = {}
    for name, arm in ARMS.items():
        for seed in SEEDS:
            target = out / "full" / name / str(seed)
            if not (target / "done.json").is_file():
                execute(out, f"fit_{name}_{seed}", [str(HERE / "fit.py"), "fit",
                        "--arm", json.dumps(arm), "--seed", str(seed), "--out", str(target),
                        "--protocol-hash", protocol_hash], wait)
            checkpoints[f"{name}/{seed}"] = target / "epoch3.pt"
    for seed in SEEDS:
        for fold in range(5):
            target = out / "cross_cv" / str(seed) / f"fold{fold}"
            if not (target / "done.json").is_file():
                execute(out, f"cv_cross_{seed}_{fold}", [str(HERE / "fit.py"), "fit",
                        "--arm", json.dumps(ARMS["cross"]), "--seed", str(seed), "--fold", str(fold),
                        "--out", str(target), "--protocol-hash", protocol_hash], wait)
    lock = out / "LOCK_BEFORE_DEV.json"
    expected = dict(protocol_sha256=protocol_hash, checkpoint_sha256={key: file_hash(path)
                    for key, path in checkpoints.items()}, temperature=temperatures(out, train, folds),
                    cohort_sha256=file_hash(cohort))
    if lock.exists():
        if json.loads(lock.read_text(encoding="utf-8")) != expected:
            raise ValueError("Saved scoring lock differs")
    else:
        save(lock, expected)
    for name, checkpoint in checkpoints.items():
        prediction = out / "dev_blind" / (name + ".jsonl")
        prediction.parent.mkdir(parents=True, exist_ok=True)
        if not prediction.exists():
            execute(out, "infer_" + name.replace("/", "_"), [str(HERE / "fit.py"), "infer",
                    "--checkpoint", str(checkpoint), "--lock", str(lock), "--out", str(prediction)], wait)
    execute(out, "score_locked_dev", [str(HERE / "evaluate.py"), str(out), str(cohort)], wait, use_gpu=False)
    print(json.dumps(dict(event="COMPLETED", time=time.time(), output=str(out))), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--wait-gpu", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    cohort = args.cohort.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.prepare_only:
            _, _, proof = configured(out, cohort)
            print(json.dumps(dict(event="PREPARED", protocol_sha256=proof)), flush=True)
        else:
            run(out, cohort, args.wait_gpu)


if __name__ == "__main__":
    main()

