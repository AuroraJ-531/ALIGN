"""Run the frozen ALIGN batch with staggered shared-GPU dispatch and TRAIN-only calibration."""
import argparse
from collections import Counter
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

from dataset import admitted, file_hash, train_folds

HERE = Path(__file__).resolve().parent
MIN_FREE_MIB = 8192
CROSS_MIN_FREE_MIB = 10240
MAX_CONCURRENT = 4
MAX_PER_GPU = 2
MAX_CROSS_PER_GPU = 1
LAUNCH_INTERVAL = 30
OOM_RETRIES = 3
RETRY_DELAY = 120
ORDER = (
    "baseline", "kr3", "cross", "cross_on_kr3", "kr2", "compact",
    "gate", "beta025", "beta035", "margin030", "margin050",
)
OOM = re.compile(
    r"CUDA out of memory|CUDA error: out of memory|torch(?:\.cuda)?\.OutOfMemoryError|"
    r"CUBLAS_STATUS_ALLOC_FAILED|CUDNN_STATUS_ALLOC_FAILED", re.IGNORECASE
)


@dataclass(frozen=True)
class Job:
    name: str
    arm: str
    seed: int
    folder: Path
    fold: int = -1


def emit(ledger, event, **details):
    item = dict(event=event, time=time.time(), **details)
    with ledger.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(item), flush=True)
    return item


def write_once(path, content):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != content:
            raise ValueError(f"Existing frozen record differs: {path.name}")
        return
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def configure(out, cohort):
    original = out / "protocol.json"
    protocol = json.loads(original.read_text(encoding="utf-8"))
    for name, expected in protocol["script_sha256"].items():
        path = HERE / ("controller_v1.py" if name == "controller.py" else name)
        if file_hash(path) != expected:
            raise ValueError(f"Original source differs: {path.name}")
    if file_hash(cohort) != protocol["cohort_sha256"]:
        raise ValueError("Frozen cohort file differs")
    train = admitted("TRAIN", with_labels=True)
    if train_folds(train) != protocol["folds"]:
        raise ValueError("TRAIN folds differ from the archived allocation")

    protocol_hash = file_hash(original)
    arms = protocol["arms"] | {"cross_on_kr3": protocol["arms"]["kr3"] | {"cross": True}}
    if set(arms) != set(ORDER):
        raise ValueError("Frozen arms do not match the new queue")
    seeds = protocol["seeds"]
    schedule = dict(
        base_protocol_sha256=protocol_hash, scheduler_sha256=file_hash(HERE / "controller_v2_shared.py"),
        scorer_sha256=file_hash(HERE / "evaluate_calibration.py"),
        ordered_full_arms=list(ORDER), seeds=seeds, additional_arms={"cross_on_kr3": arms["cross_on_kr3"]},
        additional_parents={"cross_on_kr3": "kr3", "platt": "cross", "threshold": "cross"},
        max_concurrent=2, per_gpu=1, min_free_mib=8192,
        expandable_segments=True, oom_retries=OOM_RETRIES, retry_delay_seconds=RETRY_DELAY,
        train_only=True, calibration=["temperature", "platt", "threshold"],
        platt_fit="bounded positive-slope NLL with intercept",
        threshold_tie="nearest to probability 0.5, then lower logit",
    )
    schedule_path = out / "SCHEDULE_V2_TRAIN_ONLY.json"
    if json.loads(schedule_path.read_text(encoding="utf-8")) != schedule:
        raise ValueError("Frozen schedule or original scheduling source differs")
    policy_path = out / "SHARED_GPU_POLICY_V3.json"
    write_once(policy_path, dict(
        schedule_sha256=file_hash(schedule_path), controller_sha256=file_hash(Path(__file__)),
        max_concurrent=MAX_CONCURRENT, max_per_gpu=MAX_PER_GPU, max_cross_per_gpu=MAX_CROSS_PER_GPU,
        min_free_mib=MIN_FREE_MIB, cross_min_free_mib=CROSS_MIN_FREE_MIB, launch_interval_seconds=LAUNCH_INTERVAL,
        train_only=True,
    ))
    jobs = [
        Job(f"fit_{arm}_{seed}", arm, seed, out / "full" / arm / str(seed))
        for arm in ORDER for seed in seeds
    ] + [
        Job(f"cv_cross_{seed}_{fold}", "cross", seed, out / "cross_cv" / str(seed) / f"fold{fold}", fold)
        for seed in seeds for fold in range(5)
    ]
    return protocol, protocol_hash, schedule_path, policy_path, arms, train, jobs


def worker_stat(pid):
    try:
        status = (Path("/proc") / str(pid) / "stat").read_text().rsplit(") ", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None if status[0] == "Z" else int(status[19])


@dataclass(frozen=True)
class AdoptedWorker:
    pid: int
    start_ticks: int
    folder: Path

    def poll(self):
        if worker_stat(self.pid) == self.start_ticks:
            return None
        # This process is not a child of the new controller, so its exit
        # status is established by the worker's completion marker and log.
        return 0 if (self.folder / "done.json").is_file() else 1


def live_batch_workers(out):
    # Match only the exact fit.py and run output path passed by this batch.
    fit_path = os.fsencode(str(HERE / "fit.py"))
    workers = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            args = (entry / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if fit_path not in args or b"fit" not in args or b"--out" not in args:
            continue
        output = Path(os.fsdecode(args[args.index(b"--out")+1]))
        pid = int(entry.name)
        ticks = worker_stat(pid)
        if output.is_relative_to(out) and ticks is not None:
            if output in workers:
                raise RuntimeError(f"Duplicate live workers for {output}")
            workers[output] = AdoptedWorker(pid, ticks, output)
    return workers


def recover(log, out, jobs, events):
    active = live_batch_workers(out)
    known = {j.name: j for j in jobs}
    if active.keys() - {j.folder for j in jobs}:
        raise RuntimeError("A live worker has an unknown output path in this batch")
    latest = {e["name"]: e for e in events if "name" in e}
    for name, last in list(latest.items()):
        if name not in known or last["event"] != "START":
            continue
        target = known[name].folder
        if target in active:
            continue
        if (target / "done.json").is_file():
            item = emit(log, "END", name=name, gpu=last["gpu"], returncode=0,
                        recovered_done=True, seconds=json.loads((target / "done.json").read_text())["elapsed_s"])
        else:
            checkpoint = (target / "last.pt").is_file()
            item = emit(log, "INTERRUPTED", name=name, gpu=last["gpu"],
                        previous_start=last["time"], checkpoint_exists=checkpoint,
                        previous_controller_pid=last.get("controller_pid") or 95417,
                        reason="previous controller/worker is absent", resume="checkpoint" if checkpoint else "epoch_1")
        latest[name] = item
    return latest, active


def gpu_snapshot():
    raw = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits",
    ], text=True)
    return [(index, int(amount), uuid) for index, uuid, amount in
            (tuple(field.strip() for field in line.split(",")) for line in raw.splitlines())]


def adopt(log, out, jobs, active, latest, attempts, arms):
    if not active:
        return {}
    by_uuid = {uuid: (index, free) for index, free, uuid in gpu_snapshot()}
    children = {}
    boot = next(int(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
                if line.startswith("btime "))
    per_gpu = Counter()
    per_gpu_cross = Counter()
    for job in jobs:
        process = active.get(job.folder)
        if process is None:
            continue
        proc = Path("/proc") / str(process.pid)
        try:
            device = next(item.split(b"=", 1)[1].decode() for item in
                          (proc / "environ").read_bytes().split(b"\0") if item.startswith(b"CUDA_VISIBLE_DEVICES="))
            path = Path(os.readlink(proc / "fd/1"))
        except (FileNotFoundError, ProcessLookupError):
            continue
        gpu, free = by_uuid[device] if device in by_uuid else next(
            (i, f) for i, f in by_uuid.values() if i == device
        )
        per_gpu[gpu] += 1
        per_gpu_cross[gpu] += bool(arms[job.arm]["cross"])
        if (per_gpu[gpu] > MAX_PER_GPU or per_gpu_cross[gpu] > MAX_CROSS_PER_GPU or
                len(children) >= MAX_CONCURRENT or path.parent != out / "logs"):
            raise ValueError("Existing workers exceed a policy limit or lack an identifiable batch log")
        ordinal = re.search(r"\.attempt-(\d+)\.log$", path.name)
        previous = latest.get(job.name, {})
        number = int(ordinal[1]) if ordinal else previous.get("attempt", 1)
        attempts[job.name] = max(attempts[job.name], number)
        started = boot + process.start_ticks / os.sysconf("SC_CLK_TCK")
        emit(log, "START", name=job.name, gpu=gpu, observed_free_mib=free, pid=process.pid,
             controller_pid=os.getpid(), attempt=number, log=str(path), adopted=True, started_at=started)
        children[job.name] = (job, process, gpu, started, path)
    return children


def available_devices(children, arms, cross):
    per_gpu = Counter(child[2] for child in children.values())
    per_gpu_cross = Counter(child[2] for child in children.values() if arms[child[0].arm]["cross"])
    min_free = CROSS_MIN_FREE_MIB if cross else MIN_FREE_MIB
    available = [
        (gpu, free, uuid) for gpu, free, uuid in gpu_snapshot()
        if free >= min_free and per_gpu[gpu] < MAX_PER_GPU
        and (not cross or per_gpu_cross[gpu] < MAX_CROSS_PER_GPU)
    ]
    return sorted(available, key=lambda pair: (-pair[1], int(pair[0])))


def run_queue(out, log, jobs, arms, protocol_hash):
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    latest, active = recover(log, out, jobs, events)
    attempts = Counter()
    for event in events:
        if event["event"] == "START":
            attempts[event["name"]] = max(attempts[event["name"]], event.get("attempt", 1))
    children = adopt(log, out, jobs, active, latest, attempts, arms)
    last_start = max(
        [e.get("started_at", e["time"]) for e in events if e["event"] == "START"]
        + [child[3] for child in children.values()] + [0.]
    )
    retries = Counter(e["name"] for e in events if e["event"] == "OOM_RETRY")
    ready_at = {
        job.name: latest[job.name]["retry_at"]
        for job in jobs if latest.get(job.name, {}).get("event") == "OOM_RETRY"
    }
    failed = {job.name for job in jobs if latest.get(job.name, {}).get("event") == "END"
              and latest[job.name]["returncode"] != 0}
    pending = [job for job in jobs if job.name not in failed and job.name not in children
               and not (job.folder / "done.json").is_file()]
    waiting_log = 0.
    while pending or children:
        for name, (job, process, gpu, started, path) in list(children.items()):
            status = process.poll()
            if status is None:
                continue
            del children[name]
            # Inspect only the latest attempt; earlier OOMs cannot trigger a retry.
            had_oom = status != 0 and OOM.search(path.read_text(encoding="utf-8", errors="replace"))
            details = dict(name=name, pid=process.pid, gpu=gpu, attempt=attempts[name],
                           returncode=status, seconds=time.time()-started, log=str(path))
            if had_oom and retries[name] < OOM_RETRIES:
                retries[name] += 1
                ready_at[name] = time.time() + RETRY_DELAY
                emit(log, "OOM_RETRY", **details, retry=retries[name], retry_at=ready_at[name])
                pending.append(job)
            else:
                if status == 0 and not (job.folder / "done.json").is_file():
                    details.update(returncode=1, reason="worker exited without done.json")
                if details["returncode"] != 0:
                    failed.add(name)
                emit(log, "END", **details, oom=bool(had_oom))

        eligible = next((job for job in pending if ready_at.get(job.name, 0.) <= time.time()), None)
        if (eligible is not None and len(children) < MAX_CONCURRENT
                and time.time() >= last_start + LAUNCH_INTERVAL):
            cross = arms[eligible.arm]["cross"]
            try:
                slots = available_devices(children, arms, cross)
            except (subprocess.CalledProcessError, OSError, ValueError) as exc:
                if time.monotonic() - waiting_log >= 300:
                    emit(log, "GPU_QUERY_WAIT", reason=str(exc))
                    waiting_log = time.monotonic()
                slots = []
            if not slots:
                if time.monotonic() - waiting_log >= 300:
                    emit(log, "WAITING_FOR_FREE_MEMORY", min_free_mib=CROSS_MIN_FREE_MIB if cross else MIN_FREE_MIB)
                    waiting_log = time.monotonic()
                time.sleep(5)
                continue
            job = eligible
            gpu, free, uuid = slots[0]
            attempts[job.name] += 1
            path = out / "logs" / f"{job.name}.attempt-{attempts[job.name]:02d}.log"
            path.parent.mkdir(exist_ok=True)
            while path.exists():
                attempts[job.name] += 1
                path = out / "logs" / f"{job.name}.attempt-{attempts[job.name]:02d}.log"
            env = os.environ | {"CUDA_VISIBLE_DEVICES": uuid,
                                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
            command = [sys.executable, "-u", str(HERE / "fit.py"), "fit", "--arm", json.dumps(arms[job.arm]),
                       "--seed", str(job.seed), "--fold", str(job.fold), "--out", str(job.folder),
                       "--protocol-hash", protocol_hash]
            with path.open("x", encoding="utf-8") as stream:
                process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                           stdout=stream, stderr=subprocess.STDOUT)
            start = emit(log, "START", name=job.name, gpu=gpu, gpu_uuid=uuid, free_mib=free, pid=process.pid,
                         controller_pid=os.getpid(), attempt=attempts[job.name], log=str(path))
            children[job.name] = (job, process, gpu, start["time"], path)
            pending.remove(job)
            last_start = start["time"]
        if pending or children:
            time.sleep(5)
    return sorted(failed)


def read_logits(path):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    records = {r["row_id"]: float(r["logit"]) for r in rows}
    if len(records) != len(rows) or not np.isfinite(list(records.values())).all():
        raise ValueError(f"Invalid held-out predictions: {path}")
    return records


def fit_calibrators(z, y):
    def nll(x):
        return float(np.mean(np.logaddexp(0, x) - y*x))

    t = minimize_scalar(lambda log_t: nll(z*np.exp(-log_t)), bounds=(np.log(.05), np.log(20)),
                        method="bounded")
    p = minimize(lambda params: nll(params[0]*z+params[1]), x0=(1., 0.),
                 jac=lambda params: (expit(params[0]*z+params[1])-y) @ np.column_stack((z, np.ones(len(z)))) / len(z),
                 bounds=((1e-6, 100.), (-100., 100.)), method="L-BFGS-B")
    if not t.success or not p.success:
        raise ValueError("TRAIN OOF calibration optimization failed")
    candidates = np.unique(np.r_[z, 0., np.nextafter(z.max(), np.inf)])
    flag = z[None, :] >= candidates[:, None]
    tp = flag @ y
    fp = flag @ (1-y)
    fn, tn = y.sum()-tp, (1-y).sum()-fp
    f1 = tp / (2*tp+fp+fn) + tn / (2*tn+fp+fn)
    best = min(np.flatnonzero(f1 == f1.max()), key=lambda i: (abs(candidates[i]), candidates[i]))
    return dict(temperature=float(np.exp(t.x)), train_oof_n=len(y),
                nll_before=nll(z), nll_after=float(t.fun),
                platt=dict(slope=float(p.x[0]), intercept=float(p.x[1]), nll_after=float(p.fun)),
                threshold=dict(logit=float(candidates[best]), probability=float(expit(candidates[best])),
                               train_oof_macro_f1=float(f1[best])))


def train_calibration(out, train, protocol):
    fitted = {}
    for seed in protocol["seeds"]:
        oof = {}
        for fold in range(5):
            records = read_logits(out / f"cross_cv/{seed}/fold{fold}/holdout.jsonl")
            expected = {rid for rid, value in protocol["folds"].items() if value == fold}
            if records.keys() != expected or expected & oof.keys():
                raise ValueError(f"OOF overlap or omission for {seed}/{fold}")
            oof.update(records)
        fitted[str(seed)] = fit_calibrators(np.array([oof[r] for r in train]),
                                            np.array([train[r]["label"] for r in train]))
    return fitted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("cohort", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--wait-lock", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    cohort = args.cohort.resolve()
    if args.prepare_only:
        _, _, _, policy, _, _, jobs = configure(out, cohort)
        print(json.dumps(dict(event="PREPARED", jobs=len(jobs), policy_sha256=file_hash(policy))))
        return
    with (out / ".controller.lock").open("a") as lock:
        if args.wait_lock:
            print(json.dumps(dict(event="WAITING_FOR_HANDOFF", pid=os.getpid())), flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX if args.wait_lock else fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol, proof, schedule, policy, arms, train, jobs = configure(out, cohort)
        pid_path = out / "controller.pid"
        tmp = pid_path.with_suffix(".tmp")
        tmp.write_text(f"{os.getpid()}\n")
        tmp.replace(pid_path)
        log = out / "RUN_LEDGER.jsonl"
        failed = run_queue(out, log, jobs, arms, proof)
        if failed:
            emit(log, "TRAIN_QUEUE_INCOMPLETE", failed=failed)
            raise SystemExit(1)
        temperatures = train_calibration(out, train, protocol)
        write_once(out / "LOCK_BEFORE_DEV.json", dict(
            protocol_sha256=proof, schedule_sha256=file_hash(schedule), shared_gpu_policy_sha256=file_hash(policy),
            cohort_sha256=protocol["cohort_sha256"], temperature=temperatures,
            checkpoint_sha256={f"{job.arm}/{job.seed}": file_hash(job.folder / "epoch3.pt")
                               for job in jobs if job.fold == -1},
        ))
        emit(log, "TRAIN_ONLY_COMPLETE", jobs=len(jobs), dev_scoring="not started")


if __name__ == "__main__":
    main()

