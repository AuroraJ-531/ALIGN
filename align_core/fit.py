"""Fit one fixed-epoch ALIGN arm, with optional held-out TRAIN predictions."""
import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import random
import sys
import time

import torch
import yaml
from torch.nn import functional as F

from dataset import FORMAL, MANIFEST, SEEDS, admitted, family, file_hash, history_for, train_folds, visible_inputs

SNAPSHOT = Path("models/snapshots/2b92f36e2782341a50551759fdba0dd15e821f99")
Q0 = FORMAL / "formal/fair_recovery_20261113_090226/fit.sqlite3"
Q0_HASH = "db59806556313ee25d05d3e8f7bb422da9ed703235b7f21080adea3de0325728"
BASE = dict(top_k=5, compact_evidence=False, rank_gate=False, beta=0.0, margin=None, cross=False)


def archive():
    os.environ.update(
        REQALIGN_P2_CACHE=str(Q0.resolve()), REQALIGN_P2_IMMUTABLE="1",
        REQALIGN_FORMAL_BOUNDED="1", REQALIGN_CODET5_PATH=str(SNAPSHOT.resolve()),
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
    )
    import data
    import run
    from align_model import ALIGN
    return data, run, ALIGN


def settings(config):
    model = yaml.safe_load((Path(__file__).with_name("MODEL_CONFIG.yaml")).read_text())
    model.update({k: config[k] for k in ("top_k", "compact_evidence", "rank_gate", "cross")})
    model.update(arm="full", llm_k=1)
    options = yaml.safe_load((Path(__file__).with_name("TRAINING_CONFIG.yaml")).read_text())
    if options["epochs"] != 3 or options["batch_families"] != 1 or options["threshold"] != .5:
        raise ValueError("Expected archival optimization settings")
    return model, options


def source_weights(rows, fit_ids, beta):
    counts = Counter(rows[rid]["source"] for rid in fit_ids)
    family_counts = Counter(source for source, _ in {family(rows[rid]) for rid in fit_ids})
    weights = {s: (len(fit_ids) / n) ** beta for s, n in counts.items()}
    center = sum(family_counts[s] * w for s, w in weights.items()) / sum(family_counts.values())
    return {s: w / center for s, w in weights.items()}


def rank_loss(pos, neg, margin):
    if margin is None:
        return F.softplus(neg.mean() - pos.mean())
    return F.relu(margin - (pos[:, None] - neg[None, :])).mean()


def write_json(path, value):
    pending = path.with_suffix(path.suffix + ".partial")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def write_rows(path, rows):
    pending = path.with_suffix(path.suffix + ".partial")
    with pending.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    pending.replace(path)


@torch.inference_mode()
def predict(model, inputs, history, ids):
    model.eval()
    for rid in ids:
        out = model(inputs[rid], history.get(rid))
        z = out["program_logit"].item()
        local = (F.softplus(model.mil.evidence_scale) * out["program_evidence_logit"]).item()
        yield dict(row_id=rid, logit=z, global_logit=z - local, local_logit=local,
                   edge_count=len(out["graph"]["edges"]),
                   verifier_valid=int(out["evidence_valid"].sum()))


def smoke(split_rows, folds, data, run, cls, device):
    import importlib.metadata as meta
    from align_model import CompactEvidence, mix_prior
    from model import EvidenceFusion
    rows = visible_inputs(split_rows, data)
    histories = history_for(rows, data)
    labels = defaultdict(Counter)
    for rid, row in split_rows.items():
        labels[folds[rid]][row["source"] + ":" + str(row["label"])] += 1
    active = 0
    for rid, candidate in rows.items():
        g = data.graph(candidate, histories.get(rid, {}), 5)
        from verifier import verify_graph
        active += sum(result.evidence_valid for result in verify_graph(candidate, g).values())
    out = dict(train=len(rows), holdouts=labels,
               histories=len(histories), valid_static_edges_top5=active,
               packages={key: meta.version(key) for key in ("torch", "transformers", "peft", "scikit-learn")})
    print(json.dumps(out), flush=True)
    torch.manual_seed(SEEDS[0])
    fused = EvidenceFusion(4)
    compact = CompactEvidence(fused)
    q, ev = torch.randn(2, 4), torch.zeros(2, 7)
    ev[0, 2], ev[1, 0], ev[1, 3] = 1, 1, 1
    valid = torch.tensor([False, True])
    torch.testing.assert_close(fused(q, ev, valid, 1., True), compact(q, ev, valid, 1., True))
    torch.testing.assert_close(mix_prior(q[:1], ev[:1, :4], torch.ones(1)), (q[:1] + ev[:1, :4]) * .5)
    sample = min((rid for rid in rows if split_rows[rid]["source"] == "CodeContests"
                  and data.graph(rows[rid], histories.get(rid, {}), 2)["edges"]),
                 key=lambda rid: len(rows[rid].code))
    config, tr = settings(BASE | dict(top_k=2, compact_evidence=True, rank_gate=True, cross=True))
    model = cls(config).to(device).train()
    result = model(rows[sample], histories.get(sample))
    target = split_rows[sample]["label"]
    value = run.loss(result, target, run.atomic_target(result, None), tr["lambda_atomic"],
                     tr["lambda_consistency"])
    value += rank_loss(result["program_logit"], result["program_logit"].detach(), .3)
    value.backward()
    grads = [p.grad for p in model.pair_project.parameters()]
    assert any(g is not None and torch.isfinite(g).all() and g.abs().max() > 0 for g in grads)
    assert any(p.grad is not None and p.grad.abs().max() > 0 for n, p in model.encoder.named_parameters()
               if "lora_" in n)
    assert 0 < result["graph"]["edges"][0]["rank"] <= 2
    print(json.dumps(dict(smoke="PASS", row_id=sample, loss=float(value.detach()),
                          candidates=len(result["graph"]["edges"]), device=str(device))), flush=True)
    return out


def fit(args, rows, folds, data, run, cls, device):
    cfg, train = settings(args.arm)
    fit_ids = [rid for rid in rows if folds[rid] != args.fold]
    hold_ids = [rid for rid in rows if folds[rid] == args.fold]
    # Fold -1 means full TRAIN fitting. No other partition is loaded here.
    inputs = visible_inputs(rows, data)
    history = history_for(rows, data)
    grouped = defaultdict(list)
    for rid in fit_ids:
        grouped[family(rows[rid])].append(rid)
    groups = list(grouped.values())
    weights = source_weights(rows, fit_ids, args.arm["beta"])
    census = Counter((rows[rid]["source"], rows[rid]["label"]) for rid in fit_ids)
    spec = dict(arm=args.arm, model=cfg, train=train, seed=args.seed, holdout_fold=args.fold,
                train_n=len(fit_ids), held_n=len(hold_ids), family_n=len(groups),
                source_class_counts={f"{source}:{label}": n for (source, label), n in census.items()},
                source_bce_weights=weights, manifest_sha256=file_hash(MANIFEST),
                q0_sha256=Q0_HASH, protocol_sha256=args.protocol_hash)
    args.out.mkdir(parents=True, exist_ok=True)
    spec_path = args.out / "spec.json"
    if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
        raise ValueError("Existing run uses a different protocol")
    write_json(spec_path, spec)
    write_json(args.out / "train_ids.json", fit_ids)
    write_json(args.out / "holdout_ids.json", hold_ids)
    print(json.dumps(dict(event="FIT_START", time=time.time(), **spec)), flush=True)
    start = time.perf_counter()

    model = cls(cfg).to(device)
    reviewed = run.offline_atoms({rid: inputs[rid] for rid in fit_ids})
    trainable = run.params(model)
    lora = [p for n, p in trainable.items() if "lora_" in n]
    heads = [p for n, p in trainable.items() if "lora_" not in n]
    optimizer = torch.optim.AdamW([dict(params=lora, lr=train["encoder_lr"]),
                                   dict(params=heads, lr=train["head_lr"])],
                                  weight_decay=train["weight_decay"])
    from transformers import get_cosine_schedule_with_warmup
    steps = len(groups) * train["epochs"]
    schedule = get_cosine_schedule_with_warmup(optimizer, int(.1 * steps), steps)
    from model import RelationTeacher
    teacher = RelationTeacher(train["teacher_eta"])

    state_path = args.out / "last.pt"
    first = 0
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["spec"] != spec:
            raise ValueError("Checkpoint configuration differs")
        run.restore(model, state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        teacher.state = state["teacher"]
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        first = state["epoch"]

    for epoch in range(first, train["epochs"]):
        model.train()
        order = list(groups)
        random.Random(args.seed + epoch).shuffle(order)
        for n, members in enumerate(order, 1):
            opt_source = rows[members[0]]["source"]
            weight = weights[opt_source]
            optimizer.zero_grad(set_to_none=True)
            by_label = ([], [])
            supervision = []
            for rid in members:
                out = model(inputs[rid], history.get(rid), teacher.state.get(rid))
                y = rows[rid]["label"]
                logit = out["program_logit"].reshape(())
                by_label[y].append(logit)
                value = run.loss(out, y, run.atomic_target(out, reviewed.get(rid)),
                                 train["lambda_atomic"], train["lambda_consistency"])
                if weight != 1.0:
                    value = value + (weight - 1) * F.binary_cross_entropy_with_logits(
                        logit, logit.new_tensor(y))
                supervision.append(value)
            objective = torch.stack(supervision).mean()
            if all(by_label):
                objective = objective + train["lambda_pair"] * rank_loss(
                    torch.stack(by_label[1]), torch.stack(by_label[0]), args.arm["margin"])
            if not torch.isfinite(objective):
                raise ValueError(f"Nonfinite training objective at epoch {epoch + 1}, family {n}")
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train["clip"])
            optimizer.step()
            schedule.step()
            if n % 50 == 0 or n == len(order):
                print(json.dumps(dict(event="FIT_STEP", epoch=epoch + 1, done=n,
                                      families=len(order), loss=float(objective.detach()))), flush=True)
        model.eval()
        with torch.no_grad():
            changes = [teacher.update(rid, model(inputs[rid], history.get(rid), teacher.state.get(rid)))
                       for rid in fit_ids]
        write_json(args.out / f"teacher_epoch_{epoch + 1}.json", changes)
        run.save(state_path, dict(spec=spec, epoch=epoch + 1, teacher=teacher.state,
                                  weights={n: p.detach().cpu() for n, p in trainable.items()},
                                  optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                                  cpu_rng=torch.get_rng_state(),
                                  cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None))
    run.save(args.out / "epoch3.pt", dict(spec=spec, weights={n: p.detach().cpu() for n, p in trainable.items()}))
    if hold_ids:
        write_rows(args.out / "holdout.jsonl", predict(model, inputs, history, hold_ids))
    report = dict(event="FIT_DONE", time=time.time(), elapsed_s=time.perf_counter() - start,
                  device=str(device), peak_memory_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None)
    write_json(args.out / "done.json", report)
    print(json.dumps(report), flush=True)


def infer(args, data, run, cls, device):
    # Phase boundary: a frozen lock must exist before visiting DEV inputs.
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    if file_hash(args.checkpoint) not in lock["checkpoint_sha256"].values():
        raise ValueError("Checkpoint is not in the preregistered scoring lock")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ck["spec"]["holdout_fold"] != -1 or ck["spec"]["protocol_sha256"] != lock["protocol_sha256"]:
        raise ValueError("Expected a locked full-TRAIN checkpoint")
    dev = admitted("DEVELOPMENT", with_labels=False)
    inputs = visible_inputs(dev, data)
    history = history_for(dev, data)
    model = cls(ck["spec"]["model"]).to(device)
    run.restore(model, ck["weights"])
    write_rows(args.out, predict(model, inputs, history, dev))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("fit", "infer", "smoke"))
    parser.add_argument("--arm", type=json.loads, default=BASE)
    parser.add_argument("--fold", type=int, choices=(-1, 0, 1, 2, 3, 4), default=-1)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--protocol-hash")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--lock", type=Path)
    args = parser.parse_args()
    if set(args.arm) != set(BASE):
        parser.error("The arm must specify exactly the registered parameters")
    if file_hash(Q0) != Q0_HASH:
        raise ValueError("Frozen Q0 version differs")
    data, run, cls = archive()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if args.device == "cpu":
        torch.backends.mkldnn.enabled = False
    device = torch.device(args.device)
    if args.command == "infer":
        infer(args, data, run, cls, device)
        return
    rows = admitted("TRAIN", with_labels=True)
    folds = train_folds(rows)
    if args.command == "smoke":
        report = smoke(rows, folds, data, run, cls, device)
        if args.out:
            write_json(args.out, report)
    else:
        fit(args, rows, folds, data, run, cls, device)


if __name__ == "__main__":
    main()

