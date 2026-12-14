"""Score locked predictions and run paired source-stratified family bootstrap."""
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.special import expit

from dataset import SEEDS, SOURCES, admitted, family, file_hash, read_csv

METRICS = ("Macro-F1", "VIOLATE F1", "CONFORM F1", "MCC", "AUROC")


def scores(labels, logits, count):
    """One row per resample; identical row weights for each paired arm."""
    positive = labels == 1
    flag = logits >= 0
    tp = count @ (positive & flag)
    fp = count @ (~positive & flag)
    fn = count @ (positive & ~flag)
    tn = count @ (~positive & ~flag)

    def div(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)

    f1_v = div(2 * tp, 2 * tp + fp + fn)
    f1_c = div(2 * tn, 2 * tn + fp + fn)
    mcc = div(tp * tn - fp * fn, np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    indices = np.argsort(logits, kind="stable")
    breaks = np.r_[0, np.flatnonzero(np.diff(logits[indices])) + 1]
    n_pos = np.add.reduceat(count[:, indices] * positive[indices], breaks, axis=1)
    n_neg = np.add.reduceat(count[:, indices] * ~positive[indices], breaks, axis=1)
    denom = (tp + fn) * (tn + fp)
    auc = div((n_pos * (np.cumsum(n_neg, axis=1) - n_neg * .5)).sum(axis=1), denom)
    auc[denom == 0] = np.nan
    return np.column_stack(((f1_v + f1_c) * .5, f1_v, f1_c, mcc, auc))


def bootstrap_counts(rows, rng, reps):
    strata = defaultdict(set)
    keys = [family(row) for row in rows]
    for source, group in keys:
        strata[source].add(group)
    per_family = {}
    for source, names in strata.items():
        ordered = sorted(names)
        count = rng.multinomial(len(ordered), [1 / len(ordered)] * len(ordered), size=reps)
        for col, group in enumerate(ordered):
            per_family[source, group] = count[:, col]
    return np.column_stack([per_family[key] for key in keys]).astype(float)


def calibration(labels, z):
    p = expit(z)
    bins = np.minimum((10 * p).astype(int), 9)
    error = sum((bins == b).mean() * abs(p[bins == b].mean() - labels[bins == b].mean())
                for b in set(bins))
    return dict(nll=float(np.mean(np.logaddexp(0, z) - labels * z)),
                brier=float(np.mean((p - labels) ** 2)), ece_10=float(error))


def save(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def holm(results):
    ranked = sorted((r for r in results if r["p_value"] is not None), key=lambda r: r["p_value"])
    running = 0
    for i, row in enumerate(ranked):
        running = max(running, (len(ranked) - i) * row["p_value"])
        row["p_holm"] = min(running, 1.)


def main(out, cohort, *, allow_dev_labels=False):
    if not allow_dev_labels:
        raise PermissionError("DEV scoring requires explicit authorization separate from TRAIN execution")
    protocol_path = out / "protocol.json"
    lock = json.loads((out / "LOCK_BEFORE_DEV.json").read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if lock["protocol_sha256"] != file_hash(protocol_path) or lock["cohort_sha256"] != file_hash(cohort):
        raise ValueError("Frozen scoring protocol or cohort has changed")
    schedule_path = out / "SCHEDULE_V2_TRAIN_ONLY.json"
    if file_hash(schedule_path) != lock["schedule_sha256"]:
        raise ValueError("Frozen scheduling extension differs")
    schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    if (schedule["base_protocol_sha256"] != lock["protocol_sha256"] or
            schedule["scorer_sha256"] != file_hash(Path(__file__))):
        raise ValueError("Scheduler or scoring source differs from the pre-DEV lock")
    protocol["arms"].update(schedule["additional_arms"])
    protocol["parents"].update(schedule["additional_parents"])
    calibration_arms = schedule["calibration"]
    full = {(arm, seed): out / f"dev_blind/{arm}/{seed}.jsonl" for arm in protocol["arms"] for seed in SEEDS}
    roster = {r["row_id"]: r["source"] for r in read_csv(cohort) if r["development_323"] == "1"}
    common = {r["row_id"] for r in read_csv(cohort) if r["common_262"] == "1"}
    if len(roster) != 323 or len(common) != 262 or not common <= roster.keys():
        raise ValueError("Different frozen cohort membership")
    predictions = {}
    for key, file in full.items():
        with file.open(encoding="utf-8") as stream:
            raw = [json.loads(line) for line in stream if line.strip()]
        records = {r["row_id"]: r for r in raw}
        if len(raw) != 323 or records.keys() != roster.keys():
            raise ValueError(f"Missing or duplicate blind predictions: {file}")
        if not all(np.isfinite(r[field]) for r in raw
                   for field in ("logit", "global_logit", "local_logit")):
            raise ValueError(f"Nonfinite blind predictions: {file}")
        predictions[key] = records
    # DEV labels are opened only after every blind prediction has been validated.
    dev = admitted("DEVELOPMENT", with_labels=True)
    if {rid: row["source"] for rid, row in dev.items()} != roster:
        raise ValueError("Evaluation cohort does not match the manifest")
    arms = list(protocol["arms"]) + calibration_arms
    report_seeds, summary, bootstrap, diag = [], [], [], []
    rng = np.random.default_rng(protocol["bootstrap"]["root_seed"])
    reps = protocol["bootstrap"]["reps"]
    for name, cohort_ids in (("Common-262", common), ("Dev-323", set(dev))):
        for source in ("ALL", *SOURCES):
            ids = [rid for rid, row in dev.items() if rid in cohort_ids and
                   (source == "ALL" or row["source"] == source)]
            rows = [dev[rid] for rid in ids]
            y = np.asarray([row["label"] for row in rows], dtype=int)
            baseline_weight = np.ones((1, len(ids)))
            draws = bootstrap_counts(rows, rng, reps)
            obs, boot = {}, {}
            strata = dict(cohort=name, source=source, n=len(ids), families=len({family(row) for row in rows}),
                          violate=int(y.sum()), conform=int(len(y) - y.sum()))
            for arm in arms:
                fitted = []
                replicas = []
                for seed in SEEDS:
                    underlying = protocol["parents"][arm] if arm in calibration_arms else arm
                    preds = [predictions[underlying, seed][rid] for rid in ids]
                    raw = np.array([p["logit"] for p in preds], dtype=float)
                    fit = lock["temperature"][str(seed)]
                    temperature = fit["temperature"] if arm == "temperature" else 1.
                    slope = fit["platt"]["slope"] if arm == "platt" else 1.
                    intercept = fit["platt"]["intercept"] if arm == "platt" else 0.
                    threshold = fit["threshold"]["logit"] if arm == "threshold" else 0.
                    prob_logit = slope * raw / temperature + intercept
                    z = prob_logit - threshold
                    m = scores(y, z, baseline_weight)[0]
                    report_seeds.append(dict(**strata, arm=arm, seed=seed, **dict(zip(METRICS, m))))
                    fitted.append(m)
                    replicas.append(scores(y, z, draws))
                    diag.append(dict(**strata, arm=arm, seed=seed,
                        false_positive=int(((z >= 0) & (y == 0)).sum()),
                        false_negative=int(((z < 0) & (y == 1)).sum()),
                        flag_rate=float(np.mean(z >= 0)),
                        global_logit_mean=float(np.mean([p["global_logit"] for p in preds])),
                        local_logit_mean=float(np.mean([p["local_logit"] for p in preds])),
                        candidate_edges=float(np.mean([p["edge_count"] for p in preds])),
                        valid_verifier_edges=int(sum(p["verifier_valid"] for p in preds)),
                        temperature=temperature, platt_slope=slope, platt_intercept=intercept,
                        decision_logit_threshold=threshold,
                        decision_probability_threshold=float(expit(threshold)),
                        **calibration(y, prob_logit)))
                obs[arm] = np.mean(fitted, axis=0)
                boot[arm] = np.mean(replicas, axis=0)
                for m, mu, sigma in zip(METRICS, obs[arm], np.std(fitted, ddof=1, axis=0)):
                    summary.append(dict(**strata, arm=arm, metric=m, seeds=len(SEEDS),
                                        mean=mu, std=sigma, formatted=f"{mu:.4f} +/- {sigma:.4f}"))
            for arm, parent in protocol["parents"].items():
                bootstrap_delta = boot[arm] - boot[parent]
                for i, metric in enumerate(METRICS):
                    delta = float(obs[arm][i] - obs[parent][i])
                    estimate = bootstrap_delta[:, i]
                    estimate = estimate[np.isfinite(estimate)]
                    if len(estimate):
                        lo, hi = map(float, np.quantile(estimate, [.025, .975]))
                        p = (1 + np.count_nonzero(np.abs(estimate - delta) >= abs(delta))) / (len(estimate) + 1)
                    else:
                        lo = hi = p = None
                    bootstrap.append(dict(**strata, arm=arm, reference=parent, metric=metric,
                        delta=delta, ci_low=lo, ci_high=hi, valid_reps=len(estimate), p_value=p, p_holm=None))
    holm(bootstrap)
    save(out / "METRICS_BY_SEED.csv", report_seeds)
    save(out / "METRICS_MEAN_STD.csv", summary)
    save(out / "SOURCE_DIAGNOSTICS.csv", diag)
    save(out / "PAIRED_FAMILY_BOOTSTRAP.csv", bootstrap)
    print(json.dumps(dict(event="DEV_REPORTS_READY", subsets=8, seeds=list(SEEDS), arms=arms)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--allow-dev-labels", action="store_true")
    args = parser.parse_args()
    main(args.out, args.cohort, allow_dev_labels=args.allow_dev_labels)

