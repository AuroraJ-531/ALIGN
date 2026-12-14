"""Frozen roster and prediction-visible input loader for the ALIGN experiments."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import re

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

SEEDS = (20261020, 20261021, 20261022)
FOLD_SEED = 20261201
SOURCES = ("SWE", "CoCo", "CodeContests")
TRAIN_COUNTS = dict(zip(SOURCES, (580, 544, 38)))
DEV_COUNTS = dict(zip(SOURCES, (202, 105, 16)))
ROW_ID = re.compile(r'"row_id"\s*:\s*"((?:[^"\\]|\\.)*)"')
FORMAL = Path("experiments/reqalign_edgemil_constraint_full")
MANIFEST = FORMAL / "DATASET_MANIFEST.csv"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def admitted(split, with_labels=False):
    expected = {"TRAIN": TRAIN_COUNTS, "DEVELOPMENT": DEV_COUNTS}[split]
    rows = {}
    with MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != split or row["status"] != "ADMITTED":
                continue
            rid = row["row_id"]
            if rid in rows:
                raise ValueError(f"Duplicate frozen ID {rid}")
            rows[rid] = {k: row[k] for k in (
                "source", "family", "provenance", "code_sha256", "requirement_sha256")}
            if with_labels:
                rows[rid]["label"] = int(row["label"])
                if rows[rid]["label"] not in (0, 1):
                    raise ValueError(f"Non-binary target {rid}")
    if Counter(row["source"] for row in rows.values()) != expected:
        raise ValueError(f"Unexpected frozen {split} source counts")
    return rows


def json_records(stream, ids):
    for line in stream:
        match = ROW_ID.search(line)
        if match and match[1] in ids:
            yield json.loads(line)


def visible_inputs(rows, data):
    by_path = defaultdict(dict)
    for rid, row in rows.items():
        folder = Path("experiments") / Path(row["provenance"]).parent
        if row["source"] == "SWE":
            path = folder / "data/coco_prediction_inputs.jsonl"
        elif row["source"] == "CoCo":
            path = folder / "coco_prediction_inputs.jsonl"
        else:
            path = folder / "phase14c_prediction_inputs.jsonl"
        by_path[path][rid] = row
    result = {}
    for path, wanted in by_path.items():
        with path.open(encoding="utf-8-sig") as stream:
            for record in json_records(stream, wanted):
                rid = record["row_id"]
                code, req = record["candidate_code"], record["requirement"]
                row = wanted[rid]
                if rid in result or (data.digest(code), data.digest(req)) != (
                    row["code_sha256"], row["requirement_sha256"]
                ):
                    raise ValueError(f"Different or nonunique frozen input: {rid}")
                result[rid] = data.Candidate(rid, req, code)
    if result.keys() != rows.keys():
        raise ValueError(f"Missing frozen inputs: {sorted(rows.keys() - result.keys())[:5]}")
    return result


def history_for(ids, data):
    """Project the archived label-free graph cache onto the allowed rows."""
    result = {}
    with gzip.open(data.HISTORICAL_VISIBLE, "rt", encoding="utf-8") as stream:
        for row in json_records(stream, ids):
            rid = row.pop("row_id")
            row["fingerprints"] = tuple(row["fingerprints"]) if row["fingerprints"] else None
            row["matches"] = {(a, b): v for a, b, v in row["matches"]}
            if row["archived_atoms"]:
                row["archived_atoms"] = [data.RequirementAtom(**v) for v in row["archived_atoms"]]
            phase = row.get("phase5")
            if phase:
                phase["atoms"] = set(phase["atoms"])
                phase["spans"] = [data.CodeSpan(**v) for v in phase["spans"]]
                phase["candidates"] = {
                    a: {int(j): v for j, v in spans.items()}
                    for a, spans in phase["candidates"].items()
                }
            result[rid] = row
    return result


def family(row):
    return (row["source"], row["family"])


def train_folds(rows):
    # Union exact code or requirement duplicates, including across sources, in a
    # single fold with their original families. Stratify by source and label.
    ids = list(rows)
    parents = {rid: rid for rid in ids}
    identities = {}

    def root(rid):
        while rid != parents[rid]:
            parents[rid] = parents[parents[rid]]
            rid = parents[rid]
        return rid

    for rid, row in rows.items():
        for key in (("family", family(row)), ("code", row["code_sha256"]),
                    ("requirement", row["requirement_sha256"])):
            other = identities.setdefault(key, rid)
            parents[root(rid)] = root(other)
    groups = [root(rid) for rid in ids]
    strata = [f"{row['source']}:{row['label']}" for row in rows.values()]
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=FOLD_SEED)
    folds = {}
    for fold, (fit, hold) in enumerate(splitter.split(np.zeros(len(ids)), strata, groups)):
        if set(groups[i] for i in fit) & set(groups[i] for i in hold):
            raise ValueError("Group split overlaps")
        for indices in (fit, hold):
            if {strata[i] for i in indices} != set(strata):
                raise ValueError(f"Fold {fold} lacks a source-label stratum")
        folds.update({ids[i]: fold for i in hold})
    if folds.keys() != rows.keys():
        raise ValueError("Fold roster does not cover TRAIN")
    return folds


def check_partitions(train, dev):
    for key in (family, lambda r: (r["code_sha256"], r["requirement_sha256"])):
        if {key(r) for r in train.values()} & {key(r) for r in dev.values()}:
            raise ValueError("Frozen partitions overlap in a family or complete visible input")
    return {
        field: len({r[field] for r in train.values()} & {r[field] for r in dev.values()})
        for field in ("code_sha256", "requirement_sha256")
    }


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

