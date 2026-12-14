import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path

E = Path("experiments")
P1 = E / "align_rebuttal_20261207"
P2 = Path(__file__).resolve().parent
ARCHIVE = E / "align_train_only_20261201"
FORMAL = E / "reqalign_edgemil_constraint_full"
JUDGE = E / "formal_rq_baseline_20261114"
RQ3 = E / "formal_complete_20261114/rq3_rq4_completion"
CODER = os.environ.get("QWEN_CODER_MODEL", "Qwen/Qwen2.5-Coder-7B-Instruct")
QWEN3 = Path("models/qwen/Qwen3-8B").resolve()
FROZEN_TEST = "0175fce7f226b15850cdd537382ca602104dbe7fb20da56a45b03457fb955137"
SEEDS = (20261020, 20261021, 20261022)

sys.path.insert(0, str(P2.parents[1] / "align_core"))
from dataset import admitted, file_hash, history_for, visible_inputs

def contents(path):
    return json.loads(path.read_text(encoding="utf-8"))

def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]

def write_json(path, value):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)

def write_jsonl(path, rows):
    tmp = path.with_suffix(path.suffix+".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
    tmp.replace(path)

def read_blind(split):
    return {r["row_id"]: r for r in records(P2 / f"inputs_{split}.jsonl")}

def visible(split, cls):
    return {rid:cls(rid,r["requirement"],r["code"]) for rid,r in read_blind(split).items()}

def text_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()

def frozen_test_path():
    path = P1 / "TEST_MANIFEST.csv"
    if file_hash(path) != FROZEN_TEST:
        raise ValueError("Frozen test manifest digest differs")
    return path

def stage_test():
    # This staging boundary projects only source locators and expected hashes.
    # The archived verdict and label provenance are never used as input fields.
    import zipfile
    import pyarrow.parquet as pq

    path = frozen_test_path()
    fields = ("row_id","source","source_locator","code_sha256","requirement_sha256")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        indices = [header.index(k) for k in fields]
        roster = [dict(zip(fields,(r[i] for i in indices))) for r in reader]
    assert len(roster) == len({r["row_id"] for r in roster}) == 200
    audit = contents(P1/"TEST_LEAKAGE_AUDIT.json")
    assert audit["status"]=="PASS" and audit["test_manifest_sha256"]==FROZEN_TEST
    assert all(n==0 for n in audit["train_dev_overlap_count"].values())
    for raw,digest in audit["raw_inputs"].items():
        assert file_hash(Path(raw)) == digest
    coco = {str(r["unique_id"]):r for r in contents(P1/"CoCoClaNeL_total.json")}
    with zipfile.ZipFile(E/"phase10_public_conformance_v1/raw/SpecineDatasets.zip") as z:
        cc = {str(r["problem_id"]):r for r in map(json.loads,z.open("code_contests.jsonl"))}
    valid = {r["name"]:r for r in pq.read_table(P1/"code_contests_valid.parquet",
             columns=["name","description","solutions","incorrect_solutions"]).to_pylist()}
    for r in sorted(roster, key=lambda r: text_hash(r["row_id"])):
        locator = r["source_locator"]
        if r["source"] == "CoCo":
            raw = coco[locator]
            req,code = raw["description"],raw["generated_code"]
        else:
            task,pool,num = locator.rsplit(":",2)
            raw = valid[task.removeprefix("official-validation:")] if task.startswith("official-validation:") else cc[task]
            code = raw[pool]["solution"][int(num)]
            req = re.split(r"(?im)^\s*(examples?\s*|-----Examples-----)\s*$",raw["description"])[0].strip()
        assert (text_hash(code),text_hash(req)) == (r["code_sha256"],r["requirement_sha256"])
        yield dict(row_id=r["row_id"],requirement=req,code=code)

def stage():
    import fit
    data,_,_ = fit.archive()
    for filename, split in (("train","TRAIN"),("dev","DEVELOPMENT")):
        path = P2/f"inputs_{filename}.jsonl"
        if not path.exists():
            rows = visible_inputs(admitted(split),data)
            write_jsonl(path,(dict(row_id=rid,requirement=x.requirement,code=x.code) for rid,x in rows.items()))
    if not (P2/"inputs_test.jsonl").exists():
        write_jsonl(P2/"inputs_test.jsonl",stage_test())

if __name__ == "__main__":
    stage()
