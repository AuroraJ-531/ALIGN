from collections import defaultdict
from pathlib import Path
from statistics import mean, median
import sys

import torch

from run_prompt4 import OUT, SHA, csv_rows, data, get_model, locked, predict, records, write_json, write_jsonl
sys.path.insert(0,str(OUT))
from summarize import save

SOURCE=Path("experiments/paper_reviewer_audit_20261126/fixed_code_inputs.json")

def main():
    import json
    torch.set_num_threads(2)
    manifest=csv_rows(OUT/"CF_ARCHIVED_ROSTER.csv")
    items=json.loads(SOURCE.read_text(encoding="utf-8"))
    inputs={r["row_id"]:data.Candidate(**r) for r in items}
    assert len(items)==len(inputs)==len(manifest)==80
    all_rows=[]
    summaries=[]
    for k in (1,3):
        path=OUT/f"CF_T{k}_predictions.jsonl"
        if not path.exists():
            model=get_model(locked(k))
            write_jsonl(path,predict(model,inputs,{}))
            del model
            torch.cuda.empty_cache()
        values={r["row_id"]:r["probability"] for r in records(path)}
        assert values.keys()==inputs.keys()
        families=defaultdict(dict)
        for row in manifest:
            rid=row["row_id"]
            assert data.digest(inputs[rid].code)==row["code_sha256"]
            scope=(row["probe_source"],row["family"],row["code_sha256"])
            assert row["wording"] not in families[scope]
            families[scope][row["wording"]]=values[rid]
        assert len(families)==20
        rows=[]
        for (source,family,code_hash),p in sorted(families.items()):
            a,b=p["conform"],p["violate"]
            ap,bp=p["conform_paraphrase"],p["violate_paraphrase"]
            rows.append(dict(model=f"ALIGN k_T={k}",checkpoint_sha256=SHA[k],family_id=f"{source}/{family}",
                code_sha256=code_hash,p_conform=a,p_violate=b,margin=b-a,
                changed=(a>=.5)!=(b>=.5),correct_direction=b>a,
                score_changed=a!=b,
                p_conform_paraphrase=ap,p_violate_paraphrase=bp,
                paraphrase_consistent_pairs=int((a>=.5)==(ap>=.5))+int((b>=.5)==(bp>=.5))))
        summaries.append(dict(model=f"ALIGN k_T={k}",n_families=len(rows),
            changed_count=sum(r["changed"] for r in rows),
            score_changed_count=sum(r["score_changed"] for r in rows),
            correct_direction_count=sum(r["correct_direction"] for r in rows),
            correct_direction_rate=mean(r["correct_direction"] for r in rows),
            mean_margin=mean(r["margin"] for r in rows),median_margin=median(r["margin"] for r in rows),
            paraphrase_consistency=sum(r["paraphrase_consistent_pairs"] for r in rows)/(2*len(rows)),
            changed_definition="classification changed at 0.50",paraphrase_pairs=2*len(rows)))
        all_rows.extend(rows)
    save("COUNTERFACTUAL_20FAMILIES_DIRECTION.csv",all_rows)
    write_json(OUT/"COUNTERFACTUAL_SUMMARY.json",summaries)

if __name__=="__main__":
    main()
