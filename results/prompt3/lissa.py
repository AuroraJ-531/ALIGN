import json
import os
import sys
import time
from pathlib import Path

os.environ.update(VLLM_NO_USAGE_STATS="1",DO_NOT_TRACK="1",VLLM_WORKER_MULTIPROC_METHOD="spawn")

OUT = Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"prompt2"))
from shared import admitted, file_hash, records, write_json
from features import graphed
from heads import optimal_threshold
import numpy as np
import runpy

MODEL_PATH = Path(os.environ.get("LISSA_MODEL_DIR", "models/qwen/Qwen3-4B"))
ARCHIVE = Path("experiments/phase6t_full_framework_final_v1/run_llm_baselines.py")


def prior_rows(split, tokenizer, original):
    for rid,candidate,g in graphed(split,5):
        row = dict(requirement_text=candidate.requirement,program_source=candidate.code,
                   code_nodes=[dict(code_node_id=f"s{i:07}",text=s.text) for i,s in enumerate(g["spans"])],
                   candidate_edges=[dict(code_node_id=f"s{e['span']:07}",retrieval_rank=e["rank"],
                                         edge_id=f"e{i:07}") for i,e in enumerate(g["edges"])])
        text = original["prompt"](row,"LISSA_ADAPTED")
        ids = tokenizer.apply_chat_template([dict(role="system",content=original["SYSTEM"]),
             dict(role="user",content=text)],tokenize=True,return_dict=False,add_generation_prompt=True,
             enable_thinking=False)
        yield rid,ids


def resume(path):
    if not path.exists():
        return set()
    done = set()
    with path.open("rb+") as f:
        while line := f.readline():
            if not line.endswith(b"\n"):
                f.truncate(f.tell()-len(line))
                break
            row = json.loads(line)
            assert row["row_id"] not in done
            done.add(row["row_id"])
    return done


def main():
    import subprocess
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    original = runpy.run_path(str(ARCHIVE))
    limit = original["MAX_OUTPUT"]["LISSA_ADAPTED"]
    tok = AutoTokenizer.from_pretrained(MODEL_PATH,local_files_only=True)
    free,total = map(int,subprocess.check_output(["nvidia-smi","-i",os.environ["CUDA_VISIBLE_DEVICES"],
                                          "--query-gpu=memory.free,memory.total","--format=csv,noheader,nounits"],
                                          text=True).strip().split(","))
    llm = LLM(model=str(MODEL_PATH),dtype="bfloat16",max_model_len=8192,max_num_seqs=8,
              max_num_batched_tokens=8192,gpu_memory_utilization=min(.47,(free-768)/total),enforce_eager=True,
              seed=20261020)
    params = SamplingParams(temperature=0,max_tokens=limit,
                            structured_outputs=StructuredOutputsParams(json_object=True))
    write_json(OUT/"LISSA_PROVENANCE.json",dict(snapshot=str(MODEL_PATH),
        snapshot_sha256={p.name:file_hash(p) for p in sorted(MODEL_PATH.glob("*"))
                         if p.suffix in (".json",".safetensors")},archive_sha256=file_hash(ARCHIVE),
        context_tokens=8192,completion_tokens=limit,temperature=0))
    for split in ("train","dev","test"):
        path=OUT/f"LISSA_ADAPTED_{split}.jsonl"
        done=resume(path)
        pending=[(rid,ids) for rid,ids in prior_rows(split,tok,original) if rid not in done]
        with path.open("a",encoding="utf-8",buffering=1) as stream:
            for i in range(0,len(pending),8):
                batch = pending[i:i+8]
                eligible = [(rid,ids) for rid,ids in batch if len(ids)+limit<=8192]
                generated = {}
                if eligible:
                    for attempt in (1,2):
                        try:
                            outs = llm.generate([{"prompt_token_ids":ids} for _,ids in eligible],params,use_tqdm=False)
                            generated = {rid:r.outputs[0].text for (rid,_),r in zip(eligible,outs,strict=True)}
                            break
                        except RuntimeError:
                            if attempt==1:
                                time.sleep(2)
                            else:
                                raise
                for rid,ids in batch:
                    success = rid in generated
                    result=dict(status="SUCCESS" if success else "FAILED",content=generated.get(rid,""))
                    decision,score,status=original["parsed"](result)
                    if not success:
                        status="COVERAGE_FAILURE"
                    stream.write(json.dumps(dict(row_id=rid,probability=score,decision=decision,status=status,
                                                 raw=result["content"],input_tokens=len(ids)))+"\n")
                if i%64==0:
                    print(split,len(done)+i+len(batch),flush=True)
        if split=="train":
            labels=admitted("TRAIN",with_labels=True)
            items=records(path)
            assert len(items)==len(labels) and {r["row_id"] for r in items}==labels.keys()
            p=np.array([r["probability"] for r in items])
            y=np.array([labels[r["row_id"]]["label"] for r in items])
            # The fixed zero-shot rule has no fitted folds. Every TRAIN score is out-of-fit.
            threshold=optimal_threshold(y,p-.5)+.5
            write_json(OUT/"LISSA_ADAPTED_calibration.json",dict(threshold_probability=threshold,train_n=len(y),
                calibration="TRAIN out-of-fit threshold for a deterministic zero-shot scorer"))

if __name__=="__main__":
    main()
