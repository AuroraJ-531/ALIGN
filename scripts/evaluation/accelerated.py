"""Greedy batched execution of the unchanged Qwen3 Judge and teacher prompts."""
import os
import runpy
import subprocess
import sys
import time

os.environ["VLLM_NO_USAGE_STATS"] = "1"
os.environ["DO_NOT_TRACK"] = "1"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

from gpu_qwen import judge, teacher,teacher_tokens
from shared import CODER,JUDGE,P2,QWEN3,read_blind,records

def main(arm):
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    model = CODER if arm=="coder" else QWEN3
    tok = AutoTokenizer.from_pretrained(model,local_files_only=True)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    free,total = map(int,subprocess.check_output(
        ["nvidia-smi","-i",gpu,"--query-gpu=memory.free,memory.total","--format=csv,noheader,nounits"],
        text=True).strip().split(","))
    cap = 32768 if arm=="coder" else 4096
    if arm=="qwen3":
        pilot = runpy.run_path(str(JUDGE/"pilot.py"))
        codejudge = runpy.run_path(str(JUDGE/"codejudge_pilot/run_codejudge.py"))
        lengths = []
        for row in read_blind("test").values():
            req,code = row["requirement"],row["code"]
            for method in pilot["PROMPTS"]:
                n = pilot["encode"](tok,method,(req,code)).input_ids.shape[1]
                lengths.append(n+pilot["LIMIT"][method])
            messages = codejudge["render"](codejudge["TEMPLATES"]["compare_prompt"][2],{"PROBLEM":req,"CODE1":code})
            n = len(tok.apply_chat_template(messages,tokenize=True,return_dict=False,continue_final_message=True,
                                            enable_thinking=False))
            lengths.append(n+2000)
        cap = max(cap,((max(lengths)+1023)//1024)*1024)
    if arm in ("qwen3","teacher") and not (P2/"teacher.done").exists():
        jobs = records(P2/"teacher_test_jobs.jsonl")
        longest = max(map(len,teacher_tokens(tok,jobs)))+177
        cap = max(cap,((longest+1023)//1024)*1024)
    engine = LLM(model=str(model),dtype="bfloat16",max_model_len=cap,max_num_seqs=32,
                 max_num_batched_tokens=8192,enforce_eager=True,trust_remote_code=False,
                 gpu_memory_utilization=min(.9,(free-768)/total),seed=0)
    started = P2/f"{arm}_accelerator_started"
    if arm=="coder" and not started.exists():
        retained = P2/"hf_initial"
        retained.mkdir(exist_ok=True)
        for previous in P2.glob("coder_*.jsonl"):
            if previous.name in ("coder_Direct_dev.jsonl","coder_CoT_dev.jsonl",
                                  "coder_Direct_test.jsonl","coder_CoT_test.jsonl"):
                previous.replace(retained/previous.name)
    started.touch()
    print("vLLM backend",arm,"max sequence tokens",cap,flush=True)

    def complete(batch,limit):
        eligible = [(i,p) for i,p in enumerate(batch) if len(p)+limit<=cap]
        results = [dict(status="COVERAGE_FAILURE",backend="vLLM",input_tokens=len(ids),seconds=0.) for ids in batch]
        if eligible:
            start = time.perf_counter()
            outputs = engine.generate([{"prompt_token_ids":p} for _,p in eligible],
                                      SamplingParams(temperature=0,seed=0,max_tokens=limit),
                                      use_tqdm=False)
            seconds = (time.perf_counter()-start)/len(eligible)
            for (i,p),row in zip(eligible,outputs,strict=True):
                results[i] = dict(status="OK",raw=row.outputs[0].text,input_tokens=len(p),
                                  seconds=seconds,backend="vLLM")
        return results

    if arm=="teacher":
        teacher(tok,complete,batch_size=32)
    else:
        judge(arm,tok,complete,batch_size=24)
        if arm=="qwen3" and not (P2/"teacher.done").exists():
            print("START teacher on the active Qwen3 engine",flush=True)
            (P2/"teacher_accelerator_started").touch()
            teacher(tok,complete,batch_size=32)
            (P2/"teacher.done").touch()
            print("DONE teacher on the active Qwen3 engine",flush=True)

if __name__=="__main__":
    main(sys.argv[1])
