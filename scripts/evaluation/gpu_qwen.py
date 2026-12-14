import json
import runpy
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from shared import CODER, FORMAL, JUDGE, P2, QWEN3, read_blind, records

def generator(path):
    tok = AutoTokenizer.from_pretrained(path, padding_side="left", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.bfloat16, device_map={"":0},
        attn_implementation="sdpa"
    ).eval()

    @torch.inference_mode()
    def complete(batch, limit):
        if len(batch) > 1 and max(map(len,batch))*len(batch) > 4096:
            mid = len(batch)//2
            return complete(batch[:mid],limit)+complete(batch[mid:],limit)
        start = time.perf_counter()
        if max(map(len,batch))+limit > model.config.max_position_embeddings:
            if len(batch) > 1:
                return [complete([x],limit)[0] for x in batch]
            return [dict(status="COVERAGE_FAILURE",input_tokens=len(batch[0]),seconds=0.)]
        try:
            tokens = tok.pad({"input_ids":batch},padding=True,return_tensors="pt").to("cuda")
            width = tokens.input_ids.shape[1]
            out = model.generate(**tokens,do_sample=False,max_new_tokens=limit,
                                 pad_token_id=tok.pad_token_id)
            torch.cuda.synchronize()
            seconds = (time.perf_counter()-start)/len(batch)
            return [dict(status="OK",raw=tok.decode(seq[width:],skip_special_tokens=True),
                         input_tokens=len(ids),seconds=seconds) for seq,ids in zip(out,batch,strict=True)]
        except torch.cuda.OutOfMemoryError:
            pass
        torch.cuda.empty_cache()
        if len(batch) > 1:
            mid = len(batch)//2
            return complete(batch[:mid],limit)+complete(batch[mid:],limit)
        return [dict(status="GPU_MEMORY_FAILURE",input_tokens=len(batch[0]),seconds=time.perf_counter()-start)]
    return tok,complete

def existing(path):
    if not path.exists():
        return {}
    result = {}
    with path.open("rb+") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.truncate(stream.tell()-len(line))
                break
            row = json.loads(line)
            assert row["row_id"] not in result
            result[row["row_id"]] = row
    return result

def judge(arm, tok, complete, batch_size=4):
    pilot = runpy.run_path(str(JUDGE/"pilot.py"))
    cj = runpy.run_path(str(JUDGE/"codejudge_pilot/run_codejudge.py"))
    def chat(messages):
        return tok(tok.apply_chat_template(messages, tokenize=False, continue_final_message=True,
                                            enable_thinking=False), add_special_tokens=False)["input_ids"]
    for split in (("test",) if arm=="qwen3" else ("dev","test")):
        rows = read_blind(split)
        methods = [*pilot["PROMPTS"]]+(["CodeJudge-style"] if arm=="qwen3" else [])
        for method in methods:
            key = {"Direct LLM":"Direct","Structured/CoT LLM":"CoT","CodeJudge-style":"CodeJudge"}[method]
            path = P2/f"{arm}_{key}_{split}.jsonl"
            done = existing(path)
            assert done.keys() <= rows.keys()
            pending = []
            for rid,r in rows.items():
                if rid in done:
                    continue
                req,code = r["requirement"],r["code"]
                if key=="CodeJudge":
                    first = cj["render"](cj["TEMPLATES"]["compare_prompt"][2],{"PROBLEM":req,"CODE1":code})
                    encoded = chat(first)
                else:
                    encoded = pilot["encode"](tok,method,(req,code)).input_ids[0].tolist()
                pending.append((rid,encoded))
            pending.sort(key=lambda item:len(item[1]))
            with path.open("a",encoding="utf-8",buffering=1) as stream:
                for i in range(0,len(pending),batch_size):
                    batch = pending[i:i+batch_size]
                    limit = pilot["LIMIT"][method] if key!="CodeJudge" else 2000
                    outputs = complete([ids for _,ids in batch],limit)
                    for (rid,_),out in zip(batch,outputs,strict=True):
                        pred = None
                        if key=="CodeJudge" and out["status"]=="OK":
                            second = cj["render"](cj["TEMPLATES"]["analyze_prompt"][0],{"MISTAKES":out["raw"]})
                            tail = complete([chat(second)],10)[0]
                            tail["seconds"] += out["seconds"]
                            out = dict(tail,stage1=out)
                            if out["status"]=="OK":
                                pred,_ = cj["parse"](out["raw"])
                        elif out["status"]=="OK":
                            pred = pilot["verdict"](out["raw"])
                        if out["status"]=="OK" and pred is None:
                            out["status"] = "INVALID"
                        stream.write(json.dumps(dict(row_id=rid,prediction=pred,**out),allow_nan=False)+"\n")
                    if i % 32==0:
                        print(arm,split,key,len(done)+i+len(batch),flush=True)
            assert existing(path).keys()==rows.keys()

def teacher_tokens(tok,script_jobs):
    sys.path.insert(0,str(FORMAL.resolve()))
    from p2_semantic import canonical
    from p2_formal import PREFIX
    for j in script_jobs:
        payload = j["payload"]
        item = {k:v for k,v in payload.items() if k not in ("requirement_atom","atom_truncated")}
        user = canonical(dict(atom_id="a0",requirement_atom=payload["requirement_atom"],
                              atom_truncated=payload["atom_truncated"],
                              candidates=[dict(statement_id="s0",**item)]))
        yield tok.apply_chat_template(
            [dict(role="system",content=PREFIX),dict(role="user",content=user)],
            tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)

def teacher(tok, complete, batch_size=4):
    sys.path.insert(0,str(FORMAL.resolve()))
    from p2_semantic import BATCH_SUFFIX, Cache, canonical, key, validate
    jobs = records(P2/"teacher_test_jobs.jsonl")
    store = Cache(P2/"test_q0.sqlite3",write=True)
    path = P2/"teacher_test_receipts.jsonl"
    done = existing(path)
    todo = [(j,0) for j in jobs if j["key"] not in done]
    with path.open("a",encoding="utf-8",buffering=1) as stream:
        while todo:
            batch,todo = todo[:batch_size],todo[batch_size:]
            tokens = list(teacher_tokens(tok,(j for j,_ in batch)))
            sealed = []
            receipts = []
            for (j,retry),out in zip(batch,complete(tokens,177),strict=True):
                error = None
                try:
                    if out["status"]!="OK":
                        raise ValueError(out["status"])
                    raw = out["raw"].strip()
                    if raw.startswith("```") and raw.endswith("```"):
                        raw = raw.split("\n",1)[1].rsplit("```",1)[0]
                    items = json.loads(raw)["judgments"]
                    assert len(items)==1 and (items[0]["atom_id"],items[0]["statement_id"])==("a0","s0")
                    checked = validate(items[0],j)
                    version = j["version"]+BATCH_SUFFIX
                    batch_key = key(version,j["atom_sha256"],j["code_sha256"],j["context_sha256"])
                    sealed.append((batch_key,version,j["atom_sha256"],j["code_sha256"],
                                   j["context_sha256"],canonical(checked)))
                except (ValueError,KeyError,TypeError,AttributeError,AssertionError) as exc:
                    error = str(exc) or "INVALID_SINGLETON_IDS"
                    if retry<2:
                        todo.append((j,retry+1))
                        continue
                receipts.append(dict(row_id=j["key"],error=error,attempts=retry+1,**out))
            with store.db:
                store.db.executemany("INSERT OR REPLACE INTO semantic VALUES (?,?,?,?,?,?)",sealed)
            stream.writelines(json.dumps(r)+"\n" for r in receipts)
            if len(todo) % 128 == 0:
                print("teacher pending",len(todo),flush=True)
    assert len(existing(path))==len(jobs)
    store.close()

if __name__=="__main__":
    import os
    import subprocess
    from pathlib import Path
    arm = sys.argv[1]
    if arm in ("coder","qwen3","teacher"):
        accel = os.environ.get("QWEN_PYTHON")
        script = P2/"accelerated.py"
        if accel and Path(accel).is_file() and script.exists() and not (P2/f"{arm}_accelerator_failed").exists():
            result = subprocess.run([str(accel),"-Bu",str(script),arm],check=False)
            if result.returncode==0:
                sys.exit(0)
            if (P2/f"{arm}_accelerator_started").exists():
                raise RuntimeError(f"Accelerated {arm} stage interrupted with status {result.returncode}")
            (P2/f"{arm}_accelerator_failed").touch()
            print("Accelerated startup unavailable. Using the archived HF runtime.",flush=True)
    tok,complete = generator(CODER if arm=="coder" else QWEN3)
    if arm=="teacher":
        teacher(tok,complete,batch_size=8)
    else:
        judge(arm,tok,complete)
