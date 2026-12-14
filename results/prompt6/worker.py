import inspect
import json
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import torch

OUT=Path(__file__).resolve().parent
P1=OUT.parent
P2=P1/"prompt2"
P4=P1/"prompt4"
ARCH=Path("experiments/align_train_only_20261201")
sys.path[:0]=[str(ARCH.resolve()),str(P2)]
import fit
from shared import SEEDS, admitted, csv_rows, file_hash, history_for, records, visible, write_jsonl

ARCHIVED=ARCH/"runs/locked_v1/full"
MODELS={
    "full":("baseline",{}),
    "compact":("kr3",{"top_k":3}),
    "cross":("cross_on_kr3",{"top_k":3,"cross":True}),
    "unconditioned":(None,{}),
    "no_hgt":(None,{}),
    "mean":(None,{}),
    "max":(None,{}),
    "no_residual":(None,{}),
    "rewire":(None,{}),
}
CF_MODELS={"full","cross","unconditioned","no_hgt"}


def job_dir(arm,seed,fold):
    return OUT/"runs"/arm/str(seed)/("full" if fold<0 else f"fold{fold}")


def patch(arm,run):
    if arm=="unconditioned":
        import hgt
        original=hgt.HGTLayer.forward
        def forward(self,node_x,edge_index,q0_features,q0_evaluated):
            return original(self,node_x,edge_index,q0_features,torch.zeros_like(q0_evaluated))
        hgt.HGTLayer.forward=forward
    elif arm in ("mean","no_residual"):
        import mil
        source=textwrap.dedent(inspect.getsource(mil.HierarchicalEdgeMIL.forward))
        before,after=("_smooth_max(edge_logits[indices], self.atom_temperature)","edge_logits[indices].mean()") if arm=="mean" else (
            "program_logit = context_logit + F.softplus(self.evidence_scale) * program_evidence_logit",
            "program_logit = F.softplus(self.evidence_scale) * program_evidence_logit")
        assert source.count(before)==1
        namespace={}
        exec(compile(source.replace(before,after),"<archived mechanism control>","exec"),vars(mil),namespace)
        mil.HierarchicalEdgeMIL.forward=namespace["forward"]
    elif arm in ("no_hgt","max","rewire"):
        original=run.Model.__init__
        changes={"no_hgt":{"arm":"no_hgt"},"max":{"edge_pool":"max"},"rewire":{"arm":"random_rewire"}}[arm]
        def init(self,cfg):
            original(self,cfg | changes)
        run.Model.__init__=init


def infer(path,model,inputs,history):
    if path.exists():
        return
    def rows():
        model.eval()
        with torch.inference_mode():
            for rid,x in inputs.items():
                response=model(x,history.get(rid,{}))
                yield dict(row_id=rid,probability=float(response["program_probability_violate"][0]),
                    edges=len(response["graph"]["edges"]))
                model._formal_tokens.clear()
                model._formal_graphs.clear()
    write_jsonl(path,rows())


def full_job(arm,seed,target,data,run,cls):
    source,overrides=MODELS[arm]
    checkpoint=ARCHIVED/source/str(seed)/"epoch3.pt" if source else target/"epoch3.pt"
    ck=torch.load(checkpoint,map_location="cpu",weights_only=True)
    assert ck["spec"]["holdout_fold"]==-1 and ck["spec"]["seed"]==seed
    assert ck["spec"]["arm"] == fit.BASE | overrides
    model=cls(ck["spec"]["model"]).cuda()
    run.restore(model,ck["weights"])
    for split in ("dev","test"):
        path=target/f"{split}.jsonl"
        if path.exists():
            continue
        inputs=visible(split,data.Candidate)
        history=history_for(inputs,data) if split=="dev" else {}
        if split=="test":
            from p2_semantic import Cache
            model.semantic_cache=Cache(P2/"test_q0.sqlite3")
        infer(path,model,inputs,history)
    if arm in CF_MODELS:
        from p2_semantic import Cache
        model.semantic_cache=Cache()
        raw=json.loads(Path("experiments/paper_reviewer_audit_20261126/fixed_code_inputs.json").read_text(encoding="utf-8"))
        inputs={r["row_id"]:data.Candidate(**r) for r in raw}
        assert len(inputs)==80
        infer(target/"cf.jsonl",model,inputs,{})
    fit.write_json(target/"prediction_metadata.json",dict(checkpoint=str(checkpoint),sha256=file_hash(checkpoint),
        parameter_count=sum(p.numel() for p in model.parameters()),
        trainable_parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad)))


def main(arm,seed,fold):
    assert arm in MODELS and seed in SEEDS and fold in range(-1,5)
    data,run,cls=fit.archive()
    assert file_hash(fit.Q0)==fit.Q0_HASH
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    patch(arm,run)
    target=job_dir(arm,seed,fold)
    target.mkdir(parents=True,exist_ok=True)
    source,overrides=MODELS[arm]
    if (fold>=0 or source is None) and not (target/"done.json").exists():
        train=admitted("TRAIN",with_labels=True)
        assert len(train)==1162
        folds=fit.train_folds(train)
        fit.fit(SimpleNamespace(arm=fit.BASE|overrides,out=target,fold=fold,seed=seed,
            protocol_hash=file_hash(Path(__file__))),train,folds,data,run,cls,torch.device("cuda"))
    if fold<0:
        full_job(arm,seed,target,data,run,cls)


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
