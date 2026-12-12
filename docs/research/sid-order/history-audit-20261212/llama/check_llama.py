"""Offline evidence recheck. Use python3 check_llama.py SUPPORT LL/lc_rec.
Supply the two original logical trees (restore aliases if necessary).
No model import, no GPU, no execution of archived code, no pickled loads.
"""
import csv, gzip, hashlib, json, platform, sys, time
from pathlib import Path
import numpy as np

start = time.monotonic()
support, lc = map(Path, sys.argv[1:])
b = lc / "beauty_history_attention/evidence"
i = lc / "instruments_history_attention/evidence"
x = b / "aprime-results-20261201"
y = b / "formal-results-20261129"
z = i / "formal-results-20261203"
h = support / "beauty-ed-final-20261207/comparison/historical"
f = support / "beauty-ed-final-20261207/metrics/capture/frozen"
conditions = ["normal","shuffle2","shuffle3a","shuffle3b","shuffle4"]
out = dict(python=platform.python_version(), numpy=np.__version__, argv=sys.argv,
           environment="CPU only, NumPy and stdlib",runs={}, matched={}, aggregates=[])
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def check_bytes(p, expected):
    assert sha(p)==expected,(p,expected,sha(p))
def table(p):
    with p.open(encoding="utf8") as fp:
        return {(r.pop("model"),r.pop("condition")):{k:float(v) for k,v in r.items()} for r in csv.DictReader(fp)}
def source_needed(name):
    root = name.split("/")[1]
    p = Path(name)
    if root in ("beauty_history_attention","instruments_history_attention"):
        return len(p.parts)==3 and p.suffix in (".py",".json") and not p.name.startswith("test_")
    if root in ("a0_beauty","shuffle"):
        return p.name!="g3_identity.py" and len(p.parts)==3
    if root=="letter":
        return ("/vendor/" in name and p.suffix==".py") or p.name in ("formal_evaluate.py","formal_bnb_reload.py","offline_metrics.py","compat.py","ds_z2_bf16.json","formal_attention.py","metrics.py","cce.py") or "/external/" in name
    if root=="shuffle_v2":
        return p.name in ("a0_beauty_letter.json","a0_beauty_letter_aprime.json","a0_instruments.json","beauty.py","beauty_evaluate.py","core.py","statistics.py","reference.py","runtime.py","independent_beauty_review.py","replay.py","evaluate.py")
    return False
def check():
    same={}
    modes=[]
    for model,folder,planpath,run,mode in [
        ("Beauty-A′","beauty-history-attention-aprime-20261129",b/"aprime-launch-20261129/plan.json",x,"causal"),
        ("Beauty-B","beauty-history-attention-final-20261127",b/"final-preparation/formal-final/b-formal-plan.unsigned.json",y,"bidirectional"),
        ("Instruments-B","instruments-history-b",i/"formal-plan.json",z/"formal-originals","bidirectional")]:
        plan=read(planpath)
        receipt=read(run/"complete.json")
        train=read(run/"training-result.json")
        commit=train["run_commit"]
        assert commit==receipt["run_commit"]==plan["run_commit"] and receipt["status"] in ("SUCCEEDED","COMPLETE")
        check_bytes(planpath,receipt["plan_sha256"])
        check_bytes(run/"training-result.json",receipt.get("training_sha256",receipt.get("training_result_sha256")))
        root=support/folder/("export-"+commit)
        check_bytes(root/"SOURCE.sha256",plan["snapshot_manifest_sha256"])
        selected={}
        for line in (root/"SOURCE.sha256").read_text().splitlines():
            digest,path=line.split(maxsplit=1)
            if source_needed(path):
                check_bytes(root/path,digest)
                selected[path]=digest
        for path in ("beauty_history_attention/attention.py","beauty_history_attention/inference_attention.py","beauty_history_attention/inputs.py","shuffle_v2/core.py","letter/vendor/LETTER/LETTER-LC-Rec/modeling_letter.py","letter/vendor/LETTER/LETTER-LC-Rec/collator.py"):
            key="lc_rec/"+path
            assert same.setdefault(path,selected[key])==selected[key]
        cfg=root/"lc_rec"/(model.split("-")[0].lower()+"_history_attention")/("config_"+mode+".json")
        check_bytes(cfg,train["config_sha256"])
        config=read(cfg)
        assert config.pop("mode")==mode and config["seed"]==42
        step,loss=min(train["validation_losses"],key=lambda row:(row[1],row[0]))
        assert train["best_checkpoint"].endswith("checkpoint-"+str(step))
        if model.startswith("Beauty"):
            modes.append(config)
            info=read(x/"summary.json")["runs"][model.split("-")[1]]
            assert info["checkpoint_step"]==step
            adapter=info["adapter_sha256"]
        else:
            info=read(run/"summary.json")["B"]
            adapter=info["checkpoint"]["adapter_sha256"]
        assert info["checkpoint_manifest_sha256"]==train["adapter_manifest_sha256"]
        assert adapter==train["adapter_sha256"]
        out["runs"][model]=dict(export=str(root.relative_to(support)),selected=selected,job=receipt["job_id"],
             manifest=plan["snapshot_manifest_sha256"],training=train,mode=mode,selected_step=step,loss=loss)
    assert modes[0]==modes[1]
    out["matched"]=dict(identical_sources=same,beauty_config_delta=["mode"])
    for completion,root in [(x/"comparison-completion.json",x),(z/"recompute/frozen-compare-completion.json",z/"formal-originals")]:
        for name in ("metrics.csv","summary.json","effects.csv"):
            check_bytes(root/name,read(completion)["files"][name]["sha256"])
    scores=table(x/"metrics.csv")
    inst=table(z/"formal-originals/metrics.csv")
    assert inst==table(z/"instruments_metrics_verified.csv")
    summary=read(x/"summary.json")
    check_bytes(h/"arrays.npz",read(x/"comparison-completion.json")["files"]["arrays.npz"]["sha256"])
    check_bytes(f/"audit.json",summary["replay"]["audit.json"]["sha256"])
    check_bytes(f/"Beauty.index.json",summary["assets"]["index"]["sha256"])
    with gzip.open(f/"inputs.jsonl.gz","rb") as stream:
        raw=stream.read()
    assert hashlib.sha256(raw).hexdigest()==summary["replay"]["inputs.jsonl"]["sha256"]
    ids=read(f/"audit.json")["token_ids"]
    index=read(f/"Beauty.index.json")
    assert ids=={tok:n for n,tok in enumerate(sorted({t for sid in index.values() for t in sid}),32000)}
    arr=np.load(h/"arrays.npz",allow_pickle=False)
    assert arr["model"].tolist()==["A′","B"] and arr["condition"].tolist()==conditions
    assert str(arr["user_axis_sha256"])==summary["user_axis_sha256"]
    users=arr["user_id"]
    n=len(users)
    assert n==22363 and len(set(users))==n
    target=arr["target_sid"]
    gold=np.array([[ids[t] for t in index[k]] for k in arr["target_item_id"]])
    assert ["".join(index[k]) for k in arr["target_item_id"]]==target.tolist()
    digests=np.empty((5,n,32),np.uint8)
    for row,line in enumerate(raw.splitlines()):
        record=json.loads(line)
        assert (record["row_idx"],record["user_id"],record["target"])==(row,users[row],target[row])
        conds=record["conditions"]
        assert conds["shuffle3a"]["permutation_ids"]==conds["shuffle3b"]["permutation_ids"]
        for j,c in enumerate(conditions):
            digest=record["original_sha256"] if j==0 else conds[c]["input_sha256"]
            digests[j,row]=np.frombuffer(bytes.fromhex(digest),dtype=np.uint8)
    assert row+1==n
    values=arr["per_user_values"]
    assert values.shape==(2,5,n,16)
    out["Beauty"]=dict(n=n,aggregate_atol=1e-12,candidate_fields="all row and input hashes, EOS, score order, SID Hit@20, identity candidates/scores")
    for mi,model in enumerate(["A′","B"]):
        p=h/"candidates"/("B.npz" if mi else "Aprime.npz")
        proj=np.load(p,allow_pickle=False)
        assert str(proj["model"])==model and proj["condition"].tolist()==conditions
        for key in ("target_sid","user_id","target_item_id","row_idx"):
            assert np.array_equal(proj[key],arr[key])
        assert np.array_equal(proj["input_nonpadding_tokens_sha256"],digests)
        generated=proj["generated_token_ids"]
        sequence_scores=proj["sequence_score"]
        assert generated.shape==(5,n,20,5) and np.all(generated[...,4]==2)
        assert np.isfinite(sequence_scores).all()
        assert np.array_equal(np.argsort(-sequence_scores,kind="stable"),proj["sorted_generation_order"])
        hits=np.all(generated[...,:4]==gold[None,:,None,:],axis=-1).any(axis=-1)
        assert np.array_equal(hits,values[mi,:,:,arr["metric"].tolist().index("hit@20")])
        delta=0
        identities=[]
        for j,c in enumerate(conditions):
            info=summary["runs"][model]["conditions"][c]
            source=json.loads(str(proj["source_receipts"]))[c][0]
            assert source["rows"]==n and all(source[k]==v for k,v in info["raw_predictions"].items())
            if j:
                mask=(digests[0]==digests[j]).all(axis=-1)
                identities.append(int(mask.sum()))
                assert mask.sum()==info["identity_inputs_exact_candidate_match"]
                for a in (generated,sequence_scores):
                    assert np.array_equal(a[0,mask],a[j,mask])
            expected=[scores[model,c][k] for k in arr["metric"]]
            delta=max(delta,float(np.max(np.abs(values[mi,j].mean(axis=0)-expected))))
        assert delta<=1e-12
        out["Beauty"][model]=dict(projection_sha256=sha(p),identity_rows=identities,max_mean_abs_error=delta,mean_cells=80,candidates=int(sequence_scores.size))
    for dataset,models,metrics in [("Beauty",["A′","B"],scores),("Instruments",["A","B"],inst)]:
        for model in models:
            for c in conditions:
                per={}
                for k,value in metrics[model,c].items():
                    base=metrics[model,"normal"][k]
                    per[k]=dict(value=value,delta=value-base,relative_pct=100*(value-base)/base)
                out["aggregates"].append(dict(dataset=dataset,model=model,condition=c,metrics=per))
    out["Instruments"]="10 saved rows x 16 compared to archived verifier table; no fresh candidate replay"
    out["elapsed_s"]=time.monotonic()-start
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=="__main__":
    assert __debug__
    check()
