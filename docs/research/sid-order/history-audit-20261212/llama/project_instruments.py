"""Extract selected verbatim evidence and lossless score/rank/SID projection from the Instruments release.
Usage: python3 project_instruments.py RELEASE.zip OUTPUT_DIR
Requires Python 3.10+ and NumPy, never loads Python objects from the source archive.
"""
import csv,hashlib,io,json,platform,sys,time,zipfile
from pathlib import Path
import numpy as np
assert __debug__
start=time.monotonic()
src,dst=map(Path,sys.argv[1:])
def digest(data):
    return hashlib.sha256(data).hexdigest()
sha=digest(src.read_bytes())
assert sha=="8f34bb0495a44365dc010f8cd55e9df8e3485336f6aafc416b8ae26e6f6cce22"
root="originals/data/bwwu/lc-rec/instruments-history-attention-20261201/formal-b-letter-instruments-20261201/"
baseline="originals/data/bwwu/lc-rec/letter-shuffle-v2-20261120/cpu-review-export-r0/"
z=zipfile.ZipFile(src)
manifest={line.split(maxsplit=1)[1]:line.split(maxsplit=1)[0] for line in z.read("MANIFEST.sha256").decode().splitlines()}
out=dict(archive_sha256=sha,archive_bytes=src.stat().st_size,source_root=root,argv=sys.argv,
         python=platform.python_version(),numpy=np.__version__,originals={},read_only={},conditions={})
def get(path,keep=False,prefix=root):
    data=z.read(prefix+path)
    assert digest(data)==manifest[prefix+path]
    if keep:
        p=dst/path
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(data)
        out["originals"][path]=digest(data)
    else:
        out["read_only"][prefix+path]=digest(data)
    return data
def read(*a,**kw):
    return json.loads(get(*a,**kw))
rank=read("training-r1/rank0.json",True)
gen=read("generation/final/generation.json",True)
for name in ["attempt-r1/train-execution.json","attempt-r1/metrics/evaluation-config.json","training-r1/trainer_state.json",
             "training-r1/checkpoint-6180/complete.json","training-r1/checkpoint-6180/trainer_state.json",
             "training-r1/best_adapter/history_attention.json","training-r1/best_adapter/added_tokens.json",
             "training-r1/best_adapter/adapter_config.json","training-r1/best_adapter/tokenizer_config.json",
             "training-r1/best_adapter/special_tokens_map.json","generation/final/completion.json"]:
    get(name,True)
assert rank["status"]=="TRAINING_COMPLETE" and rank["global_step"]==8240 and rank["best_checkpoint"].endswith("checkpoint-6180")
assert rank["run_commit"]==gen["prediction_binding"]["run_commit"]=="6a80a381b867ccfc1faada494edb01af48bedbc2"
summary=read("comparison/summary.json")
expected=read("comparison/completion.json")["files"]
raw=get("comparison/arrays.npz",True)
assert digest(raw)==expected["arrays.npz"]["sha256"]
arr=np.load(io.BytesIO(raw),allow_pickle=False)
n=24772
assert arr["model"].tolist()==["A","B"] and np.array_equal(arr["row_idx"],np.arange(n))
conds=arr["condition"].tolist()
assert conds==["normal","shuffle2","shuffle3a","shuffle3b","shuffle4"]
assert str(arr["user_axis_sha256"])==summary["user_axis_sha256"]==gen["prediction_binding"]["user_axis_sha256"]
assert gen["prediction_binding"]["adapter_sha256"]==summary["B"]["checkpoint"]["adapter_sha256"]
data=get("comparison/metrics.csv")
assert digest(data)==expected["metrics.csv"]["sha256"]
table={(r['model'],r['condition']):[float(r[k]) for k in arr["metric"]] for r in csv.DictReader(io.StringIO(data.decode()))}
actual=arr["per_user_values"]
assert actual.shape==(2,5,n,16) and np.isfinite(actual).all()
ref=np.asarray([[table[m,c] for c in conds] for m in ("A","B")])
delta=abs(actual.mean(axis=2)-ref)
assert delta.max()<=1e-12
out.update(metric_names=arr["metric"].tolist(),models=["A","B"],order=conds,means=actual.mean(axis=2).tolist(),
           max_mean_abs_error=delta.max(),aggregate_atol=1e-12,mean_cells=int(delta.size),
           adapter_sha256=gen["prediction_binding"]["adapter_sha256"],backend=gen["attention_runtime"],training_attention=rank["attention"])
index=read("Instruments.index.json",prefix=baseline)
inter=read("Instruments.inter.json",prefix=baseline)
replay=get("cpu-inputs.jsonl",prefix=baseline)
assert digest(replay)==gen["prediction_binding"]["replay_sha256"]["inputs.jsonl"]
token_map=read("training-r1/best_adapter/added_tokens.json")
symbols={int(v):k for k,v in token_map.items()}
assert len(symbols)==918 and token_map==read("cpu-replay-audit.json",prefix=baseline)["token_ids"]
axis=[(u,str(items[-1]),"".join(index[str(items[-1])])) for u,items in inter.items()]
assert len(axis)==n
digests=np.empty((5,n,32),np.uint8)
for j,line in enumerate(replay.splitlines()):
    row=json.loads(line)
    assert row["row_idx"]==j and row["user_id"]==axis[j][0] and row["target"]==axis[j][2]
    for c,condition in enumerate(conds):
        d=row["original_sha256"] if not c else row["conditions"][condition]["input_sha256"]
        digests[c,j]=np.frombuffer(bytes.fromhex(d),np.uint8)
assert j+1==n
ids=np.empty((5,n,20,5),np.uint16)
scores=np.empty((5,n,20),np.float64)
order=np.empty((5,n,20),np.uint8)
source_lines=np.full((5,n),-1,np.int32)
for ci,condition in enumerate(conds):
    path=root+"generation/final/"+condition+"/predictions.rank0.jsonl"
    claim=summary["B"]["conditions"][condition]
    check=hashlib.sha256()
    with z.open(path) as stream:
        for lineno,line in enumerate(stream):
            check.update(line)
            row=json.loads(line)
            j=row["row_idx"]
            assert 0<=j<n and source_lines[ci,j]==-1
            source_lines[ci,j]=lineno
            assert (row["user_id"],str(row["target_item_id"]),row["target"])==axis[j]
            assert row["prompt_id"]==0 and len(row["candidates"])==20
            inp=row["input_token_ids"]
            assert row["input_nonpadding_tokens"]==len(inp)
            assert hashlib.sha256(json.dumps(inp,separators=(",",":")).encode()).digest()==digests[ci,j].tobytes()
            for t,beam in enumerate(row["candidates"]):
                seq=beam["generated_token_ids"]
                assert len(seq)==5 and seq[4]==2 and beam["eos_position"]==4 and beam["generation_order"]==t
                assert "".join(symbols[x] for x in seq[:4])==beam["sid"]
                ids[ci,j,t]=seq
                scores[ci,j,t]=beam["sequence_score"]
            order[ci,j]=row["sorted_generation_order"]
    assert lineno+1==n and np.all(source_lines[ci]>=0)
    assert check.hexdigest()==claim["raw_predictions"]["sha256"]==manifest[path]
    assert claim["raw_predictions"]["bytes"]==z.getinfo(path).file_size
    assert np.isfinite(scores[ci]).all() and np.array_equal(order[ci],np.argsort(-scores[ci],kind="stable"))
    identical=0
    if ci:
        mask=(digests[ci]==digests[0]).all(axis=1)
        identical=int(mask.sum())
        assert identical==claim["identical_to_b_normal"]
        for data in [scores,ids,order]:
            assert np.array_equal(data[ci,mask],data[0,mask])
    out["conditions"][condition]=dict(source=path,bytes=z.getinfo(path).file_size,sha256=check.hexdigest(),rows=n,candidates=n*20,
                                       exact_identity_to_normal=identical)
    print("Verified",condition,file=sys.stderr,flush=True)
proj=dst/"Instruments-B.npz"
np.savez_compressed(proj,model="B",condition=conds,row_idx=np.arange(n),source_line_zero_based=source_lines,
                    user_id=np.array(axis)[:,0],target_item_id=np.array(axis)[:,1],target_sid=np.array(axis)[:,2],
                    generated_token_ids=ids,sequence_score=scores,sorted_generation_order=order,
                    input_nonpadding_tokens_sha256=digests,source_receipts=json.dumps(out["conditions"],sort_keys=True))
saved=np.load(proj,allow_pickle=False)
for key,expect in [("generated_token_ids",ids),("sequence_score",scores),("sorted_generation_order",order),
                   ("source_line_zero_based",source_lines),("input_nonpadding_tokens_sha256",digests)]:
    assert saved[key].tobytes()==expect.tobytes()
out.update(projection_sha256=digest(proj.read_bytes()),projection_bytes=proj.stat().st_size,elapsed_s=time.monotonic()-start)
print(json.dumps(out,indent=2))
