"""Read-only verification of LETTER assets and recorded import identities."""
import collections, gzip, hashlib, json, platform, sys, time
from pathlib import Path
support, lc = map(Path, sys.argv[1:])
started = time.monotonic()
assert __debug__
def sha(data):
    return hashlib.sha256(data).hexdigest()
def read(path):
    return json.loads(path.read_bytes())
def digest(x):
    return sha(json.dumps(x,sort_keys=True,separators=(",",":")).encode())
out={"python":platform.python_version(),"argv":sys.argv,"models":{},"axes":{}}
f=support/"beauty-ed-final-20261207/metrics/capture/frozen"
g=support/"instruments-history-b/baseline/remote/cpu-review-export-r0"
receipts=read(Path(__file__).with_name("ll_checks.json"))["runs"]
for model,path in [
    ("Beauty-A′",support/"beauty-history-attention-aprime-20261129/postformal-core/training-r1/rank0.json"),
    ("Beauty-B",support/"beauty-history-attention-formal-launch-20261127/run/T30/training/rank0.json"),
    ("Instruments-B",lc/"instruments_history_attention/evidence/formal-t30-20261201/captured-t30/training/rank0.json")]:
    recorded=read(path)
    root=support/receipts[model]["export"]
    assert recorded["run_commit"]==receipts[model]["training"]["run_commit"]
    imported={}
    for row in recorded["source_identity"]:
        if "/lc_rec/" in row["path"]:
            key="lc_rec/"+row["path"].split("/lc_rec/")[-1]
            assert sha((root/key).read_bytes())==row["sha256"]
            imported[key]=row["sha256"]
    assert imported and recorded["optimizer_membership_exact"]
    out["models"][model]=dict(imported_files=imported,rank_status=recorded["status"],rank_sha=sha(path.read_bytes()),
        data=recorded["data"],optimizer=recorded["optimizer_parameter_count"],attention=recorded["attention"])
    domain=model.split("-")[0]
    if domain=="Beauty":
        index_path=f/"Beauty.index.json"
        interactions=support/"beauty-ed-repair-20261204/review_staging/references/data/Beauty/Beauty.inter.json"
        audit=f/"audit.json"
        rows=gzip.open(f/"inputs.jsonl.gz","rb").read()
    else:
        index_path=g/"Instruments.index.json"
        interactions=g/"Instruments.inter.json"
        audit=g/"cpu-replay-audit.json"
        rows=(g/"cpu-inputs.jsonl").read_bytes()
    replay=read(audit)
    for key,p in (("index",index_path),("inter",interactions)):
        assert sha(p.read_bytes())==recorded["data_identity"][key]["sha256"]
    assert digest(replay["token_ids"])==recorded["tokenizer_identity"]["token_to_id_sha256"]
    assert sha(rows)==replay["manifest_sha256"]
    if domain in out["axes"]:
        continue
    index=read(index_path)
    seqs=read(interactions)
    assert all(len(v)==4 for v in index.values())
    assert replay["token_ids"]=={token:n for n,token in enumerate(sorted({t for s in index.values() for t in s}),32000)}
    groups=collections.Counter("".join(v) for v in index.values())
    repeated=0
    lengths=[]
    for n,((u,items),line) in enumerate(zip(seqs.items(),rows.splitlines(),strict=True)):
        entry=json.loads(line)
        assert all(str(item) in index for item in items)
        target="".join(index[str(items[-1])])
        repeated+=int(groups[target]>1)
        assert (n,u,target,len(items[:-1][-20:]))==(entry["row_idx"],entry["user_id"],entry["target"],entry["visible_history_length"])
        lengths.append(len(items))
    assert len(seqs)==replay["users"] and 2*len(seqs)==recorded["data"]["valid_rows"]
    assert sum(max(0,n-3) for n in lengths)==recorded["data"]["train_rows"]
    out["axes"][domain]=dict(interactions=sum(lengths),users=len(seqs),min_length=min(lengths),max_length=max(lengths),
        items=len(index),distinct_sids=len(groups),test_target_collision_users=repeated,manifest_sha256=sha(rows),
        inter_sha256=sha(interactions.read_bytes()),index_sha256=sha(index_path.read_bytes()),added_tokens=len(replay["token_ids"]))
out["elapsed_s"]=time.monotonic()-started
print(json.dumps(out,ensure_ascii=False,indent=2))
