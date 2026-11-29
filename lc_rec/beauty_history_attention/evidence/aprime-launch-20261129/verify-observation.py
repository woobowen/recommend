"""Validate one A′ attempt's frozen inputs, finite progress and independent process ownership."""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import re
from zoneinfo import ZoneInfo

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("support",type=Path)
parser.add_argument("stage",type=Path)
args=parser.parse_args()


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def write(path,row):
    with path.open("x",encoding="utf-8") as stream:
        json.dump(row,stream,indent=2,ensure_ascii=False)
        stream.write("\n")


def local(utc):
    return datetime.fromisoformat(utc).astimezone(ZoneInfo("America/New_York"))


stage=args.stage
support=args.support
formal=stage/"server/A-prime/formal"
runner=formal/"runner"
training=formal/"training-r1"
plan=read(formal/"authority/plan.json")
request=read(runner/"request.json")
accept=read(runner/"accepted.json")
query=read(runner/"query.json")
init=read(formal/"attempt-r1/training-execution.json")
authority=formal/"authority/launch-authorization.json"
binding=read(formal/"identity.json")
manifest=formal/"deployment-SOURCE.sha256"
pid_evidence=read(formal/"independence.json")
assert sha(manifest)==plan["snapshot_manifest_sha256"]
export=support/f"export-{plan['run_commit']}"
assert manifest.read_bytes()==(export/"SOURCE.sha256").read_bytes()
for line in manifest.read_text().splitlines():
    h,name=line.split("  ",1)
    assert sha(export/name)==h,name
assert len((formal/"deployment-source-check.log").read_text().splitlines())==182
assert binding == {"plan_sha256":sha(formal/"authority/plan.json"),"authorization_sha256":sha(authority)}
digest=hashlib.sha256(json.dumps(request,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
assert query["request_sha256"]==accept["request_sha256"]==digest
assert request["capture_version"]==plan["run_commit"] and request["cwd"]==plan["snapshot"]
assert request["job_id"]==query["job_id"] and request["timeout_seconds"]==plan["budgets"]["chain_seconds"]
assert request["env"]["HF_HUB_OFFLINE"]==request["env"]["TRANSFORMERS_OFFLINE"]=="1"
assert request["env"]["CUDA_VISIBLE_DEVICES"]==plan["gpu_uuid"]
assert init["argv"][0]==plan["python"] and init["argv"][2:4]==["-m","lc_rec.beauty_history_attention.train"]
assert "--resume" not in init["argv"] and "--boundary-preflight" not in init["argv"]
assert query["worker_alive"] and query["supervisor_alive"] and query["workgroup_live"]
assert all(value.endswith(" ext4") for value in pid_evidence["mounts"].values())
for p in pid_evidence["processes"]:
    assert p["standard_fds"]["0"]=="/dev/null"
    assert all(p["standard_fds"][key].startswith(str(Path(plan["runner"]).parents[1]/"jobs"/query["job_id"]))
               for key in ("1","2"))
    fields=p["stat"].rsplit(")",1)[1].split()
    assert fields[4]=="0"
    if p["pid"]==query["supervisor"]["pid"]:
        assert fields[1]=="1" and fields[3]==str(p["pid"])
    else:
        assert fields[3]==str(query["worker"]["pid"])
rank=read(training/"rank0.json")
assert rank["status"]=="TRAINING" and rank["scope"]=="FORMAL" and rank["mode"]=="causal"
assert rank["initial_global_step"]==0 and rank["initialization"]["checkpoint_resume"] is None
assert rank["optimizer_membership_exact"] and rank["optimizer_parameter_count"]==290037760
assert rank["training_arguments"]["max_steps"]==8214
events=[json.loads(line) for line in (training/"events.rank0.jsonl").read_text().splitlines()]
steps=[row for row in events if row["event"]=="optimizer_step"]
assert steps and all(r["attempt_job_id"]==query["job_id"] for r in events)
assert [row["step"] for row in steps]==list(range(10,steps[-1]["step"]+1,10))
assert all(math.isfinite(row["grad_norm"]) and all(map(math.isfinite,row["lr"])) for row in steps)
loss=[row["values"]["loss"] for row in events if row["event"]=="log" and "loss" in row["values"]]
assert len(loss)==len(steps) and all(map(math.isfinite,loss))
lines=(runner/"work.log").read_text(errors="replace").splitlines()
bad=[line for line in lines if re.search(r"Traceback \(most recent|CUDA out of memory|FloatingPointError|nonfinite|SIGKILL|SIGTERM",line)]
assert not bad,bad
for key in ("oom","failed","restart","interrupted"):
    assert key not in query["status"].lower()
paths=[support/f"formal-observe-T{n}-r1.json" for n in (15,30,45,60)] + [stage/"initial-refresh.json"]
first_update=next(row for row in events if row["event"]=="gpu_memory" and
                  row["stage"]=="after_first_optimizer_update_this_process")
progress=[]
previous=None
for path in paths:
    observation=read(path)
    r=observation["runner"]
    assert r["status"]=="RUNNING" and r["worker_alive"] and r["supervisor_alive"]
    assert r["request_sha256"]==digest and r["job_id"]==query["job_id"]
    assert r["worker"]==query["worker"] and r["supervisor"]==query["supervisor"]
    assert observation["stage"]["phase"]=="training"
    assert observation["hardware"]["gpu"][1]==plan["gpu_uuid"]
    latest=observation["latest_training_events"]
    step=latest["optimizer_step"]
    rate=(step["step"]-previous["step"])/(step["elapsed_seconds"]-previous["elapsed_seconds"]) if previous else (
        latest["measured_progress_rate"]["updates_per_second"])
    assert rate>0
    previous=step
    progress.append({"observation_et":local(observation["observed_at"]).isoformat(),"log_et":local(step["utc"]).isoformat(),
                     "step":step["step"],"epoch":step["epoch"],"micro_batches_at_step":step["step"]*8,
                     "loss":latest["log"]["values"]["loss"],"grad_norm":step["grad_norm"],"lr":step["lr"][0],"rate":rate,
                     "gpu_used_mib":int(observation["hardware"]["gpu"][4]),"gpu_util":int(observation["hardware"]["gpu"][5]),
                     "free_disk_bytes":observation["hardware"]["disk_free_bytes"],"source":path.name})
begin=datetime.fromisoformat(progress[0]["log_et"])
end=datetime.fromisoformat(progress[2]["log_et"])
assert end-begin>timedelta(minutes=30)
elapsed=(steps[-1]["elapsed_seconds"]-steps[10]["elapsed_seconds"])
speed=(steps[-1]["step"]-steps[10]["step"])/elapsed
preflight=read(support/"preflight-primary/generation.json")
probe_events=[json.loads(line) for line in (support/"preflight-primary/events.rank0.jsonl").read_text().splitlines()]
validations=[row["values"]["eval_runtime"] for row in probe_events if
             row["event"]=="log" and "eval_runtime" in row["values"]]
saves=[row["elapsed_seconds_checkpoint"] for row in probe_events if row["event"]=="checkpoint_complete"]
uptime_hours=(8214-steps[-1]["step"])/speed/3600
validation_hours=sum(validations)/len(validations)/4*5591*4/3600
checkpoint_hours=(sum(saves)+120)/3600
generation_hours=sum(preflight["conditions"][condition]["generation_seconds"]/8 for condition in
                     ("shuffle2","shuffle3a","shuffle3b","shuffle4"))/4*111815/3600
cpu_hours=8/60
expected=local(steps[-1]["utc"])+timedelta(hours=uptime_hours+validation_hours+checkpoint_hours+generation_hours+cpu_hours)
report={"status":"PASS","job_id":query["job_id"],"request_sha256":digest,"source_commit":plan["run_commit"],
       "snapshot_manifest_sha256":plan["snapshot_manifest_sha256"],"first_update_et":local(first_update["utc"]).isoformat(),
       "progress":progress,"verified_actual_update_span_seconds":(end-begin).total_seconds(),
       "event_prefix_latest_logged_step":steps[-1]["step"],"event_prefix_logged_gradients_and_losses":len(steps),
       "local_storage_and_independent_processes":True,"unplanned_restart_or_failure_observed":False,
       "eta":{"formal_update_rate":speed,"training_updates_hours":uptime_hours,"validation_hours":validation_hours,
              "checkpoint_reload_hours":checkpoint_hours,"generation_hours":generation_hours,"cpu_hours":cpu_hours,
              "central_et":expected.isoformat(),"reasonable_margin_hours":3}}
write(stage/"observation-verified.json",report)
print(json.dumps({"status":"PASS","window_seconds":report["verified_actual_update_span_seconds"],"eta":report["eta"]},
                 indent=2,ensure_ascii=False))
