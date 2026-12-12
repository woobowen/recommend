"""Single-use Instruments QF recovery. No write access to the campaign queue is needed."""
import argparse
import subprocess
import os
from pathlib import Path
import shutil
import sys

from .formal_dispatch import DATA, GPU0, DISK_START_GIB, atomic, gpu_snapshot, lease_gpu, read, utc
from .formal_grid import effective_config, file_record

UNIT = "grid-instruments-decoder-42-qf"
PARENT = "e73fd021ef48fcf033692c18a43312c65c304713"
CAMPAIGN = DATA / "formal-runs/ipa-72-grid-1-pu-20261210"
OLD = CAMPAIGN / "jobs" / UNIT / "attempt-001"
ROOT = DATA / "qf-recovery-20261212"
DIAG = ROOT / "diagnostic"
OUT = ROOT / UNIT / "attempt-002"
JOB = "ipa-formal-instruments-do-qf-42-20261212-02"
PYTHON = "/data/bwwu/envs/grid-20261009-e61baf3/bin/python"
PINS = {
    OLD / "effective.json": "11b67fd5569cdf7aa2e416fe1c49345b6fbe62d72e033f5e4386dcf06ff1c3e9",
    OLD / "job.json": "5b6b16aedd6435367124f8903ed31e5b7dc549cc159c88a20b1b1e5036fd7e00",
    OLD / "step-000300.pt": "69e62f7f6974e1547a3715be6a699cfdd208983db6e9a4ee5eac6dc1fd39830a",
    DIAG / "restore.json": "685ad436dbff55a31b87ed0c56fc20c2fcdead9006f754f6c9a9b7a8cf8a148d",
    DIAG / "failure-replay.json": "17d66ecbab40d0b5fcf82fe835a44134e8847639d10964b8cd0bbdf8fe5ed166",
    DIAG / "reconstructed-554.pt": "7ca0d5a40a7541472520dd1a5c85ec6c23b178e0960d872b1560de85f2897903",
}


def require(ok, name):
    if not ok:
        raise ValueError(name)


def verify(path):
    require(path in PINS and file_record(path)["sha256"] == PINS[path], f"unexpected input {path}")


def verified_parent(config, checkpoint, step):
    # Only the unique reconstructed cursor and the prior validation winner are admissible.
    expected = {554: DIAG / "reconstructed-554.pt", 300: OLD / "step-000300.pt"}
    require(expected.get(step) == checkpoint and config["id"] == UNIT, "not a recovery checkpoint")
    verify(checkpoint)
    verify(OLD / "effective.json")
    parent = read(OLD / "effective.json")
    require(parent["source_commit"] == PARENT and config == dict(parent, source_commit=config["source_commit"]),
            "effective config differs outside the committed replay implementation")
    return parent


def regression(config, output):
    import torch
    from experiments.experiment_e.runtime import restore
    from . import grid_route, probe, formal_grid
    from .objective import action_indices, log_distributions, candidate_terms, credit, rollout
    from .config import METHODS

    checkpoint = DIAG / "reconstructed-554.pt"
    parent = verified_parent(config, checkpoint, 554)
    probe.seed_all(config)
    route = grid_route.Route(config)
    rows = route.train_rows()
    schedule = formal_grid.training_schedule(rows, route, config)
    require(schedule == config["schedule"], "training schedule")
    route.model.train()
    params = {n:p for n,p in route.model.named_parameters() if p.requires_grad}
    gen = probe.seed_all(config)
    optimizer = probe.make_optimizer(config, params)
    cursor = dict(id=UNIT, source_commit=PARENT, method="QF",
                  sample_schedule_sha256=schedule["identity"], windows_consumed=8864)
    step, state = restore(checkpoint, route, params, optimizer, gen, parent, cursor, audit=True)
    require(step == 554 and len(optimizer.state) == 105 and all(
        int(v["step"]) == 554 for v in optimizer.state.values()), "Adam state")
    winner = state["best"]
    verified_parent(config, Path(winner["checkpoint"]), winner["step"])
    prior = torch.load(winner["checkpoint"], map_location="cpu", weights_only=False)
    require(prior["config"] == parent and prior["step"] == winner["step"] and
            prior["identity"] == route.identity, "prior winner")
    del prior
    failure = read(DIAG / "failure-replay.json")
    method = METHODS["QF"]
    # The sampling generator is separate from NTP dropout. No optimizer step in this check.
    with route.policy():
        for i in schedule["indices"][8864:8872]:
            row = rows[i]
            ids, old = rollout(route,row,10,gen,method)
        require(i == 124774 and ids.tolist() == failure["candidates"] and
                old.tolist() == failure["old_logp"], "sampled actions/old scores")
        target = torch.tensor(route.target(row),device=ids.device)
        rewards, coeffs, _, _ = credit(ids,target,route.catalog,method)
        with torch.no_grad(), route.reference():
            reference = log_distributions(route.action_logits(row,ids))
        current = log_distributions(route.action_logits(row,ids))
        actions = action_indices(ids,route.supports)
        actor, kl, ratio = candidate_terms(current,reference,actions,old,coeffs,config["epsilon"])
        (actor + config["beta"]*kl).backward()
        delta = float((ratio-1).abs().max())
        require(delta <= config["replay_ratio_tolerance"] and all(p.grad is not None and
                torch.isfinite(p.grad).all() for p in params.values()), "gradient/replay")
        # Negative control only. Never used by the optimizer.
        incorrect = old.clone()
        incorrect[0,2] += 0.02
        bad = candidate_terms(current,reference,actions,incorrect,coeffs,config["epsilon"])[2]
        bad_delta = float((bad-1).abs().max())
        require(bad_delta > config["replay_ratio_tolerance"], "insensitive replay")
    audit = route.audit()
    atomic(output, dict(at=utc(), step=555, row=i, configuration=config["source_commit"],
                        device=GPU0, sample_matches_original=True, restored_step=step, restore_audit=True,
                        previous_best=winner["step"], reference=audit, lr=optimizer.param_groups[0]["lr"],
                        actor=float(actor.detach()), forward_kl=float(kl.detach()), rewards=rewards.tolist(),
                        finite_gradient_tensors=len(params), tolerance=config["replay_ratio_tolerance"],
                        max_ratio_delta=delta, negative_control_delta=bad_delta, optimizer_updates=0,
                        training_precision=torch.get_float32_matmul_precision(), samples=ids.tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "run"])
    parser.add_argument("commit")
    args = parser.parse_args()
    require(Path.cwd() == (DATA/"releases"/args.commit).resolve() and sys.executable == PYTHON, "runtime")
    require(os.environ["CUDA_VISIBLE_DEVICES"] == GPU0, "GPU binding")
    lease = lease_gpu(GPU0)
    require(lease is not None, "canonical GPU lease unavailable")
    gpu = gpu_snapshot()[GPU0]
    require(not gpu["apps"] and gpu["free"] > 5000 and
            shutil.disk_usage(ROOT).free > DISK_START_GIB*1024**3, "resources")
    status = read(CAMPAIGN/"queue.json")["jobs"][UNIT]
    require(status["state"] == "FAILED" and len(status["attempts"]) == 1 and
            status["attempts"][0]["exit_code"] == 1 and list(OLD.parent.glob("attempt-*")) == [OLD]
            and not OUT.exists(), "found other recovery or unexpected original attempt")
    for path in PINS:
        verify(path)
    job = dict(read(OLD/"job.json"), commit=args.commit, source_commit=args.commit, gpu_uuid=GPU0,
               attempt=2, resume_from=str(DIAG), qf_reconstruction=True, parent_attempt=str(OLD),
               runner_job_id=JOB)
    config = effective_config(job)
    verified_parent(config, DIAG/"reconstructed-554.pt", 554)
    receipt = ROOT / f"regression-{args.commit}.json"
    if args.action == "check":
        from .lifecycle.compile_workers import close_compile_workers
        require(not receipt.exists(), "regression already recorded")
        with lease, close_compile_workers():
            regression(config, receipt)
        return
    require(os.environ["GRID_JOB_ID"] == JOB and read(receipt)["configuration"] == args.commit,
            "runner or regression mismatch")
    OUT.mkdir(mode=0o700, parents=True, exist_ok=False)
    atomic(OUT/"job.json",job)
    argv = [PYTHON, "-B", "-m", "experiments.ipa_eight.formal_grid", "--job-spec", str(OUT/"job.json"),
            "--out",str(OUT)]
    atomic(OUT/"launch.json",dict(at=utc(), pid=os.getpid(), ppid=os.getppid(), session=os.getsid(0),
                                  argv=argv, cwd=os.getcwd(), gpu=gpu, job_id=JOB, regression=read(receipt)))
    # Keep the lease for the full native worker lifetime. stdout/stderr go to runner work.log.
    with lease:
        worker = subprocess.Popen(argv, stdin=subprocess.DEVNULL, pass_fds=(lease.fileno(),))
        atomic(OUT/"worker.json", dict(at=utc(),pid=worker.pid, launcher=os.getpid()))
        rc = worker.wait()
        atomic(OUT/"exit.json", dict(at=utc(),pid=worker.pid, exit_code=rc))
        if rc:
            raise SystemExit(rc if rc > 0 else 128 - rc)
        require(read(OUT/"result.json", {}).get("status") == "COMPLETE", "incomplete worker")


if __name__ == "__main__":
    main()
