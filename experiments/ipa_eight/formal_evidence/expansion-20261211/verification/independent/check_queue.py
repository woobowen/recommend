"""Review the formal coordinator with real CPU wrappers and mocked card telemetry."""
import json
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

from experiments.ipa_eight import formal_dispatch as d
from experiments.ipa_eight.formal_matrix import build


def wait(test, description):
    stop = time.monotonic() + 4
    while time.monotonic() < stop:
        if test():
            return
        time.sleep(.02)
    raise AssertionError(description)


def loaded(child, phase):
    return d.read(child.out / "status.json", {}).get("status") == "RUNNING_PHASE" and (
        d.read(child.out / "status.json")["phase"] == phase)


def gate(child, phase):
    return d.read(child.out / "phase_request.json", {}).get("phase") == phase


def run(root):
    now = time.monotonic()
    gpu0, gpu1 = d.DEVICES
    q = d.Queue(build(), root, "7" * 40, .01, None)
    names = {job["method"]: job["id"] for job in q.jobs.values() if job["family"] == "llama"}
    locks = root / "locks"
    locks.mkdir()
    for gpu in d.DEVICES:
        (locks / f"{gpu}.lock").touch()

    def fixture_argv(job, path):
        return [sys.executable, "-B", str(Path(__file__).with_name("independent_queue_worker.py")), str(path)]

    llama_allocations = {gpu0: 0, gpu1: 0}
    grid_allocations = {gpu0: 1438, gpu1: 1438}
    blocked_unknown = set()

    def observed():
        samples = {}
        for index, gpu in enumerate(d.DEVICES):
            apps = []
            for child in q.on_gpu(gpu):
                used = (llama_allocations[gpu] if child.job["family"] == "llama"
                        else grid_allocations[gpu])
                if used and child.process.poll() is None:
                    apps.append({"pid": child.pid, "marker": child.token, "used": used, "uid": 1000})
            if gpu in blocked_unknown:
                apps.append({"pid": 123456789, "marker": None, "used": 1000, "uid": 9876})
            used = sum(app["used"] for app in apps)
            samples[gpu] = {"total": 24084, "used": used, "free": 24084 - used,
                            "index": index, "apps": apps, "util": 42 if used else 0}
        return samples

    def admit(gpu, *, already_leased=False):
        nonlocal now
        now += 1
        q.refresh(observed(), now)
        q.admit(gpu, now, under_lease=already_leased)

    def reap():
        q.reap(now)

    def open_phase(child, phase):
        wait(lambda: gate(child, phase), f"no gate {child.job['id']} {phase}")
        admit(child.device)
        wait(lambda: loaded(child, phase), f"phase never admitted {child.job['id']} {phase}")

    read_text = Path.read_text
    def fixture_read_text(path, *args, **kwargs):
        if path == Path("/proc/meminfo"):
            return "MemAvailable:    209715200 kB\n"
        return read_text(path, *args, **kwargs)

    with (patch.object(Path, "read_text", fixture_read_text),
          patch.object(d, "LOCKS", locks),
          patch.object(d, "host_counters", lambda _: {"output_disk_free_bytes": 512 * d.GIB}),
          patch.object(q, "worker_argv", fixture_argv),
          patch.object(q, "observe_devices", observed)):
        try:
            assert q.sample(now)
            assert q.host_available_bytes > 0, "scheduler host load guard is never populated"
            assert q.llama_phase_headroom(gpu0), "fixture host lacks minimum RAM"
            for dev in q.devices.values():
                dev.quiet_since = now - d.QUIET_SECONDS
            vendor_lease = d.lease_gpu(gpu0)
            assert vendor_lease is not None
            admit(gpu0)
            assert not q.children and q.devices[gpu0].previous_reason == "canonical_exclusive_lease_busy"
            vendor_lease.close()
            admit(gpu0)
            pu = q.children[names["PU"]]
            assert pu.device == gpu0
            assert q.select_llama(gpu1, now) is None, "QU eligible before real PU phase launch"
            open_phase(pu, "train")
            reap()
            assert q.state["jobs"][names["PU"]]["first_stage_started_unix"]

            admit(gpu1)
            qu = q.children[names["QU"]]
            assert qu.device == gpu1
            open_phase(qu, "train")
            reap()
            llama_allocations[gpu0] = llama_allocations[gpu1] = 19500
            for _ in range(3):
                for gpu in d.DEVICES:
                    admit(gpu)
            assert [len(q.on_gpu(gpu, "grid")) for gpu in d.DEVICES] == [2, 2]
            assert [len(q.on_gpu(gpu, "llama")) for gpu in d.DEVICES] == [1, 1]
            before = q.devices[gpu1].lease
            old_grids = q.on_gpu(gpu1, "grid")
            active_other_gpu = [child.job["id"] for child in q.on_gpu(gpu0)]
            (qu.out / "fixture-finish-train").touch()
            wait(lambda: not (qu.out / "phase_request.json").exists(), "QU did not reach the phase gap")
            llama_allocations[gpu1] = 0
            admit(gpu1)
            assert q.on_gpu(gpu1, "llama") == [qu] and q.devices[gpu1].lease is before
            assert names["Beam-QU"] not in q.children
            (qu.out / "fixture-request-validation").touch()
            wait(lambda: gate(qu, "validation"), "validation request missing")
            paused = []
            for _ in range(2):
                admit(gpu1)
                draining = [child for child in q.on_gpu(gpu1, "grid") if child.pause_reason]
                assert len(draining) == 1 and draining[0] in old_grids
                row = draining[0]
                assert row.process.wait(timeout=3) == 0
                reap()
                assert q.state["jobs"][row.job["id"]]["state"] == "RETRY"
                paused.append(row)
            open_phase(qu, "validation")
            llama_allocations[gpu1] = 22306
            for _ in range(8):
                admit(gpu1)
            assert len(q.on_gpu(gpu1, "grid")) == 1, "stable BF16 admits one GRID for measured budget"
            recovered = q.on_gpu(gpu1, "grid")[0]
            spec = d.read(recovered.out / "job.json")
            assert spec["resume_from"] == str(next(row.out for row in paused if row.job == recovered.job))
            assert q.devices[gpu1].lease is before
            (qu.out / "fixture-finish-validation").touch()
            assert qu.process.wait(timeout=3) == 0
            reap()
            assert q.state["jobs"][names["QU"]]["state"] == "COMPLETE"
            llama_allocations[gpu1] = 0
            admit(gpu1)
            beam_qu = q.children[names["Beam-QU"]]
            open_phase(beam_qu, "train")
            reap()

            # Make a later worker exit with a bad technical receipt. The true
            # child code is still zero, but the coordinator must mark the job
            # as failed and leave the other GPU untouched.
            (beam_qu.out / "fixture-finish-train").touch()
            wait(lambda: not (beam_qu.out / "phase_request.json").exists(), "beam train gap missing")
            (beam_qu.out / "fixture-request-validation").touch()
            wait(lambda: gate(beam_qu, "validation"), "beam validation gate missing")
            admit(gpu1)
            for child in q.on_gpu(gpu1, "grid"):
                if child.pause_reason:
                    assert child.process.wait(timeout=3) == 0
            reap()
            open_phase(beam_qu, "validation")
            (beam_qu.out / "fixture-malformed").touch()
            (beam_qu.out / "fixture-finish-validation").touch()
            assert beam_qu.process.wait(timeout=3) == 0
            reap()
            assert q.state["jobs"][names["Beam-QU"]]["state"] == "FAILED"
            assert [child.job["id"] for child in q.on_gpu(gpu0)] == active_other_gpu
            admit(gpu1)
            assert names["Beam-PU"] in q.children

            # Leave the very first PU active throughout. The other card must
            # continue each later method after completion without waiting for
            # the still-active older method elsewhere.
            for method in ("Beam-PU", "PF", "QF", "PLU", "QLU"):
                active = q.children[names[method]]
                assert active.device == gpu1 and pu.process.poll() is None
                open_phase(active, "train")
                reap()
                (active.out / "fixture-finish-train").touch()
                wait(lambda: not (active.out / "phase_request.json").exists(), "later train gap missing")
                (active.out / "fixture-request-validation").touch()
                open_phase(active, "validation")
                (active.out / "fixture-finish-validation").touch()
                assert active.process.wait(timeout=3) == 0
                reap()
                assert q.state["jobs"][names[method]]["state"] == "COMPLETE"
                admit(gpu1)

            try:
                d.Queue(build(), root, "7" * 40, .01, None)
            except RuntimeError:
                pass
            else:
                raise AssertionError("existing campaign could be reinitialized")
            events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
            first = [event["id"] for event in events if event["event"] == "llama_first_train_worker"]
            assert first == [names[m] for m in
                             ("PU", "QU", "Beam-QU", "Beam-PU", "PF", "QF", "PLU", "QLU")]
            return {
                "scope": "real CPU processes; mock card telemetry, checkpoint and metrics",
                "canonical_incompatible_lease_blocks": True,
                "host_sample_populates_ram_guard": True,
                "dual_gpu_first_dispatch_order": first,
                "two_cards_each_have_one_llama_and_two_grid_in_train": True,
                "between_stages_slot_and_lease_retained": True,
                "bf16_wait_releases_two_grid_serially": [c.job["id"] for c in paused],
                "bf16_stable_refill_resume_from": spec["resume_from"].split("/")[-1],
                "auto_successor_for_completed_qu": True,
                "all_later_methods_automatically_dispatched_while_pu_remains_active": True,
                "malformed_beam_result_failed_with_healthy_other_gpu": True,
                "independent_campaign_reinitialization_refused": True,
            }
        finally:
            for child in q.children.values():
                (child.out / "fixture-abort").touch()
            for child in q.children.values():
                assert child.process.wait(timeout=3) in {0, 42}
            for device in q.devices.values():
                if device.lease:
                    device.lease.close()


with tempfile.TemporaryDirectory(prefix="ipa-independent-dispatch-") as temporary:
    print(json.dumps(run(Path(temporary)), indent=2))
