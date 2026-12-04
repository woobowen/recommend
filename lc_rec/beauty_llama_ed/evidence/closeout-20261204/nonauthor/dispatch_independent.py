"""Exercise the complete production pipeline dispatcher with isolated synthetic products."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
import sys
from pathlib import Path
import tempfile
from unittest.mock import patch

from lc_rec.beauty_history_attention.identity import sha
from lc_rec.beauty_history_attention.prediction_store import CONDITIONS, SPEC
from lc_rec.beauty_llama_ed import pipeline
from lc_rec.beauty_llama_ed.formal_budget import job_id, request_digest
from lc_rec.shuffle_v2.core import canonical_sha256

ROOT = Path.cwd()
ED = ROOT / "lc_rec/beauty_llama_ed"
COMMIT = ROOT.name
ASSETS = {"isolated": {"sha256": "d" * 64}}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n").encode())


def files(root):
    return {str(path.relative_to(root)): {"bytes": path.stat().st_size, "sha256": sha(path)}
            for path in sorted(root.rglob("*")) if path.is_file()}


def marker(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"Isolated data fixture. No real prediction or processed checkpoint.\n")


def training_product(training):
    validations = []
    for epoch, loss in enumerate((8.0, 7.0, 7.0, 9.0), start=1):
        cursor = epoch * 16428
        validations.append(dict(epoch=epoch, cursor=cursor, updates=cursor // 8, pending=cursor % 8,
                                raw_rows=44726, valid_rows=44726, batches=5591, last_true_rows=6, padded_rows=2,
                                loss=loss, token_mean_times_genuine_rows=loss * 44726))
    selected = training / "selection-epoch-2.pt"
    marker(selected)
    state = dict(scope="formal", updates=8214, best=validations[1], evaluations=validations,
                 selected_file=selected.name, selected_sha256=sha(selected), binding=dict(
                    scope="formal", source_commit=COMMIT, config_sha=sha(ED / "config.json"),
                    base_config_sha=sha(ROOT / "lc_rec/beauty_history_attention/config_causal.json"),
                    assets=ASSETS, plan_sha="a" * 64, per_epoch=16428, validation_limit=44726))
    write(training / "complete.json", state)
    return state


def generation_product(output):
    root, training = output / "generation", output / "training"
    training_receipt = json.loads((training / "complete.json").read_bytes())
    binding = dict(selection=training_receipt["selected_sha256"], training=training_receipt["binding"],
                   commit=COMMIT, scope="formal")
    assignment = list(range(22363))  # Exercise the real dispatcher population check, not model scoring.
    write(root / SPEC, dict(schema=1, binding=binding, assignment=assignment))
    marker(root / "generation-runtime.json")
    final = root / "final"
    for condition in CONDITIONS:
        marker(final / condition / "predictions.rank0.jsonl")
        marker(final / condition / "rank0.json")
    write(final / "generation.json", dict(status="PASS", scope="formal", assigned_users=len(assignment),
                                         assignment_sha256=canonical_sha256(assignment), prediction_binding=binding))
    write(final / "completion.json", dict(schema=1, spec_sha256=sha(root / SPEC),
                                         files=files(final), runtime_sha256=sha(root / "generation-runtime.json")))


def cpu_product(output, name):
    folder = output / name
    if name == "metrics":
        generation = output / "generation/final"
        binding = json.loads((generation / "generation.json").read_bytes())["prediction_binding"]
        summary = dict(status="PASS", scope="formal", users_per_condition=22363, conditions=list(CONDITIONS),
                       prediction_binding=binding, inputs={"generation_completion": {
                           "sha256": sha(generation / "completion.json")}})
        names = ("arrays.npz", "metrics.csv", "per_user.csv")
    else:
        summary = dict(status="PASS", users=22363, data={"ED_metric_completion": {
            "sha256": sha(output / "metrics/completion.json")}})
        names = ("draws.npz", "metrics.csv", "main_item_table.csv", "effects.csv")
    for name in names:
        marker(folder / name)
    write(folder / "summary.json", summary)
    write(folder / "completion.json", {"files": files(folder)})


def stage_args(output, stage, attempt=1, *, timeout=None):
    phase_seconds = {"train": 216000} if stage == "train" else {
        "generate": 172800, "independent_metrics": 600, "comparisons": 600}
    return argparse.Namespace(scope="formal", stage=stage, source_commit=COMMIT, output=output, attempt=attempt,
                              config=ED / "config.json", formal_gate=None, formal_gate_sha256=None,
                              budget={"phase_seconds": phase_seconds,
                                      "timeout_seconds": timeout or (219600 if stage == "train" else 176400)})


def dispatch_as_runner(jobs, args, *, tamper_selection=False, tamper_gpu=False):
    identifier = job_id(args.output, args.stage, args.attempt)
    instance = jobs / identifier
    instance.mkdir()
    plan = args.output / "chain/plan.json"
    argv = [sys.executable, "-B", "-m", "lc_rec.beauty_llama_ed.pipeline", "--stage", args.stage,
            "--attempt", str(args.attempt), "--output", str(args.output), "--scope", args.scope,
            "--source-commit", args.source_commit, "--config", str(args.config), "--budget", json.dumps(args.budget)]
    inputs = [{'path': str(plan), 'sha256': sha(plan)}]
    if args.stage == "evaluation":
        selection = args.output / "training/complete.json"
        inputs.append({'path': str(selection), 'sha256': "b" * 64 if tamper_selection else sha(selection)})
    spec = dict(job_id=identifier, argv=argv, inputs=inputs, timeout_seconds=args.budget["timeout_seconds"],
                capture_version=args.source_commit, cwd=str(ROOT),
                env={"BEAUTY_ED_SCOPE": args.scope, "CUDA_VISIBLE_DEVICES": "TAMPERED" if tamper_gpu else "ISOLATED"})
    write(instance / "request.json", spec)
    write(instance / "accepted.json", {"request_sha256": request_digest(spec)})
    write(instance / "status.json", dict(status="RUNNING", job_id=identifier,
                                         started_at=datetime.now(timezone.utc).isoformat()))
    with patch.dict(os.environ, {"GRID_JOB_ID": identifier, "GRID_JOB_DIR": str(instance)}):
        with patch.object(sys, "argv", [pipeline.__file__, *argv[4:]]):
            pipeline.pipeline(args)


def audit():
    with tempfile.TemporaryDirectory(prefix="ed-nonauthor-dispatch-") as name, ExitStack() as patches:
        folder = Path(name)
        output = folder / "valid"
        output.mkdir()
        (folder / "gpu-root").mkdir()
        jobs = folder / "jobs"
        jobs.mkdir()
        write(output / "chain/plan.json", {"isolated": True})
        seen = []
        fail = None
        def dispatch(module, values, timeout, reserve, journal, *, cpu=False):
            assert reserve == 8 * 1024**3
            assert (module in {"independent_metrics", "comparisons"}) == cpu
            values = list(map(str, values))
            def value(option):
                return Path(values[values.index(option) + 1])
            seen.append({"module": module, "argv": values, "cpu": cpu, "timeout": timeout})
            if module == "train":
                assert value("--output") == output / "training" and "--resume" not in values
                training_product(value("--output"))
            elif module == "generate":
                assert value("--training") == output / "training" and value("--output") == output / "generation"
                generation_product(output)
            elif module == "independent_metrics":
                assert value("--predictions") == output / "generation"
                assert value("--output") == output / "metrics"
                if fail == module:
                    value("--output").mkdir()
                    marker(value("--output") / "partial.fixture")
                    raise pipeline.PhaseExit(124, "isolated bounded interruption")
                cpu_product(output, "metrics")
            elif module == "comparisons":
                assert value("--metrics") == output / "metrics"
                assert value("--output") == output / "comparison"
                cpu_product(output, "comparison")
            else:
                raise AssertionError(f"unexpected dispatched phase {module}")

        patches.enter_context(patch.dict(os.environ, {
            "GRID_JOB_ID": "isolated-dispatch-only", "BEAUTY_ED_SCOPE": "formal", "CUDA_VISIBLE_DEVICES": "ISOLATED"
        }))
        patches.enter_context(patch.object(pipeline, "RUNNER_JOBS", jobs))
        patches.enter_context(patch.object(pipeline, "formal_gate", return_value="isolated gate stub"))
        patches.enter_context(patch.object(pipeline, "verify_assets", return_value=ASSETS))
        patches.enter_context(patch.object(pipeline, "GPU_IDS", {"ISOLATED": 1}))
        patches.enter_context(patch.object(pipeline, "BEAUTY_ROOT", folder / "gpu-root"))
        patches.enter_context(patch.object(pipeline, "resources", return_value={"gpu": [1, 2, 3, 4, 0], "compute": []}))
        patches.enter_context(patch.object(pipeline, "start_phase", side_effect=dispatch))

        dispatch_as_runner(jobs, stage_args(output, "train"))
        assert len(seen) == 1 and seen[0]["timeout"] == 216000
        assert not (output / "complete.json").exists()

        fail = "independent_metrics"
        interrupted = stage_args(output, "evaluation")
        try:
            dispatch_as_runner(jobs, interrupted)
        except pipeline.PhaseExit as error:
            assert error.code == 124
        else:
            raise AssertionError("interrupted fixture became complete")
        assert not (output / "complete.json").exists()
        assert [x["module"] for x in seen] == ["train", "generate", "independent_metrics"]
        assert seen[1]["timeout"] == 172800 and seen[2]["timeout"] == 600

        fail = None
        resumed = stage_args(output, "evaluation", 2, timeout=150_000)
        resumed.budget["phase_seconds"]["independent_metrics"] = 550
        dispatch_as_runner(jobs, resumed)
        assert [x["module"] for x in seen] == [
            "train", "generate", "independent_metrics", "independent_metrics", "comparisons"]
        assert seen[3]["timeout"] == 550 and seen[4]["timeout"] == 600
        assert (output / "pipeline-evaluation-attempt-2/incomplete-metrics/partial.fixture").is_file()
        receipt = json.loads((output / "complete.json").read_bytes())
        assert receipt["status"] == "COMPLETE"
        assert all(receipt[name] == sha(output / file) for name, file in (
            ("train", "training/complete.json"), ("generation", "generation/final/completion.json"),
            ("metrics", "metrics/completion.json"), ("comparison", "comparison/completion.json")))

        generation_summary = output / "generation/final/generation.json"
        with generation_summary.open("ab") as stream:
            stream.write(b" ")
        try:
            dispatch_as_runner(jobs, stage_args(output, "evaluation", 3))
        except ValueError as error:
            integrity = str(error)
            assert "published prediction changed" in integrity
        else:
            raise AssertionError("tampered completed result accepted")
        assert len(seen) == 5
        try:
            dispatch_as_runner(jobs, stage_args(output, "evaluation", 4), tamper_selection=True)
        except ValueError as error:
            selection_drift = str(error)
            assert "immutable selection" in selection_drift
        else:
            raise AssertionError("mismatched runner selection accepted")
        foreign = stage_args(output, "evaluation", 5)
        foreign.config = folder / "config-attacker-fixture.json"
        foreign.config.write_bytes((ED / "config.json").read_bytes())
        try:
            dispatch_as_runner(jobs, foreign)
        except ValueError as error:
            config_drift = str(error)
            assert "exact frozen snapshot and recipe" in config_drift
        else:
            raise AssertionError("accepted external config even though its file location did not match the frozen recipe")
        try:
            dispatch_as_runner(jobs, stage_args(output, "evaluation", 6), tamper_gpu=True)
        except ValueError as error:
            gpu_drift = str(error)
            assert "worker differs" in gpu_drift
        else:
            raise AssertionError("accepted wrong CUDA_VISIBLE_DEVICES even though receiver digest matched")
        print(json.dumps({"fixture_only": True, "stage_invocations": seen, "completed_receipt": receipt,
                          "existing_generation_reused": True, "incomplete_metrics_isolated": True,
                          "result_drift_rejected": integrity, "runner_selection_drift_rejected": selection_drift,
                          "runner_config_drift_rejected": config_drift, "runner_gpu_drift_rejected": gpu_drift,
                          "formal_submissions": 0}, indent=2))


if __name__ == "__main__":
    audit()
