"""Isolated CPU fixtures for formal budget, approval, timeout and selection controls."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from lc_rec.beauty_llama_ed import formal_budget as budget, formal_gate as gate, pipeline
from lc_rec.beauty_history_attention.identity import sha

HERE = Path.cwd() / "lc_rec/beauty_llama_ed"
CLIPS = None
OLD = None


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return {"path": str(path), "sha256": sha(path)}


def iso(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


class Controls(unittest.TestCase):
    def setUp(self):
        sandbox = TemporaryDirectory(prefix="ed-closeout-test-")
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        self.output = self.root / "formal-fixture"
        self.jobs = self.root / "jobs"
        self.limits = budget.limits_at(HERE / "formal_limits.json")
        self.now = 1000

    def history(self, stage, index, seconds, *, status="TIMED_OUT", **overrides):
        ident = budget.job_id(self.output, stage, index)
        request = dict(job_id=ident, capture_version="fixture", argv=["--output", str(self.output)])
        write(self.jobs / ident / "request.json", request)
        record = dict(job_id=ident, status=status, started_at=iso(self.now), ended_at=iso(self.now+seconds),
                      cleanup_verified=True, worker_alive=False, supervisor_alive=False, workgroup_live=False,
                      request_sha256=budget.request_digest(request))
        write(self.jobs / ident / "observed.json", record | overrides)

    def timing(self, stage, attempt, phase, start, **values):
        write(self.output / f"pipeline-{stage}-attempt-{attempt}" / f"{phase}.json",
              dict(job_id=budget.job_id(self.output, stage, attempt), utc=self.now + start) | values)

    def account(self, stage, attempt):
        return budget.account(stage, attempt, self.output, self.limits, jobs=self.jobs,
                              query=lambda p: json.loads((p / "observed.json").read_text()), commit="fixture")

    def test_first_attempt_and_cpu_envelope(self):
        train = self.account("train", 1)
        evaluate = self.account("evaluation", 1)
        self.assertEqual((train["timeout_seconds"], evaluate["timeout_seconds"]), (219600, 176400))
        self.assertEqual(train["phase_seconds"], {"train": 216000})
        self.assertEqual(evaluate["phase_seconds"], {"generate": 172800, "independent_metrics": 600, "comparisons": 600})
        self.assertEqual(evaluate["cpu_reserve_seconds"], 1200)
        self.assertEqual(self.limits["chain_seconds"], 396000)

    def test_wall_and_each_stage_ledgers(self):
        self.history("train", 1, 100.2)
        self.timing("train", 1, "train", 10, elapsed=80.2)
        self.assertEqual(self.account("train", 2)["phase_seconds"]["train"], 216000 - 81)
        self.history("train", 2, 150, status="SUCCEEDED")
        self.history("evaluation", 1, 800)
        self.timing("evaluation", 1, "generate", 20, elapsed=640)
        self.timing("evaluation", 1, "independent_metrics", 700)  # killed before final journal write
        remaining = self.account("evaluation", 2)
        self.assertEqual(remaining["timeout_seconds"], 176400-800)
        self.assertEqual(remaining["phase_seconds"], {"generate": 172160, "independent_metrics": 500, "comparisons": 600})
        self.assertAlmostEqual(remaining["prior_stage_wall_seconds"]["train"], 250.2)
        self.assertEqual(remaining["prior_stage_wall_seconds"]["evaluation"], 800)
        self.assertEqual(len(remaining["prior_attempts"]), 3)

    def test_chain_budget_never_lends_from_other_stage(self):
        self.history("train", 1, 219610, status="SUCCEEDED")
        self.assertEqual(self.account("evaluation", 1)["timeout_seconds"], 176390)
        self.history("evaluation", 1, 175200)
        with self.assertRaisesRegex(ValueError, "budget exhausted"):
            self.account("evaluation", 2)

    def test_exhausted_internal_no_submission_and_complete_can_revalidate(self):
        self.history("train", 1, 216100)
        self.timing("train", 1, "train", 5, elapsed=216000)
        with self.assertRaisesRegex(ValueError, "budget exhausted"):
            self.account("train", 2)
        write(self.output / "training/complete.json", {"isolated": True})
        self.assertEqual(self.account("train", 2)["phase_seconds"]["train"], 0)

    def test_lockout_for_unverified_cleanup_or_missing_prior_attempt(self):
        self.history("train", 1, 300, worker_alive=True)
        with self.assertRaisesRegex(ValueError, "process group"):
            self.account("train", 2)
        with self.assertRaisesRegex(ValueError, "consecutive"):
            self.account("train", 3)

    def test_real_subprocess_stop_timeout_and_failure_propagation(self):
        import os
        import time

        commands = ["import sys; sys.exit(19)", "import time; time.sleep(5)", "pass"]
        folder = self.root / "phase"
        folder.mkdir()
        with patch.dict(os.environ, {"GRID_JOB_ID": "isolated-fixture", "CUDA_VISIBLE_DEVICES": "fixture"}):
            real_popen = subprocess.Popen
            def launch(_args, env):
                return real_popen([sys.executable, "-c", commands.pop(0)], env=env)
            with patch.object(pipeline.subprocess, "Popen", side_effect=launch):
                with self.assertRaises(pipeline.PhaseExit) as failure:
                    pipeline.start_phase("train", [], 3, 0, folder)
                self.assertEqual(failure.exception.code, 19)
                tick = time.monotonic()
                with self.assertRaises(pipeline.PhaseExit) as timeout:
                    pipeline.start_phase("generate", [], 0.15, 0, folder)
                self.assertEqual(timeout.exception.code, 124)
                self.assertLess(time.monotonic() - tick, 2)
                pipeline.start_phase("independent_metrics", [], 3, 0, folder, cpu=True)
        result = json.loads((folder / "independent_metrics.json").read_text())
        self.assertEqual((result["exit_code"], result["device"]), (0, ""))
        self.assertEqual(json.loads((folder / "generate.json").read_text())["phase_exit"], 124)

    def test_selection_requires_true_rows_minimum_and_durable_payload(self):
        cfg = HERE / "config.json"
        training = self.output / "training"
        training.mkdir(parents=True)
        selected = training / "selection-epoch-2.pt"
        selected.write_bytes(b"fixture bytes, not a checkpoint")
        evaluations = []
        for epoch, score in enumerate([8.0, 7.0, 9.0, 7.0], start=1):
            cursor = epoch * 16428
            evaluations.append(dict(epoch=epoch, cursor=cursor, updates=cursor//8, pending=cursor%8,
                                    raw_rows=44726, valid_rows=44726, batches=5591, padded_rows=2,
                                    last_true_rows=6, loss=score, token_mean_times_genuine_rows=44726*score))
        asset_identity = {"identity": "mock verifier"}
        state = dict(scope="formal", updates=8214, evaluations=evaluations, best=evaluations[1],
                     selected_file=selected.name, selected_sha256=sha(selected),
                     binding=dict(scope="formal", source_commit="fixture", config_sha=sha(cfg),
                                  base_config_sha=sha(HERE.parent / "beauty_history_attention/config_causal.json"),
                                  assets=asset_identity, per_epoch=16428, validation_limit=44726, plan_sha="a"*64))
        path = training / "complete.json"
        write(path, state)
        with patch.object(pipeline, "verify_assets", return_value=asset_identity):
            self.assertEqual(pipeline.verify_formal_selection(self.output, cfg, "fixture"), state)
            evaluations[0]["last_true_rows"] = 8
            write(path, state)
            with self.assertRaisesRegex(ValueError, "aggregation"):
                pipeline.verify_formal_selection(self.output, cfg, "fixture")

    def test_real_preflight_bytes_and_isolated_positive_negative_gate(self):
        commit = "e"*40
        snapshot = self.root / "releases" / commit
        snapshot.mkdir(parents=True)
        manifest = self.root / "releases" / gate.OLD_COMMIT / "SOURCE.sha256"
        manifest.parent.mkdir()
        manifest.write_bytes(OLD.read_bytes())
        past, _ = gate.manifest_members(manifest)
        members = past | {k: "a"*64 for k in gate.CONTROL_REQUIRED}
        original = self.root / "repair-final-r3" / "generation" / "final"
        original.mkdir(parents=True)
        files = ("generation.json", "completion.json")
        with ZipFile(CLIPS) as package:
            for name in files:
                (original / name).write_bytes(package.read(f"results/generation/final/{name}"))
        deployment_manifest = "f"*64
        directory = self.root / "authorizations" / commit / self.output.name
        directory.mkdir(parents=True, mode=0o700)
        snap = dict(source_commit=commit, source_manifest_sha256=deployment_manifest)
        gpu = "fixture-gpu"
        exact = dict(formal_output=str(self.output), gpu_uuid=gpu)
        with patch.object(gate, "RUN_ROOT", self.root):
            equivalence = gate.preflight_equivalence(snapshot, commit, members, deployment_manifest)
            ready = write(directory / "ready.json", dict(kind="IMPLEMENTATION_READY", **snap,
                          status="PRE_FORMAL_READY_PENDING_WEB_REVIEW", preflight_equivalence=equivalence))
            review_source = write(directory / "review.json", {"fixture": True})
            review = write(directory / "review-meta.json", dict(kind="WEB_SECOND_REVIEW", **snap, status="PASS",
                           reviewer="synthetic", evidence=review_source, implementation_ready_sha256=ready["sha256"]))
            user_source = write(directory / "user.json", {"fixture": True})
            user = write(directory / "user-meta.json", dict(kind="USER_TASK_FORMAL_RUN", **snap, **exact, evidence=user_source,
                         formal_run_authorized=True, web_review_sha256=review["sha256"]))
            record = dict(schema=2, experiment="LETTER-Beauty-LLaMA-ED", **snap, **exact,
                          implementation_ready=ready, web_second_review=review, formal_authorization=user)
            def check(value=record, *, payload=members, output=self.output):
                envelope = write(directory / "gate.json", value)
                return gate.formal_gate(snapshot, commit, Path(envelope["path"]), envelope["sha256"],
                                        source=(payload, deployment_manifest), output=output, gpu=gpu, required=True)
            self.assertEqual(check()[0]["status"], "PASS")
            for missing in ("formal_authorization", "web_second_review"):
                with self.assertRaisesRegex(ValueError, "gate rejected"):
                    check({k: v for k, v in record.items() if k != missing})
            with self.assertRaisesRegex(ValueError, "binding differs"):
                check(record | {"source_manifest_sha256": "b"*64})
            with self.assertRaisesRegex(ValueError, "changed runtime dependencies"):
                check(payload=members | {gate.ED + "train.py": "c"*64})
            with self.assertRaisesRegex(ValueError, "canonical authorization directory"):
                check(output=self.root / "formal-different")
            tampered = original / "generation.json"
            tampered.write_bytes(tampered.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "proof bytes differ"):
                check()

    def test_source_manifest_rejects_modified_or_unlisted_payload(self):
        target = self.root / "lc_rec/sample.py"
        target.parent.mkdir()
        target.write_text("original")
        (self.root / "SOURCE.sha256").write_text(f"{sha(target)}  lc_rec/sample.py\n")
        self.assertEqual(gate.snapshot_files(self.root)[0]["lc_rec/sample.py"], sha(target))
        target.write_text("changed")
        with self.assertRaisesRegex(ValueError, "snapshot drift"):
            gate.snapshot_files(self.root)
        target.write_text("original")
        (target.parent / "injected.py").touch()
        with self.assertRaisesRegex(ValueError, "unmanifested"):
            gate.snapshot_files(self.root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-manifest", type=Path, required=True)
    parser.add_argument("--original-core", type=Path, required=True)
    args, rest = parser.parse_known_args()
    CLIPS, OLD = args.original_core, args.original_manifest
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
