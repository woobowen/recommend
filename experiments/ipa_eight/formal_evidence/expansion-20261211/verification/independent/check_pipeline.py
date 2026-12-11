"""Exercise real phase subprocesses and stage recovery using only CPU fixtures."""
import hashlib
import json
from pathlib import Path
import os
import sys
import tempfile
from unittest.mock import patch

from experiments.ipa_eight import formal_llama, formal_matrix

COMMIT = "6" * 40
FIXTURE_DIR = Path(__file__).parent


def bytes_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config_for(method):
    item = next(job for job in formal_matrix.build()["jobs"]
                if job["family"] == "llama" and job["method"] == method)
    config = formal_llama.effective_config(dict(item, commit=COMMIT))
    config["assets"]["python"] = sys.executable
    return config


with tempfile.TemporaryDirectory(prefix="ipa-independent-pipeline-") as temporary:
    target = Path(temporary)
    first = target / "attempt-001"
    retry = target / "attempt-002"
    invalid = target / "attempt-003"
    for folder in (first, retry, invalid):
        folder.mkdir()
    (first / "pipeline.lock").touch()
    subject = config_for("QU")
    with (
        patch.object(formal_llama, "WORKER_MODULE", "independent_stage_fixture"),
        patch.dict(os.environ, {"PYTHONPATH": str(FIXTURE_DIR),
                                "IPA_INDEPENDENT_FIXTURE_FAIL": "validation:128"}),
    ):
        try:
            formal_llama.Pipeline(first, subject, supervised=False).run()
        except formal_llama.PhaseProcessError as error:
            assert error.exit_code == 37 and error.kind == "WORKER_FAILURE"
        else:
            raise AssertionError("real subprocess exit code 37 was swallowed")
        stage_exit = json.loads((first / "stages/validation-000128/stage_exit.json").read_bytes())
        assert stage_exit["exit_code"] == 37 and stage_exit["timed_out"] is False
        assert not (first / "result.json").exists()
        # Reproduce crash after an exited, committed worker but before its receipt
        # entered pipeline.json. Only this isolated CPU fixture file is modified.
        pipeline = first / "pipeline.json"
        record = json.loads(pipeline.read_bytes())
        assert set(record["stages"]) == {"train-000064", "validation-000064", "train-000128"}
        recovery = record["stages"].pop("train-000128")
        assert recovery["windows_consumed"] == 512
        formal_llama.atomic_json(pipeline, record)
        before = bytes_sha(pipeline)
        del os.environ["IPA_INDEPENDENT_FIXTURE_FAIL"]
        resumed = formal_llama.Pipeline(retry, subject, first, supervised=False)
        result = resumed.run()
        assert bytes_sha(pipeline) == before
        assert not (retry / "stages/train-000128").exists()
        reused = dict(resumed.record["stages"]["train-000128"])
        provenance = reused.pop("adopted_from")
        assert reused == recovery
        assert Path(provenance["stage_exit"]).is_relative_to(first)
        assert Path(provenance["stage_receipt"]).is_relative_to(first)
        assert result["updates"] == 384 and result["training_windows"] == 1536
        assert len(result["selected"]["validations"]) == 6
        assert result["selected"]["best"]["step"] == 64
        assert set(result["test"]) == {"Normal", "S2", "S3a", "S3b", "S4"}
        assert result["method"] == "QU" and result["source_commit"] == COMMIT
        try:
            formal_llama.Pipeline(invalid, config_for("Beam-QU"), first, supervised=False)
        except ValueError:
            pass
        else:
            raise AssertionError("different method accepted predecessor state")
        print(json.dumps({
            "scope": "real CPU subprocess exit, durability and recovery with synthetic outputs",
            "failed_phase": stage_exit["request"]["phase"],
            "failed_step": stage_exit["request"]["step"],
            "actual_failure_exit_code": stage_exit["exit_code"],
            "committed_legacy_receipts_reused": 2,
            "exited_stage_recovered_without_reexecution": "train-000128",
            "all_formal_axes_present_in_fixture": [6, 6, 5],
            "old_fixture_bytes_preserved": True,
            "best_fixture_checkpoint_step": result["selected"]["best"]["step"],
            "cross_method_restore_rejected": True,
        }, indent=2))
