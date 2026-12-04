"""Exercise production start_phase with real isolated CPU subprocesses only."""
import json
import os
from pathlib import Path
import tempfile
import time

from lc_rec.beauty_llama_ed import pipeline


def invoke(root, name, timeout, reserve=0):
    folder = root / name
    folder.mkdir()
    before = time.monotonic()
    phase_exit = None
    try:
        pipeline.start_phase(name, [folder], timeout, reserve, folder, cpu=True)
    except pipeline.PhaseExit as error:
        phase_exit = error.code
    receipt = json.loads((folder / f"{name}.json").read_bytes())
    assert receipt["device"] == ""
    assert receipt["job_id"] == "isolated-test-only"
    assert receipt["limit"] == timeout
    assert receipt["elapsed"] <= time.monotonic() - before + 0.02
    return phase_exit, receipt, folder


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES="ISOLATED-NO-GPU", GRID_JOB_ID="isolated-test-only")
    with tempfile.TemporaryDirectory(prefix="ed-nonauthor-phase-fixture-") as name:
        root = Path(name)
        package = root / "phase_isolated"
        package.mkdir()
        pipeline.PACKAGE = package.name
        os.environ["PYTHONPATH"] = str(root)
        body = "import os, sys, time\nfrom pathlib import Path\nassert os.environ['CUDA_VISIBLE_DEVICES'] == ''\n"
        for module, implementation in {
            "success": "sys.exit(0)\n",
            "nonzero": "sys.exit(127)\n",
            "timeout": "time.sleep(2)\nPath(sys.argv[1], 'SHOULD_NOT_EXIST').touch()\n",
            "disk": "time.sleep(2)\nPath(sys.argv[1], 'SHOULD_NOT_EXIST').touch()\n",
        }.items():
            (package / f"{module}.py").write_text(body + implementation)
        core = root / "complete-checkpoint"
        core.write_bytes(b"Previously committed fixture checkpoint\n")
        success, success_journal, _ = invoke(root, "success", 2)
        assert success is None and success_journal["exit_code"] == 0
        failure, failed_journal, _ = invoke(root, "nonzero", 2)
        assert failure == 127 and failed_journal["exit_code"] == 127 and failed_journal["phase_exit"] == 127
        deadline, timeout_journal, where = invoke(root, "timeout", 0.2)
        assert deadline == 124 and timeout_journal["phase_exit"] == 124 and timeout_journal["exit_code"] != 0
        assert 0.2 <= timeout_journal["elapsed"] < 2 and not (where / "SHOULD_NOT_EXIST").exists()
        disk, disk_journal, where = invoke(root, "disk", 2, reserve=2**70)
        assert disk == 75 and disk_journal["phase_exit"] == 75 and disk_journal["exit_code"] != 0
        assert not (where / "SHOULD_NOT_EXIST").exists()
        assert core.read_bytes() == b"Previously committed fixture checkpoint\n"
        print(json.dumps({"successful_child": success_journal, "exit_127_propagated": failed_journal,
                          "deadline_exit_124_propagated": timeout_journal, "disk_exit_75_propagated": disk_journal,
                          "committed_checkpoint_unchanged": True, "formal_submission": False}, indent=2))


if __name__ == "__main__":
    main()
