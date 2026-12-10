"""Exercise durable worker claims and cleanup with real CPU subprocesses and simulated GPU input."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from . import formal_dispatch as dispatch
from .formal_matrix import build

COMMIT = "acbd1234" * 5
WORKER = """
import json
from pathlib import Path
import sys
out = Path(sys.argv[1])
job = json.loads((out / 'job.json').read_text())
(out / 'progress.json').write_text(json.dumps({'scope': 'fixture', 'step': 0}))
(out / 'result.json').write_text(json.dumps({'id':job['id'], 'status':'COMPLETE'}))
"""


def check(root):
    plan = build()
    queue = dispatch.Queue(plan, root, COMMIT, 0.05, None)
    lock_root = root / "locks"
    lock_root.mkdir()
    for gpu in dispatch.DEVICES:
        (lock_root / f"{gpu}.lock").touch()
    with patch.object(dispatch, "LOCKS", lock_root):
        assert queue.take_lease(dispatch.GPU1)
        first = queue.select_grid(time.monotonic())
        with patch.object(queue, "worker_argv",
                          side_effect=lambda job, path: [sys.executable, "-c", WORKER, str(path)]):
            queue.launch(first, dispatch.GPU1, time.monotonic())
            worker = queue.children[first["id"]]
            assert worker.process.wait(timeout=10) == 0
            queue.reap(time.monotonic())
            entry = queue.state["jobs"][first["id"]]
            assert not queue.children and entry["state"] == "COMPLETE"
            assert entry["attempts"][0]["exit_code"] == 0
            assert Path(entry["attempts"][0]["path"], "job.json").is_file()
            assert queue.select_grid(time.monotonic())["id"] == "grid-instruments-ed-42-pu"
        queue.devices[dispatch.GPU1].lease.close()
    try:
        dispatch.Queue(plan, root, COMMIT, 0.05, None)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Queue recreated with an already claimed durable output")
    return {"fixture_cases": ["actual marked CPU child", "atomic spec and claim", "terminal receipt",
                              "automatic next job", "existing queue refused"], "formal_updates": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detached", action="store_true")
    args = parser.parse_args()
    if args.detached:
        result = Path(os.environ["GRID_JOB_DIR"]) / "output"
        root = result / "fixture"
        root.mkdir()
        dispatch.atomic(result / "fixture-start.json", {"at": dispatch.utc(), "pid": os.getpid()})
        time.sleep(22)
        dispatch.atomic(result / "fixture-result.json", check(root))
    else:
        with TemporaryDirectory() as path:
            print(json.dumps(check(Path(path)), indent=2))


if __name__ == "__main__":
    main()
