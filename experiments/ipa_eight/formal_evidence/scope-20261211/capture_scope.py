"""Read campaign scope, coordinator, worker progress and guards via Windows OpenSSH."""
import argparse
import json
from pathlib import Path

from experiments.experiment_e.server import JOB_ROOT, ssh
from experiments.ipa_eight.formal_dispatch import DATA


REMOTE = r"""
from hashlib import sha256
from pathlib import Path
import json
import os
import sys

from experiments.ipa_eight.formal_dispatch import read, utc
from experiments.ipa_eight.formal_observe import observe, tail
from experiments.ipa_eight.formal_scope import allows, read_scope
from experiments.ipa_eight.formal_server import CAMPAIGN

handoff_job = sys.argv[1]
before = read(CAMPAIGN / 'queue.json')
observation = observe(before['job_id'], active_only=True)
queue = observation['queue']
if before['job_id'] != queue['job_id']:
    observation = observe(queue['job_id'], active_only=True)
    queue = observation['queue']
matrix_path = CAMPAIGN / 'matrix.json'
matrix = read(matrix_path)
matrix_guard = matrix.pop('execution_scope_required', None)
policy = read_scope(CAMPAIGN, matrix)
jobs = {job['id']: job for job in matrix['jobs']}
deferred = {}
for name, job in jobs.items():
    if allows(policy, job):
        continue
    root = CAMPAIGN / 'jobs' / name
    info = root.lstat()
    deferred[name] = {'lifecycle_state': queue['jobs'][name]['state'],
                      'dispatch_eligibility': queue['jobs'][name].get('dispatch_eligibility'),
                      'attempts': len(queue['jobs'][name]['attempts']),
                      'actual_entries': sorted(file.name for file in root.iterdir()),
                      'device': info.st_dev, 'inode': info.st_ino, 'mode': oct(info.st_mode & 0o777),
                      'write_access': os.access(root, os.W_OK)}
stage_evidence = {}
for name, entry in queue['jobs'].items():
    if entry['state'] != 'ACTIVE':
        continue
    out = Path(entry['attempts'][-1]['path'])
    sample = {}
    for relative in ('job.json', 'effective.json', 'resume.json', 'result.json'):
        path = out / relative
        if path.is_file():
            raw = path.read_bytes()
            sample[relative] = {'path': str(path), 'sha256': sha256(raw).hexdigest(),
                                'size': len(raw)}
            if '--with-configs' in sys.argv or relative != 'effective.json':
                sample[relative]['content'] = json.loads(raw)
    state = read(out / 'status.json', {})
    if state.get('stage_dir'):
        stage = Path(state['stage_dir'])
        sample['active_stage_worker'] = read(stage / 'worker_progress.json')
        condition = state.get('condition') or 'Normal'
        prediction = tail(stage / 'native' / condition / 'predictions.jsonl', 1)
        if prediction and prediction['raw_complete_lines']:
            sample['last_native_row'] = {
                'path': prediction['file'], 'bytes': prediction['bytes_at_capture'],
                'row_index': json.loads(prediction['raw_complete_lines'][-1])['row_idx'],
            }
    stage_evidence[name] = sample
observation.update(
    persisted_execution_scope=policy, campaign_matrix_execution_scope_required=matrix_guard,
    campaign_matrix_file_sha256=sha256(matrix_path.read_bytes()).hexdigest(),
    research_cells=len(jobs), allowed_count=len(jobs)-len(deferred), deferred=deferred,
    last_handoff_events=tail(CAMPAIGN / 'cutover' / 'execution-scope-handoff.jsonl', 30),
    handoff_receipt=read(CAMPAIGN / 'cutover' / 'execution-scope-handoff.json'),
    staged_runner=read(Path(sys.argv[2], handoff_job, 'status.json')),
    captured_worker_files=stage_evidence, added_readback_at=utc(),
)
print(json.dumps(observation, indent=2, allow_nan=False))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commit")
    parser.add_argument("handoff_job")
    parser.add_argument("file", type=Path)
    parser.add_argument("--with-configs", action="store_true")
    args = parser.parse_args()
    release = DATA / "releases" / args.commit
    wrapper = 'set -eu; cd "$1"; shift; exec /usr/bin/python3 -B -c "$@"'
    flags = ["--with-configs"] if args.with_configs else []
    raw = ssh(["bash", "-c", wrapper, "scope-readback", release, REMOTE, args.handoff_job, JOB_ROOT, *flags])
    snapshot = json.loads(raw)
    temporary = args.file.with_suffix(".partial")
    temporary.write_text(raw, encoding="utf-8")
    temporary.replace(args.file)
    print(snapshot["started_capture_at"], snapshot["queue"]["job_id"], len(snapshot["deferred"]),
          snapshot["staged_runner"]["status"])


if __name__ == "__main__":
    main()
