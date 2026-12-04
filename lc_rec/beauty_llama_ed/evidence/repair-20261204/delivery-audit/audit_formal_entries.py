"""Read-only formal dry-runs and fail-closed CPU negative controls.

No runner submit is ever executed. Submit-like args are exercised only inside
this process after trapping runner, resource checks and all output writers.
No torch/model import or GPU operation is required or permitted by this audit.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, reason):
    if not ok:
        raise AssertionError(reason)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--commit', required=True)
    ap.add_argument('--records', type=Path, required=True)
    cfg = ap.parse_args()
    root = Path.cwd()
    require(root.name == cfg.commit, 'run inside the real fixed snapshot')
    require(not cfg.records.exists(), 'audit records must use a fresh directory')
    cfg.records.mkdir(mode=0o700)
    os.environ.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    # Script lives outside the frozen tree; bind imports explicitly to cwd.
    sys.path.insert(0, str(root))
    from lc_rec.beauty_llama_ed import launch, pipeline
    require(launch.ROOT == root and pipeline.HERE.parents[1] == root, 'imported another snapshot')
    require('torch' not in sys.modules, 'CPU stdlib audit imported torch unexpectedly')
    formal_output = root.parents[1] / ('never-submitted-audit-'+cfg.commit[:12])
    require(not formal_output.exists(), 'negative-control output already exists')
    all_results = {}
    for stage in ('train', 'evaluation'):
        argv = [sys.executable, '-B', '-m', 'lc_rec.beauty_llama_ed.launch', 'formal',
                '--scope', 'formal', '--stage', stage, '--commit', cfg.commit,
                '--gpu', 'GPU-59cac3bd-3645-668b-79c8-839e0d878893',
                '--output', str(formal_output), '--attempt', '1']
        require('--submit' not in argv, 'dry-run must never submit')
        result = subprocess.run(argv, cwd=root, capture_output=True, text=True,
                                env=os.environ.copy(), timeout=90)
        (cfg.records/f'{stage}.dry-run.request.json').write_text(result.stdout)
        (cfg.records/f'{stage}.dry-run.stderr').write_text(result.stderr)
        require(result.returncode == 0, ('dry-run failed', stage, result.stderr))
        spec = json.loads(result.stdout)
        gate = json.loads(result.stderr)['formal_execution_gate']
        require(gate['status'] == 'PENDING', 'missing approval was not reported pending')
        require(spec['capture_version'] == cfg.commit and spec['cwd'] == str(root)
                and spec['argv'][-2:] == ['--stage', stage], 'dry-run source/stage binding')
        require(spec['timeout_seconds'] == {'train':212400, 'evaluation':169200}[stage],
                'approved stage timeout changed')
        require(not formal_output.exists() and not (launch.RUNNER_JOBS/spec['job_id']).exists(),
                'dry-run wrote a formal output or runner job')
        all_results[stage] = dict(argv=argv, dry_run_exit=0, gate=gate, job_id=spec['job_id'],
                                 timeout_seconds=spec['timeout_seconds'], runner_job_exists=False,
                                 formal_output_exists=False)

    trapped = []
    def forbidden(*args, **kwargs):
        trapped.append(dict(args=repr(args), kwargs=repr(kwargs)))
        raise AssertionError('forbidden submit/write/resource action was reached')
    launch.runner = forbidden
    launch.resources = forbidden
    launch.atomically_write_json = forbidden
    pipeline.resources = forbidden
    pipeline.atomically_write_json = forbidden
    pipeline.subprocess.Popen = forbidden

    for stage in ('train', 'evaluation'):
        args = SimpleNamespace(phase='formal', scope='formal', stage=stage,
            commit=cfg.commit, gpu='GPU-59cac3bd-3645-668b-79c8-839e0d878893',
            output=formal_output, attempt=1, assignment=None, formal_gate=None,
            formal_gate_sha256=None, submit=True)
        for entry in ('launch.request', 'launch.main', 'pipeline.pipeline'):
            stdout, stderr = StringIO(), StringIO()
            rejected = None
            original_argv = sys.argv
            try:
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    if entry == 'launch.request':
                        launch.request(args)
                    elif entry == 'launch.main':
                        sys.argv = ['launch.py', 'formal', '--scope', 'formal', '--stage', stage,
                                    '--commit', cfg.commit, '--gpu', args.gpu, '--output', str(formal_output),
                                    '--attempt', '1', '--submit']
                        launch.main()
                    else:
                        os.environ.update(BEAUTY_ED_SCOPE='formal', GRID_JOB_ID='AUDIT_ONLY_NO_RUNNER')
                        pipeline.pipeline(SimpleNamespace(scope='formal', source_commit=cfg.commit,
                            stage=stage, output=formal_output, attempt=1,
                            formal_gate=None, formal_gate_sha256=None))
            except ValueError as error:
                rejected = str(error)
            finally:
                sys.argv = original_argv
            require(rejected and rejected.startswith('formal execution gate rejected:'),
                    ('expected exact missing-gate rejection', entry, rejected))
            require(not trapped and not formal_output.exists(), 'negative control reached forbidden side effects')
            require(not (launch.RUNNER_JOBS/all_results[stage]['job_id']).exists(), 'negative control wrote a job')
            name = f'{stage}.{entry}.negative'
            (cfg.records/(name+'.stdout')).write_text(stdout.getvalue())
            (cfg.records/(name+'.stderr')).write_text(stderr.getvalue())
            all_results[stage].setdefault('negative_controls', {})[entry] = dict(
                rejection=rejected, forbidden_calls=0, formal_output_exists=False, runner_job_exists=False)
    require('torch' not in sys.modules, 'audit imported torch unexpectedly')
    report = dict(status='PASS_FORMAL_DRY_RUN_AND_MISSING_GATE_NEGATIVE_CONTROLS',
        source_commit=cfg.commit, source_manifest_sha256=sha(root/'SOURCE.sha256'),
        files={str(p.relative_to(root)):sha(p) for p in (root/'lc_rec/beauty_llama_ed/launch.py',
            root/'lc_rec/beauty_llama_ed/pipeline.py', root/'lc_rec/beauty_llama_ed/formal_gate.py',
            root/'lc_rec/beauty_llama_ed/formal_limits.json')},
        python=sys.executable, cwd=str(root), stages=all_results, torch_imported=False,
        runner_submit_calls=0, gpu_operations=0,
        limitations=['Readiness/web/formal authorization are genuinely pending.',
                     'No actual formal task, model load, successful-authority chain or final runtime budget is certified here.',
                     'Gate module was authored by this agent; this is author validation of gate plus independent readback of parent integration.'])
    (cfg.records/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
