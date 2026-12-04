"""Exercise real subprocess failure propagation through final pipeline.start_phase.

The only child is an explicitly nonexistent module. No model/GPU/formal runner
is loaded or submitted. Only this fresh audit directory is written.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def require(ok, reason):
    if not ok:
        raise AssertionError(reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--records', type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    require(root.name == args.commit, 'run inside the immutable final snapshot')
    require(not args.records.exists(), 'audit directory must be new')
    args.records.mkdir(mode=0o700)
    sys.path.insert(0, str(root))
    os.environ.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    from lc_rec.beauty_llama_ed import pipeline
    require(pipeline.HERE.parents[1] == root and 'torch' not in sys.modules, 'unexpected imported code')
    phase = '__audit_missing_phase__'
    require(not (pipeline.HERE/(phase+'.py')).exists(), 'negative-control phase unexpectedly exists')
    error = None
    saved_fds = {fd:os.dup(fd) for fd in (1,2)}
    try:
        with (args.records/'child.stdout').open('wb') as stdout, (args.records/'child.stderr').open('wb') as stderr:
            os.dup2(stdout.fileno(), 1)
            os.dup2(stderr.fileno(), 2)
            try:
                pipeline.start_phase(phase, [], timeout=30, reserve=0, folder=args.records, cpu=True)
            except ValueError as caught:
                error = str(caught)
    finally:
        for fd, saved in saved_fds.items():
            os.dup2(saved, fd)
            os.close(saved)
    record = json.loads((args.records/(phase+'.json')).read_text())
    require(error == f'phase {phase} exited 1', ('unexpected failure', error))
    require(record['exit_code'] == 1 and record['elapsed'] > 0 and record['error'].startswith('ValueError('),
            'actual failure not durably recorded')
    require(record['device'] == '' and record['argv'] == [sys.executable,'-B','-m',
        'lc_rec.beauty_llama_ed.'+phase], 'wrong child invocation or GPU visibility')
    require('No module named lc_rec.beauty_llama_ed.'+phase in (args.records/'child.stderr').read_text(),
            'missing real Python module-not-found stderr')
    require(not any(p.name.lower() in ('complete.json','completion.json') for p in args.records.rglob('*')),
            'failure was marked complete')
    require('torch' not in sys.modules, 'torch imported by audit')
    summary = dict(status='PASS_REAL_SUBPROCESS_FAILURE_PROPAGATION', source_commit=args.commit,
        pipeline_sha256=hashlib.sha256(Path(pipeline.__file__).read_bytes()).hexdigest(),
        source_manifest_sha256=hashlib.sha256((root/'SOURCE.sha256').read_bytes()).hexdigest(),
        call=dict(function='pipeline.start_phase', module=phase, phase_args=[], timeout=30, reserve=0, cpu=True),
        script_argv=sys.argv, record=record, observed_exception=error, complete_exists=False,
        torch_imported=False, model_loads=0, gpu_operations=0, formal_submits=0,
        limitations=['Only a nonzero child exit was tested; timeout, signals and full formal chain were not run.'])
    (args.records/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
