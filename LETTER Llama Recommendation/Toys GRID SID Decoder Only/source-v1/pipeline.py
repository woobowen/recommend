"""Run both FP16 GPU pairs through preflight and the full experiment."""
import argparse
import concurrent.futures
import contextlib
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from common import PREP, ROOT, sha, write

SOURCE = Path(__file__).resolve().parent
PAIRS = {'causal': '0,1', 'bidirectional': '2,3'}


def run(root, label, cmd, pair=None):
    out = root / label
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=pair or '',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PYTHONDONTWRITEBYTECODE='1')
    argv = [sys.executable, '-u', str(SOURCE / cmd[0]), *map(str, cmd[1:])]
    with (out / 'worker.log').open('ab', buffering=0) as log:
        proc = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        write(out / 'worker.json', {'argv': argv, 'pid': proc.pid, 'gpu_pair': pair, 'started': time.time()})
        code = proc.wait()
    write(out / 'worker_exit.json', {'exit': code, 'time': time.time()})
    return code


def train(root, mode, label, micro, capacity=False):
    return run(root / mode, label, ['train.py', '--dataset', 'Toys', '--mode', mode,
               '--data', root / 'data', '--out', root / mode / label, '--micro', micro,
               *(['--capacity'] if capacity else [])], PAIRS[mode])


def evaluate(root, mode, label, training, preflight=False):
    return run(root / mode, label, ['evaluate.py', '--mode', mode, '--data', root / 'data',
               '--out', root / mode / label, '--training', root / mode / training,
               *(['--preflight'] if preflight else [])], PAIRS[mode])


def preflight(root, mode, micro):
    label = f'preflight_train_micro{micro}'
    code = train(root, mode, label, micro, True)
    if code == 42:
        return False
    if code:
        raise RuntimeError(f'{mode} preflight train exited {code}')
    label_eval = f'preflight_eval_micro{micro}'
    if evaluate(root, mode, label_eval, label, True):
        raise RuntimeError(f'{mode} preflight evaluation failed')
    return True


def formal(root, mode, micro, resume=False):
    training = root / mode / 'training'
    if not (training / 'training_result.json').exists():
        label = 'training'
        cmd = ['train.py', '--dataset', 'Toys', '--mode', mode, '--data', root / 'data',
               '--out', training, '--micro', micro]
        if resume:
            checkpoints = [p for p in (training / 'checkpoints').glob('checkpoint-*')
                           if (p / 'COMPLETE.json').exists()]
            if checkpoints:
                last = max(checkpoints, key=lambda p: int(p.name.split('-')[-1]))
                cmd += ['--resume', last]
        if run(root / mode, label, cmd, PAIRS[mode]):
            raise RuntimeError(f'{mode} training failed')
    if not (root / mode / 'testing/evaluation_result.json').exists():
        if evaluate(root, mode, 'testing', 'training'):
            raise RuntimeError(f'{mode} evaluation failed')


def update(root, stage, **fields):
    value = {'stage': stage, 'time': time.time(), **fields}
    write(root / 'status.json', value)
    with (root / 'events.jsonl').open('a') as log:
        log.write(json.dumps(value) + '\n')
    print(json.dumps(value), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--formal-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    root = args.root
    root.mkdir(exist_ok=True, parents=True)
    start_phase = 'formal' if args.formal_only else 'preflight'
    with contextlib.ExitStack() as stack:
        task_lock = stack.enter_context((root / 'job.lock').open('a'))
        fcntl.flock(task_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for index in range(4):
                for path in (ROOT / 'stage_gpu_locks' / f'gpu_{index}.lock',
                             PREP / f'gpu{index}.lock'):
                    handle = stack.enter_context(path.open('a'))
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            gpu_query = subprocess.check_output(
                ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'],
                text=True).strip()
            if gpu_query:
                raise RuntimeError(f'GPUs currently have compute processes: {gpu_query}')
            manifest = {p.name: sha(p) for p in sorted(SOURCE.glob('*.py'))}
            write(root / f'{start_phase}_source.json', manifest)
            if not (root / 'data/Toys/provenance.json').exists():
                update(root, 'preparing', pid=os.getpid())
                if run(root, 'prepare', ['prepare.py', root / 'data']):
                    raise RuntimeError('Toys input conversion failed')
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                if args.formal_only:
                    micro = json.loads((root / 'preflight_pass.json').read_text())['micro']
                    if json.loads((root / 'preflight_source.json').read_text()) != manifest:
                        raise RuntimeError('Formal and preflight source differ')
                else:
                    for micro in (8, 4, 2, 1):
                        update(root, 'preflight', micro=micro, pid=os.getpid(), pairs=PAIRS)
                        passed = list(pool.map(lambda mode: preflight(root, mode, micro), PAIRS))
                        if all(passed):
                            break
                    else:
                        raise RuntimeError('Neither pair can proceed with a common capacity setting')
                    write(root / 'preflight_pass.json', {'micro': micro, 'pairs': PAIRS})
                    update(root, 'preflight_passed', micro=micro)
                if args.preflight_only:
                    return
                update(root, 'formal', micro=micro, pid=os.getpid(), pairs=PAIRS)
                futures = [pool.submit(formal, root, mode, micro, args.resume) for mode in PAIRS]
                for future in futures:
                    future.result()
            update(root, 'complete', micro=micro, pairs=PAIRS)
        except Exception as exc:
            update(root, 'failed', error=str(exc), traceback=traceback.format_exc())
            raise


if __name__ == '__main__':
    main()

