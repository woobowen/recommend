"""Verify the frozen Toys pipeline's saved output after its parent exits."""
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

root = Path(sys.argv[1]).resolve()
parent = int(sys.argv[2])
output = Path(__file__).resolve().parent


def save(stage, **fields):
    value = {'stage': stage, 'time': time.time(), **fields}
    temp = output / 'status.tmp'
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(output / 'status.json')


def main():
    save('waiting', parent_pid=parent)
    while True:
        state = json.loads((root / 'status.json').read_text())
        if state['stage'] == 'complete':
            break
        if state['stage'] == 'failed':
            raise RuntimeError(state.get('error', 'Formal pipeline failed'))
        info = subprocess.run(['ps', '-p', str(parent), '-o', 'stat=,args='],
                              capture_output=True, text=True).stdout.strip()
        if not info or info.startswith('Z') or str(root) not in info or 'pipeline.py' not in info:
            state = json.loads((root / 'status.json').read_text())
            if state['stage'] == 'complete':
                break
            raise RuntimeError(f'Formal process ended in {state["stage"]}')
        time.sleep(120)
    save('verifying')
    for model in ('causal', 'bidirectional'):
        for stage in ('training', 'testing'):
            child = json.loads((root / model / stage / 'worker_exit.json').read_text())
            if child['exit'] != 0:
                raise RuntimeError(f'{model}/{stage} exited {child["exit"]}')
    subprocess.run([sys.executable, '-B', str(output / 'verify_results.py'), str(root),
                    '--csv', str(output / 'metrics.csv')], check=True)
    save('verified', result=str(output / 'metrics.csv'))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        save('failed', error=str(exc))
        traceback.print_exc()
        raise

