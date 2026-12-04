"""Independent synthetic checks of the existing formal report calculation order.

The arrays here are constructed fixtures and are not recommendation results.
Only the pure effects function is extracted to avoid loading remote assets.
"""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path('/home/addaswsw/recommend-worktrees/shuffle-v2')
source = ROOT/'lc_rec/beauty_llama_ed/comparisons.py'
tree = ast.parse(source.read_text())
body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'effects']
assert len(body) == 1
metrics = tuple(f'metric{i}' for i in range(16))
modes = ('normal', 'shuffle2', 'shuffle3a', 'shuffle3b', 'shuffle4')
labels = ('A', 'LETTER-Beauty-LLaMA-ED', 'A′', 'B')
space = dict(np=np, LABELS=labels, ref=SimpleNamespace(METRICS=metrics, MODES=modes))
exec(compile(ast.Module(body=body, type_ignores=[]), str(source), 'exec'), space)
tables = np.ones((4,5,16), dtype=np.float64) * .2
tables[1,0] = .25
tables[1,1:] = .125
tables[2,0,0] = 0
draws = np.repeat(tables[None], 20, axis=0)
result = list(space['effects'](tables, draws))
first = result[0]
assert first['comparison'] == f'{labels[1]} − A' and first['condition'] == 'normal'
assert abs(first['absolute_change'] - .05) < 1e-15
assert abs(first['percentage_point_change'] - 5) < 1e-14
assert first['relative_change_percent'] == 25 and first['retention_percent'] == 125
self_effect = next(r for r in result if r['comparison'] == f'{labels[1]}: Shuffle − Normal'
                   and r['condition'] == 'shuffle2' and r['metric'] == metrics[0])
assert self_effect['absolute_change'] == -.125 and self_effect['percentage_point_change'] == -12.5
assert self_effect['relative_change_percent'] == -50 and self_effect['retention_percent'] == 50
zero = next(r for r in result if r['comparison'] == 'A′: Shuffle − Normal' and r['metric'] == metrics[0])
assert zero['relative_change_percent'] is None and zero['retention_percent'] is None
did = next(r for r in result if r['comparison'] == f'Difference in change: {labels[1]} − A'
           and r['condition'] == 'shuffle2' and r['metric'] == metrics[0])
assert did['absolute_change'] == -.125 and did['relative_change_percent'] is None
assert all(r['ci95_low'] <= r['absolute_change'] <= r['ci95_high'] for r in result)
assert all(r['condition'] == 'normal' for r in result[:3*16])
assert all(': Shuffle − Normal' in r['comparison'] for r in result[3*16:(3+16)*16])
print(json.dumps(dict(status='PASS_SYNTHETIC_CALCULATION_ONLY', source=str(source),
    sha256=hashlib.sha256(source.read_bytes()).hexdigest(), rows=len(result),
    checks=['Normal ED-A first', 'own Normal baseline for every model and Shuffle',
            'absolute metric units, pp, relative percent, retention',
            'zero denominator produces None', 'difference in change supplementary',
            'confidence intervals in absolute metric units'],
    limitations=['No formal ED result is available or fabricated.',
                 'Source produces tables; narrative must interpret order-sensitivity only after baseline changes.',
                 'No new A/A-prime/B/multiseed/Instruments computation was started.']), indent=2))
