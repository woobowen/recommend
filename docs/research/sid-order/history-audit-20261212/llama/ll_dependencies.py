"""Check the external generation and evaluator source actually named by V2 overlays."""
from pathlib import Path
import json, hashlib, sys, time
started=time.monotonic()
assert __debug__
support=Path(sys.argv[1])
def read(p):
    return json.loads(p.read_bytes())
receipts=read(Path(__file__).with_name('ll_checks.json'))['runs']
outputs={}
def match(path,expected):
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual==expected,(str(path),actual,expected)
    outputs[str(path.relative_to(support))]=actual
for model in ('Beauty-A′','Beauty-B'):
    src=support/receipts[model]['export']/'lc_rec'
    cfg=read(src/'shuffle_v2'/('a0_beauty_letter_aprime.json' if model.endswith('A′') else 'a0_beauty_letter.json'))
    for file in cfg['files']:
        original=file['path']
        if '/lc_rec/a0_beauty/' in original:
            match(support/'beauty-production-closure-20261115/zip-verification-b225fe65ef51/lc_rec'/original.split('/lc_rec/')[-1],file['sha256'])
        if original==cfg['normal_evaluation_config']:
            match(support/'beauty-history-attention-final-20261127/frozen-runtime/normal_eval/a0/evaluation_config.json',file['sha256'])
    assert cfg['baseline']['entry'].endswith('a0_beauty/formal_evaluate.py')
    assert cfg['frozen_metrics'].endswith('a0_beauty/offline_metrics.py')
src=support/receipts['Instruments-B']['export']/'lc_rec'
cfg=read(src/'shuffle_v2/a0_instruments.json')
for file in cfg['files']:
    if file['path']==cfg['baseline']['entry']:
        match(src/'letter/scripts/formal_evaluate.py',file['sha256'])
overlay=read(src/'instruments_history_attention/evaluation.json')
for rel,digest in overlay['frozen_dependencies'].values():
    match(src/rel,digest)
print(json.dumps(dict(argv=sys.argv,matched=outputs,elapsed_s=time.monotonic()-started),indent=2))
