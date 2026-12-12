"""Extract only B0 timing and provenance from the already restored history audit."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent/'experiment_e/grid_native'
IPA = HERE.parent/'ipa_eight'
AUDIT = HERE.parents[1]/'docs/research/sid-order/history-audit-20261212'
DO = '86642e8f976b09d695827e0092b3229390232593'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(root):
    runs = json.loads((AUDIT/'grid/grid_audit.json').read_text())['runs']
    axes = json.loads((IPA/'grid_axes.json').read_text())
    assert len(runs)==21
    for row in csv.DictReader((AUDIT/'report/grid-assets.csv').read_text().splitlines()):
        if not row['unit'].endswith('-decoder-42'):
            continue
        d = row['unit'].split('-')[0]
        run = next(v for v in runs.values() if v['config']==row['config'])
        folder = root/run['run']
        out = HERE/'history'/d
        out.mkdir(exist_ok=True,parents=True)
        src = root/run['source_check']['root']
        manifest = json.loads((root/run['manifest_path']).read_text())
        assert sha(folder/'config.yaml')==run['config_sha']==sha(IPA/f'grid_sources/{d}-decoder-42-config.yaml')
        assert sha(root/run['manifest_path'])==run['manifest_sha']
        assert sha(folder/'stage_result.json')==row['stage_sha']==sha(IPA/f'grid_sources/{d}-decoder-42-stage.json')
        art = json.loads((folder/'inputs.json').read_text())
        assert art['sha256']==axes[d]['sid_sha256']==row['sid_sha256']
        assert {'/'.join(k.split('/')[-2:]):v for k,v in art['data_files'].items()}==axes[d]['data_files']
        base = src/'reference/decoder' if d=='toys' else src
        frozen = base/'source_snapshot'
        common = {}
        for p in sorted(NATIVE.glob('*/**/*.py')):
            rel = p.relative_to(NATIVE)
            ref = frozen/rel
            key = str(ref.relative_to(src))
            assert sha(ref)==sha(p)==manifest[key], key
            common[str(rel)]=sha(p)
        decoder = base/'decoder_only.py'
        native = IPA/'grid_sources/native_decoder.py'
        def canonical(p):
            tree = ast.parse(p.read_text())
            for e in ast.walk(tree):
                if isinstance(e,ast.Raise) and e.exc and isinstance(e.exc,ast.Call):
                    if ast.unparse(e.exc.func)=='ValueError' and 'user embedding' in ast.unparse(e.exc):
                        e.exc.args = []
            return ast.dump(tree)
        assert canonical(decoder)==canonical(native)
        refs = {}
        for name, path in [('training',folder/'events.jsonl'),('suffix',root/row['extra']/'events.jsonl'),
                           ('entry',src/('train_eval.py' if d=='toys' else 'run.py')),
                           ('decoder',decoder),('config',folder/'config.yaml'),('manifest',root/run['manifest_path']),
                           ('stage',folder/'stage_result.json'),('model',folder/'model.json'),('inputs',folder/'inputs.json')]:
            refs[name]={'path':str(path.relative_to(root/'do')),'sha256':sha(path)}
            if name in ('training','suffix'):
                shutil.copyfile(path,out/(name+'.jsonl'))
            elif name=='model':
                shutil.copyfile(path,out/'model.json')
            elif name in ('entry','decoder'):
                assert sha(path)==manifest[str(path.relative_to(src))]
        binding=dict(commit=DO,domain=d,history_id=row['unit'],refs=refs,selection=run['selection'],
                     strict_shared_python=common,verified_inputs=len(art['data_files']),
                     sid_sha256=art['sha256'],decoder_exact=sha(decoder)==sha(native),
                     ast_equal_except_disabled_user_message=True)
        (out/'binding.json').write_text(json.dumps(binding,indent=2,sort_keys=True)+'\n')
        print(d,len(common),len(art['data_files']),binding['decoder_exact'])


if __name__=='__main__':
    extract(Path(sys.argv[1]).resolve())
