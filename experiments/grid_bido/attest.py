"""Cross-check all executable bytes, scheduler receipts, raw file hashes and YAML changes."""
import hashlib
import json
from pathlib import Path
import sys
import yaml

from replay import HERE, read, lines
BASE = HERE.parents[1]
IPA = HERE.parent/'ipa_eight'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diff(old,new,prefix=''):
    if isinstance(old,dict) and isinstance(new,dict):
        return {k:v for name in sorted(set(old)|set(new)) for k,v in
                diff(old.get(name,'<missing>'),new.get(name,'<missing>'),prefix+'.'+name).items()}
    if isinstance(old,list) and isinstance(new,list) and len(old)==len(new):
        return {k:v for i,(a,b) in enumerate(zip(old,new)) for k,v in diff(a,b,f'{prefix}[{i}]').items()}
    return {} if old==new else {prefix[1:]:[old,new]}


def attest(root):
    runtime, result, inputs = [read(root/(f+'.json')) for f in ('runtime','result','inputs')]
    commit,d=runtime['commit'],result['domain']
    receipt=read(HERE/f'deployment/deploy-{commit}.json')
    manifest=receipt['sources']
    query=read(root/'runner/query.json')
    assert receipt['commit']==commit and receipt['release']==runtime['cwd']
    request=read(root/'runner/request.json')
    # runner.py digest() hashes canonical JSON. The file bytes include a trailing newline.
    digest=hashlib.sha256(json.dumps(request,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    accepted=read(root/'runner/accepted.json')
    assert query['request_sha256']==accepted['request_sha256']==digest
    assert accepted['runner_sha256']==manifest['tools/sid-extensions-prep/runner.py']
    assert request['argv']==query['worker']['argv'] and runtime['pid']==query['worker']['pid']
    assert request['deployment_sha256']==receipt['runner_deployment']
    assert request['argv'][-1]==commit and request['argv'][-3]==d and '--authorized-formal-b0' not in request['argv']
    assert {str(Path(i['path']).relative_to(runtime['cwd'])):i['sha256'] for i in request['inputs']}==manifest
    for k,v in manifest.items():
        assert sha(BASE/k)==v,k
    for f in runtime['imports'].values():
        assert str(Path(f).relative_to(runtime['cwd'])) in manifest
    n=0
    for folder in (root,root/'runner'):
        for row in (folder/'REMOTE.sha256').read_text().splitlines():
            checksum,path=row.split('  ',1)
            assert sha(folder/path)==checksum,path
            n+=1
    axes=read(IPA/'grid_axes.json')[d]
    assert inputs['verified']==axes['data_files'] and inputs['sid_sha']==axes['sid_sha256']
    old=read(HERE/f'history/{d}/binding.json')
    source = IPA/f'grid_sources/{d}-decoder-42-config.yaml'
    assert old['refs']['config']['sha256']==sha(source)
    assert old['refs']['training']['sha256']==sha(HERE/f'history/{d}/training.jsonl')
    assert old['refs']['suffix']['sha256']==sha(HERE/f'history/{d}/suffix.jsonl')
    assert sha(IPA/f'grid_sources/{d}-decoder-42-stage.json')==old['refs']['stage']['sha256']
    original=yaml.safe_load(source.read_text())
    effective,formal,hparams=[yaml.safe_load((root/name).read_text()) for name in
                              ('effective.yaml','formal-template.yaml','csv/version_0/hparams.yaml')]
    assert hparams['model/params/total']==hparams['model/params/trainable']==12340800
    for k in ('model','data_loading','trainer','callbacks','seed'):
        assert effective[k]==hparams[k]
    diffs={}
    for kind,cfg in [('pilot',effective),('formal',formal)]:
        raw=source.read_text().replace(original['data_dir'],axes['data']).replace(original['semantic_id_path'],axes['sid'])
        changes=diff(yaml.safe_load(raw),cfg)
        ignored_paths={'id','trainer.default_root_dir','logger.csv.save_dir','callbacks.model_checkpoint.dirpath'}
        changed_model={'model._target_','model.purpose','model.sid_sha256'}
        special=set('trainer.'+k for k in read(HERE/'settings.json')['pilot']) if kind=='pilot' else set()
        assert not [k for k in changes if not k.startswith('paths.') and k not in ignored_paths|changed_model|special]
        assert cfg['model']['sid_sha256']==inputs['sid_sha']
        assert cfg['model']['_target_']=='experiments.grid_bido.model.BidirectionalHistoryDO'
        assert cfg['model']['purpose']==('engineering-only' if kind=='pilot' else 'formal-b0')
        if kind=='pilot':
            for k,v in read(HERE/'settings.json')['pilot'].items():
                assert cfg['trainer'][k]==v
        diffs[kind]=diff(original,cfg)
    expected=read(HERE/'history/prefix-source.json')['members'][d]
    assert sha(HERE/f'history/{d}/test-prefix.jsonl')==expected['prefix_sha256']
    checks=read(root/'checks.json')
    assert checks['float32_matmul_precision']=='medium'
    for c in ('B','archived_D'):
        assert all(l['max_protected_delta']==0 for l in checks[c]['target_perturbations'])
    return dict(job=runtime['job'],snapshot=commit,deployed=len(manifest),early_imports=len(runtime['imports']),
                raw_files=n, data_files=len(inputs['verified']), config_diff=diffs)


if __name__=='__main__':
    print(json.dumps([attest(Path(p)) for p in sys.argv[1:] or sorted((HERE/'results').glob('grid-bido-*/'))],
                     indent=2,ensure_ascii=False))
