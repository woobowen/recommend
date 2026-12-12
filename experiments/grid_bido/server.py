"""WSL transport for isolated named engineering runs only. Run from repo root with -m."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

from experiments.experiment_e.server import (ssh, scp, repo, stage_directory, JOB_ROOT, NAMESPACE,
                                             DEPLOYMENT_SHA, RUNNER)
ROOT = Path('/data/bwwu/grid-bido-20261212')
CODE = 'experiments/grid_bido'
DEPLOYED = 'tools/sid-extensions-prep/runner.py'
HERE = Path(__file__).resolve().parent
CONF = json.loads((HERE/'settings.json').read_text())
PYTHON = '/data/bwwu/envs/grid-20261009-e61baf3/bin/python'


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def snapshot(commit):
    paths = [CODE+'/'+p for p in ('run.py','model.py','checks.py','server.py','settings.json')]
    paths += ['experiments/experiment_e/'+p for p in ('server.py','grid_native/src','grid_native/codex','grid_route.py')]
    paths += ['experiments/ipa_eight/'+p for p in ('grid_route.py','grid_units.json','grid_axes.json',
              'grid_sources/native_decoder.py','grid_sources/native_causal.py')]
    paths += [f'experiments/ipa_eight/grid_sources/{d}-decoder-42-config.yaml' for d in CONF['domains']]
    paths.append(DEPLOYED)
    payload = repo('archive', commit, '--', *paths)
    hashes = {}
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        for member in archive:
            if member.isdir():
                continue
            assert member.isfile()
            hashes[member.name] = sha(archive.extractfile(member).read())
    assert all(k in hashes for k in paths if k.endswith(('.py','.yaml','.json')))
    return payload, hashes


def runner(hashes):
    pin = hashes[DEPLOYED]
    binary = Path(RUNNER).with_name(f'runner-ipa-formal-{pin[:16]}.py')
    lines = ssh(['sha256sum',binary,str(binary)+'.deployment.json']).splitlines()
    assert [x.split()[0] for x in lines] == [pin, DEPLOYMENT_SHA]
    return binary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['deploy','pilot','query'])
    parser.add_argument('commit')
    parser.add_argument('receipts',type=Path)
    parser.add_argument('--domain',choices=CONF['domains'])
    parser.add_argument('--attempt',type=int,choices=range(4),default=0)
    parser.add_argument('--gpu')
    args = parser.parse_args()
    commit = args.commit
    assert re.fullmatch('[0-9a-f]{40}',commit)
    payload, hashes = snapshot(commit)
    binary = runner(hashes)
    release = ROOT/'releases'/commit
    receipts = args.receipts
    receipts.mkdir(parents=True,exist_ok=True)
    if args.mode == 'deploy':
        assert repo('rev-parse','HEAD').decode().strip()==commit
        with stage_directory() as tmp:
            tar = Path(tmp)/'payload.tar'
            tar.write_bytes(payload)
            manifest = Path(tmp)/'SOURCE.sha256'
            manifest.write_text(''.join(f'{v}  {k}\n' for k,v in hashes.items()))
            ssh(['mkdir','-p','-m','700',release.parent,ROOT/'requests',ROOT/'outputs'])
            ssh(['mkdir','-m','700',release])
            scp(tar,release/tar.name)
            scp(manifest,release/manifest.name)
        checks = ssh(['bash','-ec','cd "$1"; tar xf payload.tar; sha256sum -c SOURCE.sha256; chmod -R a-w experiments tools',
                      'deploy',release])
        assert len(checks.splitlines()) == len(hashes)
        with (receipts/f'deploy-{commit}.json').open('x') as f:
            json.dump(dict(commit=commit, release=str(release),runner=str(binary),runner_deployment=DEPLOYMENT_SHA,
                           payload=sha(payload),sources=hashes,verification=checks),f,indent=2)
        print(release,len(hashes))
        return
    assert args.domain
    job = f'grid-bido-1212-{args.domain}-r{args.attempt}'
    if args.mode == 'query':
        print(ssh(['/usr/bin/python3','-I','-S','-B',binary,'query',Path(JOB_ROOT)/job]))
        return
    assert re.fullmatch(r'GPU-[0-9a-f-]{36}',args.gpu)
    output = ROOT/'outputs'/job
    remote = ROOT/'requests'/(job+'.json')
    readback = ssh(['bash','-ec','for p in "$2" "$3" "$4"; do test ! -e "$p"; done; cd "$1"; '
                    'sha256sum --quiet -c SOURCE.sha256; cat SOURCE.sha256','pilot',release,output,remote,Path(JOB_ROOT)/job])
    assert dict(line.split('  ',1)[::-1] for line in readback.splitlines()) == hashes
    resources = ssh(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu',
                     '--format=csv,noheader,nounits'])
    apps = ssh(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'])
    card, = [row.split(', ') for row in resources.splitlines() if args.gpu in row]
    assert 'RTX 4090' in card[2] and int(card[5]) >= 8192 and apps.count(args.gpu) <= 1
    disk = ssh(['df','-B1',ROOT])
    assert int(disk.splitlines()[-1].split()[3]) > 2**30
    env = dict(CUDA_VISIBLE_DEVICES=args.gpu,CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',
               TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='2',TF_CPP_MIN_LOG_LEVEL='3',
               PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
    request = dict(schema=1,job_id=job,capture_version=commit,host='zwlab-01',user='bwwu',uid=1005,
                   namespace=NAMESPACE,deployment_sha256=DEPLOYMENT_SHA,cwd=str(release),
                   argv=[PYTHON,'-B','-m','experiments.grid_bido.run',args.domain,str(output),commit],
                   timeout_seconds=CONF['timeout_per_domain_seconds'],env=env,
                   inputs=[dict(path=str(release/k),sha256=v) for k,v in hashes.items()])
    path = receipts/(job+'.request.json')
    with path.open('x') as f:
        json.dump(request,f,indent=2)
    (receipts/(job+'.resources.txt')).write_text(ssh(['date','-Is'])+resources+apps+disk)
    with stage_directory() as tmp:
        local = Path(tmp)/path.name
        local.write_bytes(path.read_bytes())
        scp(local,remote)
    result = ssh(['/usr/bin/python3','-I','-S','-B',binary,'submit',JOB_ROOT,remote])
    (receipts/(job+'.accepted.json')).write_text(result)
    print(result)


if __name__ == '__main__':
    main()
