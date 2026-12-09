"""Read a bounded existing Experiment E job snapshot through the established SSH alias."""
import argparse
from collections import OrderedDict, namedtuple
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from zoneinfo import ZoneInfo
import zipfile

JOB = Path('/home/bwwu/grid-audits/sid-extensions-p0/jobs/e-formal-20261208-01')
ET = ZoneInfo('America/New_York')
TensorRef = namedtuple('TensorRef', ('storage', 'offset', 'shape'))
StorageRef = namedtuple('StorageRef', ('kind', 'key', 'size'))


class UnusedNumpy:
    """The checkpoint's NumPy RNG state is unused by this metadata reader."""
    def __init__(self, *args):
        pass

    def __setstate__(self, state):
        pass


class CheckpointMetadata(pickle.Unpickler):
    """Resolve archived PyTorch tensor descriptors without importing Torch."""

    def find_class(self, module, name):
        safe = {
            ('_codecs', 'encode'): lambda s, enc: s.encode(enc),
            ('collections', 'OrderedDict'): OrderedDict,
            ('numpy', 'dtype'): UnusedNumpy,
            ('numpy', 'ndarray'): UnusedNumpy,
            ('numpy.core.multiarray', '_reconstruct'): UnusedNumpy,
            ('torch._utils', '_rebuild_tensor_v2'): lambda storage, offset, shape, *args:
                TensorRef(storage, offset, shape),
        }
        if module == 'torch' and name in {'ByteStorage', 'FloatStorage', 'LongStorage'}:
            return name
        if (module, name) not in safe:
            raise pickle.UnpicklingError(f'Unexpected checkpoint global {(module, name)}')
        return safe[module, name]

    def persistent_load(self, pid):
        marker, kind, key, location, size = pid
        if marker != 'storage' or not key.isdecimal() or not isinstance(size, int):
            raise pickle.UnpicklingError(f'Unexpected tensor storage descriptor {pid}')
        return StorageRef(kind, key, size)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read_checkpoint_metadata(path):
    with zipfile.ZipFile(path) as z:
        metadata, = [name for name in z.namelist() if name.endswith('/data.pkl')]
        prefix = metadata.split('/data.pkl')[0]
        byte_order = {'little': '<', 'big': '>'}[z.read(prefix + '/byteorder').decode()]
        raw_metadata = z.read(metadata)
        state = CheckpointMetadata(io.BytesIO(raw_metadata)).load()

        def storage(tensor):
            kind, key, size = tensor.storage
            return z.read(f'{prefix}/data/{key}')

        optimizer = state['optimizer']
        moments = optimizer['state']
        adam_steps = set()
        for fields in moments.values():
            step = fields['step']
            assert step.storage.kind == 'FloatStorage' and step.storage.size == 1
            assert step.offset == 0 and not step.shape
            adam_steps.add(struct.unpack(byte_order + 'f', storage(step))[0])
            assert fields['exp_avg'].shape == fields['exp_avg_sq'].shape
        assert adam_steps == {state['step']}
        assert set(optimizer['param_groups'][0]['params']) == set(moments)
        return {
            'path': str(path), 'checkpoint_bytes': path.stat().st_size,
            'data_pkl_sha256': sha(raw_metadata),
            'continuation': state['continuation'], 'step': state['step'], 'best': state['best'],
            'optimizer_state_entries': len(moments), 'adam_steps': sorted(adam_steps),
            'optimizer_lrs': [entry['lr'] for entry in optimizer['param_groups']],
            'optimizer_betas': [entry['betas'] for entry in optimizer['param_groups']],
            'optimizer_eps': [entry['eps'] for entry in optimizer['param_groups']],
            'parameter_tensors': len(state['parameters']),
            'candidate_rng_sha256': sha(storage(state['candidate_rng'])),
            'cuda_rng_sha256': sha(storage(state['cuda_rng'])),
            'torch_cpu_rng_sha256': sha(storage(state['cpu_rng'])),
            'config_matches_effective': state['config'] == json.loads((path.parent/'effective.json').read_bytes()),
            'asset_identity_matches_training': state['identity'] == json.loads(
                (path.parent/'identity.json').read_bytes())['assets'],
        }


def process(*args):
    completed = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return {'argv': args, 'code': completed.returncode, 'stdout': completed.stdout, 'stderr': completed.stderr}


def local_time(stamp):
    return datetime.fromtimestamp(stamp, ET).isoformat(timespec='milliseconds')


def collect():
    cutoff = time.time()
    statuses = {route: json.loads((JOB/f'output/{route}/status.json').read_bytes())
                for route in ('grid', 'llama')}
    runner = json.loads((JOB/'status.json').read_bytes())
    resources = {
        'sample_unix': cutoff, 'sample_ET': local_time(cutoff), 'server': os.uname().nodename,
        'gpu': process('nvidia-smi', '--query-gpu=index,name,uuid,memory.total,memory.used,memory.free,'
                       'memory.reserved,utilization.gpu', '--format=csv,noheader,nounits'),
        'compute_apps': process('nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_memory',
                                '--format=csv,noheader,nounits'),
        'disk': [dict(path=str(p), **shutil.disk_usage(p)._asdict()) for p in (JOB, Path('/data/bwwu'))],
        'host': {key.rstrip(':'): value for line in Path('/proc/meminfo').read_text().splitlines()
                 for key, *value in (line.split(),) if key in {'MemAvailable:', 'SwapFree:'}},
    }
    pids = [runner['supervisor']['pid'], runner['worker']['pid']] + [
        entry['pid'] for entry in statuses.values() if entry['pid']]
    resources['ps'] = process('ps', '-wwp', ','.join(map(str, pids)),
                              '-o', 'pid,ppid,user,stat,etime,args')
    stdout = sys.stdout.buffer
    digest_index = {}
    raw_files = {'accepted.json', 'request.json', 'attempt.json', 'output/joint.json',
                 'output/joint-preflight.json', 'work.log', 'supervisor.log'}
    if (JOB/'output/joint-events.jsonl').is_file():
        raw_files.add('output/joint-events.jsonl')
    for route in ('grid','llama'):
        root = JOB/f'output/{route}'
        raw_files.update(str(p.relative_to(JOB)) for p in root.glob('selection-*.json'))
        raw_files.update(str(p.relative_to(JOB)) for p in sorted(root.glob('train*/*'))
                         if p.suffix in {'.json', '.jsonl'})
        raw_files.update(str(p.relative_to(JOB)) for p in sorted(root.glob('validation-*/*'))
                         if p.suffix in {'.json', '.jsonl'})
        raw_files.update(str(p.relative_to(JOB)) for p in sorted(root.glob('train/validation-*/metrics.json')))
        raw_files.update(str(p.relative_to(JOB)) for p in sorted(root.glob('*.log')))
        raw_files.update(str(p.relative_to(JOB)) for p in sorted(root.glob('evaluation/*.json')))
        raw_files.add(f'output/{route}/events.jsonl')
        selected = root/'selected.json'
        if selected.exists():
            raw_files.add(str(selected.relative_to(JOB)))

    def add(tar, name, blob):
        member = tarfile.TarInfo(name)
        member.size = len(blob)
        member.mode = 0o644
        tar.addfile(member, io.BytesIO(blob))

    def add_record(tar, name, obj):
        add(tar, name, (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode())

    def add_source(tar, path, blob, **details):
        name = f'raw/{path}'
        add(tar, name, blob)
        digest_index[name] = {'remote_path': str(JOB/path), 'sizes': len(blob), 'sha256': sha(blob), **details}

    with tarfile.open(fileobj=stdout, mode='w|gz', compresslevel=4) as tar:
        add_record(tar, 'resources.json', resources)
        add_record(tar, 'raw/status-at-cutoff.json', {'runner': runner, **statuses})
        add_record(tar, 'checkpoint-metadata.json', [
            read_checkpoint_metadata(path) for path in sorted((JOB/'output/llama').glob('train-*/last.pt'))
            if path.stat().st_mtime <= cutoff])
        for path in sorted(raw_files):
            # The GRID validation subdirectory is already immutable. LLaMA workers
            # append one line per event/update, so bound timestamped records here.
            f = JOB/path
            blob = f.read_bytes()
            if path.endswith(('events.jsonl', 'updates.jsonl')):
                key = 'end_unix' if path.endswith('/updates.jsonl') else 'unix'
                blob = b''.join(line for line in blob.splitlines(keepends=True)
                                if line.endswith(b'\n') and json.loads(line)[key] <= cutoff)
                add_source(tar, path, blob, selection=f'complete lines with {key} <= snapshot time')
            elif f.stat().st_mtime > cutoff and path.endswith(('candidates.jsonl', 'group_losses.jsonl', '.log')):
                if path.endswith('.log'):
                    accepted = []
                    for line in blob.splitlines(keepends=True):
                        if line.endswith(b'\n') and (not line.startswith(b'{') or
                                                       json.loads(line).get('end_unix', 0) <= cutoff):
                            accepted.append(line)
                    add_source(tar, path, b''.join(accepted), selection='complete lines, timed updates through snapshot')
                # Candidates/group losses are diagnostics for the ongoing route;
                # complete prior segments and all GRID diagnostics are included.
            else:
                add_source(tar, path, blob, modification_unix=f.stat().st_mtime)
        gpu_path = 'output/gpu.jsonl'
        with (JOB/gpu_path).open('rb') as stream:
            gpu = b''.join(line for line in stream if line.endswith(b'\n') and json.loads(line)['unix'] <= cutoff)
        add_source(tar, gpu_path, gpu, selection='complete observation lines whose unix <= snapshot time')
        validation = []
        for step_file in sorted((JOB/'output/llama').glob('selection-*.json')):
            step = json.loads(step_file.read_bytes())['last']['step']
            raw_path = JOB/f'output/llama/validation-{step:06d}/Normal/predictions.jsonl'
            origin_digest = hashlib.sha256()
            cols = []
            with raw_path.open('rb') as stream:
                for line in stream:
                    origin_digest.update(line)
                    record = json.loads(line)
                    cols.append({k: record[k] for k in (
                        'row_idx','user_id','target_item_id','history_item_ids','target','input_token_ids',
                        'attention_mask','sorted_generation_order','relevance'
                    )} | {'candidates': [{k: c[k] for k in ('generation_order','sid','sequence_score')}
                                         for c in record['candidates']]})
            assert len(cols) == 512
            name = f'validation-projection/{step:06d}.jsonl'
            add(tar, name, b''.join((json.dumps(row, ensure_ascii=False, allow_nan=False,
                                                     separators=(',',':'))+'\n').encode() for row in cols))
            validation.append({'member': name, 'source': str(raw_path),
                               'source_sha256': origin_digest.hexdigest(), 'rows': len(cols),
                               'source_bytes': raw_path.stat().st_size})
        add_record(tar, 'capture-manifest.json', {'cutoff': cutoff, 'cutoff_ET': local_time(cutoff),
                   'end_ET': local_time(time.time()), 'files': digest_index,
                   'llama_validation_projection': validation})


def launch(output):
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryFile() as transport:
        subprocess.run(['/mnt/c/Windows/System32/OpenSSH/ssh.exe', '-T', '-o', 'BatchMode=yes',
                        '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=10', 'new-server',
                        '/usr/bin/python3 -I -S -B - --remote'],
                       input=Path(__file__).read_bytes(), stdout=transport, check=True)
        transport.seek(0)
        with tarfile.open(fileobj=transport, mode='r:gz') as archive:
            archive.extractall(output, filter='data')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--remote', action='store_true')
    parser.add_argument('output', type=Path, nargs='?')
    args = parser.parse_args()
    if args.remote:
        collect()
    else:
        launch(args.output)
