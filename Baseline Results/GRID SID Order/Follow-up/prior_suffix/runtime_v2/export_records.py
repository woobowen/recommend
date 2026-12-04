from pathlib import Path
import datetime, hashlib, json, shutil, subprocess, tarfile

ROOT = Path('/home/jcy/GRID_wmh_Qwen_TIGER_20261009')
RUNS = {
    'causal-beauty': ('grid_token_causal_encoder_20261130', 'beauty_', 'runtime_v1', ('beauty_preflight_v1',)),
    'causal-instruments': ('grid_token_causal_encoder_20261130', 'instruments_', 'runtime_v1', ('instruments_preflight_v1',)),
    'decoder-beauty': ('grid_decoder_only_20261128', '', 'runtime_v3', ('preflight_v1', 'preflight_v2', 'preflight_v3')),
    'decoder-instruments': ('grid_decoder_only_20261130_instruments', '', 'runtime_v1', ('preflight_v1',)),
}

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def load(path):
    return json.loads(path.read_text())

def main():
    here = Path(__file__).resolve().parent
    out = here / 'export_v2'
    out.mkdir(exist_ok=False)
    assets = []
    for key, (folder, prefix, version, attempts) in RUNS.items():
        source = ROOT / 'experiments' / folder
        formal = source / (prefix + 'formal_v1')
        result = load(formal / 'run/stage_result.json')
        assert result['completed'] and load(formal / 'status.json')['exit_code'] == 0
        runtime = source / version
        manifest = load(formal / 'run/source_manifest.json')
        for rel, digest in manifest.items():
            assert sha(runtime / rel) == digest, (key, rel)
        checkpoint = Path(result['checkpoint'])
        assert sha(checkpoint) == result['checkpoint_sha256']
        sid_record = load(formal / 'run/inputs.json')
        assert sha(Path(sid_record['semantic_ids'])) == sid_record['sha256']
        for path, digest in sid_record['data_files'].items():
            assert sha(ROOT / path) == digest, (key, path)
        for mode, row in result['test_metrics'].items():
            assert row == load(formal / 'run' / ('test_' + mode + '.json'))
            expected_users = 22363 if result['dataset'] == 'beauty' else 27530
            assert row['full_test'] and row['users'] == expected_users
            assert sid_record.get('test_users', expected_users) == expected_users
            assert row['checkpoint_sha256'] == result['checkpoint_sha256']
        base = out / key
        for rel in manifest:
            target = base / 'runtime' / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(runtime / rel, target)
        if key == 'decoder-beauty':
            continue
        for attempt in (formal.name, *attempts):
            for path in (source / attempt).rglob('*'):
                if not path.is_file() or 'checkpoints' in path.parts or '__pycache__' in path.parts:
                    continue
                rel = path.relative_to(source / attempt)
                target = base / ('formal' if attempt == formal.name else 'attempts/' + attempt) / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        filename = key + '-step' + checkpoint.stem.split('step=')[-1] + '.ckpt'
        assets.append(dict(experiment=key, name=filename, original_path=str(checkpoint),
                           bytes=checkpoint.stat().st_size, sha256=result['checkpoint_sha256']))
    (out / 'assets.json').write_text(json.dumps(assets, indent=2) + '\n')
    (out / 'environment.txt').write_text(subprocess.check_output(
        [str(ROOT / 'environments/grid/bin/python'), '-m', 'pip', 'freeze'], text=True))
    (out / 'export_receipt.json').write_text(json.dumps({
        'time_beijing': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        'coverage': 'Four formal checkpoints, all runtime manifest entries, all split shard and SID hashes per run, 12 standalone formal tests versus stages; server files read in place. No GPU evaluation.'
    }, indent=2) + '\n')
    shutil.copyfile(__file__, out / 'export_records.py')
    with tarfile.open(here / 'records.tar.gz', 'w:gz') as archive:
        for path in sorted(out.rglob('*')):
            if path.is_file() and 'decoder-beauty' not in path.parts:
                archive.add(path, arcname=path.relative_to(out))
    print('EXPORTED', flush=True)

if __name__ == '__main__':
    main()
