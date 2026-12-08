"""Read-only CPU identity and complete test-axis verification for G1 through G4."""
import hashlib
import json
import os
from pathlib import Path
import struct

os.environ.update(CUDA_VISIBLE_DEVICES='', TF_CPP_MIN_LOG_LEVEL='3',
                  OMP_NUM_THREADS='1', TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1')

import torch
import tensorflow as tf

ROOT = Path('/home/jcy/GRID_wmh_Qwen_TIGER_20261009')
EXP = ROOT / 'experiments'
GRID_INSTRUMENTS = EXP / 'instruments_grid_qwen_20261125_005542'
GRID_CONTROL = EXP / 'grid_token_causal_encoder_20261130/instruments_formal_v1/run/bidirectional_control'
BEAUTY_DATA = ROOT / 'original_assets/data/amazon_data/beauty'
LETTER_BEAUTY = ROOT / 'codex/letter_upstream_transformer_20261115/inputs/beauty'
LETTER_INSTRUMENTS = ROOT / 'codex/letter_official_downstream_20261116/inputs/instruments'
SID_BRANCH = 'a614d9f13871a90c7f4629bf1bf1f7cecfecdee2'
GRID_BRANCH = '3632b0524ebf6ac09b87b53945025bf4334aaff1'

JOBS = {
    'G1': dict(dataset='beauty', run='sid_order_5seed_v1/beauty/shuffle/seed_42',
               step=6500, checkpoint_sha='177e56c9cb45cf7cbd6afa98ad3db7c64a99ac9505cd002fad4d68a57879478c',
               sid_sha='d41adcfb22a9a47d5e0424c068f4c74f33cc9fdbaf5db08540fbfa0e3d720e18',
               source_sha='34057c896494feb596c98236916014c02438298d34b91b06727f9c2b7c0beaca',
               items=12101, users=22363, data=BEAUTY_DATA, publication=SID_BRANCH,
               result_path='5seed Results/runs/beauty/shuffle/seed_42/stage_result.json'),
    'G2': dict(dataset='beauty', run='letter_official_beauty_20261115_125008/formal',
               step=5200, checkpoint_sha='00008c81962552c9ee2b92d4495c1ace658c410d281a6a54356c0466be9f767f',
               sid_sha='97f77de758b8c96a3179ece1751e4c5ca64f89d4541295309f83079d47b6f37c',
               source_sha='82e79f44edf1e4c584fef5fa60c83a170d6aa5925d6c4ad28510354a5a7e54c5',
               items=12101, users=22363, data=BEAUTY_DATA, publication=SID_BRANCH,
               result_path='LETTER SID + TIGER/runs/beauty/stage_result.json'),
    'G3': dict(dataset='instruments', run='instruments_grid_qwen_20261125_005542/formal',
               step=6100, checkpoint_sha='1464233a0787734a76fb1cd756c5ac3faac2c1c285d1baeda7f356aab4b85d37',
               sid_sha='0f12825d1de428e8cba9d9827537be229446f0f076effbf6bd695efa42c83015',
               items=10611, users=27530, data=GRID_INSTRUMENTS/'data', publication=GRID_BRANCH,
               result_path='Baseline Results/Instruments GRID Qwen/run/result.json'),
    'G4': dict(dataset='instruments', run='letter_official_instruments_yelp_20261116_142754/instruments/formal',
               step=5400, checkpoint_sha='ae3d9c69e9b0a0205a021a4afa02d041487491e8e88c94dc597a243d0a91d3e9',
               sid_sha='271f7fb478540414b5d65f4424092ddf9537ad92fbcd68b8cb09b19c090921dd',
               source_sha='b04385629968f59accfb83607a7b481913704e9cca254a8deeca7c92a1cc97e8',
               items=9922, users=24772, data=LETTER_INSTRUMENTS/'data', publication=SID_BRANCH,
               result_path='LETTER SID + TIGER/runs/instruments/stage_result.json'),
}


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def identity(path, expected=None):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else digest_reader(stream)
    if expected is not None and digest != expected:
        raise ValueError(f'SHA-256 mismatch: {path}, {digest}, expected {expected}')
    return dict(path=str(path), sha256=digest, bytes=path.stat().st_size)


def digest_reader(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(block)
    return digest.hexdigest()


def check_source(folder, manifest, expected_sha):
    saved = load(manifest)
    files = saved.get('files', saved)
    signature = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    verified = [identity(folder / name, expected) for name, expected in sorted(files.items())]
    if expected_sha is not None and signature != expected_sha:
        raise ValueError(f'Source signature mismatch: {manifest}')
    return dict(root=str(folder), manifest=identity(manifest), signature=signature,
                verified_files=len(verified))


def test_axis(data, sid, expected_count):
    files = sorted(data.glob('*.tfrecord.gz'))
    if not files:
        raise ValueError(f'No test records: {data}')
    digest = hashlib.sha256()
    users = set()
    collision_targets = 0
    sid_rows = sid.T.tolist()
    frequencies = {}
    for row in sid_rows:
        key = tuple(row)
        frequencies[key] = frequencies.get(key, 0) + 1
    target_min, target_max = sid.shape[1], -1
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    rows = tf.data.TFRecordDataset([str(path) for path in files], compression_type='GZIP').with_options(options)
    for raw in rows:
        fields = tf.train.Example.FromString(raw.numpy()).features.feature
        uid, = fields['user_id'].int64_list.value
        sequence = list(fields['sequence_data'].int64_list.value)
        if uid in users or len(sequence) < 2 or min(sequence) < 0 or max(sequence) >= sid.shape[1]:
            raise ValueError(f'Invalid test row for user {uid}, {data}')
        users.add(uid)
        target = sequence[-1]
        collision_targets += frequencies[tuple(sid_rows[target])] > 1
        target_min, target_max = min(target_min, target), max(target_max, target)
        digest.update(struct.pack('>qI', uid, len(sequence)))
        digest.update(struct.pack(f'>{len(sequence)}q', *sequence))
    if len(users) != expected_count:
        raise ValueError(f'Wrong user count in {data}: {len(users)}')
    return dict(users=len(users), user_id_range=[min(users), max(users)],
                target_item_id_range=[target_min,target_max], colliding_sid_target_users=collision_targets,
                ordered_user_item_sequence_sha256=digest.hexdigest(), shards=[identity(f) for f in files])


def gather(rule):
    run = EXP / rule['run']
    checkpoint = run / 'checkpoints' / f'checkpoint_epoch=000_step={rule["step"]:06d}.ckpt'
    stage = run / 'stage_result.json'
    original = load(stage)
    if run.parent == GRID_INSTRUMENTS:
        audit = GRID_INSTRUMENTS / 'data_audit.json'
        provenance = load(audit)
        source_file = GRID_INSTRUMENTS / 'source_manifest.json'
        source_root = GRID_INSTRUMENTS
        selected = load(GRID_INSTRUMENTS/'result.json')['checkpoint']
        sid = Path(provenance['sid_path'])
        mapping = identity(Path(provenance['mapping_path']), provenance['mapping_sha256'])
        user_mapping = identity(GRID_INSTRUMENTS/'user_mapping.json')
        control = load(GRID_CONTROL/'stage_result.json')
        if control['checkpoint'] != str(checkpoint) or control['checkpoint_sha256'] != rule['checkpoint_sha']:
            raise ValueError('Historical G3 control selected a different checkpoint')
    else:
        audit = run / 'input_provenance.json'
        provenance = load(audit)
        source_file = run / 'source_manifest.json'
        source_root = run / 'source_snapshot'
        selected = original['checkpoint'] if 'checkpoint' in original else original['best_checkpoint']
        if 'sid_path' in provenance:
            sid = Path(provenance['sid_path'])
        else:
            sid_asset, = [asset for asset in provenance['inputs'].values() if asset['sha256'] == rule['sid_sha']]
            sid = Path(sid_asset['path'])
        mapping_path = run / 'mapping_audit.json'
        mapping = identity(mapping_path, provenance.get('mapping_audit_sha256')) if mapping_path.exists() else None
        user_mapping = None
    if selected != str(checkpoint):
        raise ValueError(f'Wrong original best checkpoint: {stage}: {selected}')
    checkpoint_id = identity(checkpoint, rule['checkpoint_sha'])
    sid_id = identity(sid, rule['sid_sha'])
    tensor = torch.load(sid, map_location='cpu', weights_only=True)
    if tensor.shape != (4, rule['items']) or torch.any((tensor < 0) | (tensor > 255)):
        raise ValueError(f'Unexpected SID shape or vocabulary: {sid}')
    axis = test_axis(rule['data']/'testing', tensor, rule['users'])
    if run.parent == GRID_INSTRUMENTS:
        assert axis['shards'][0]['sha256'] == provenance['splits']['testing']['sha256']
    if mapping is not None and run.parent != GRID_INSTRUMENTS:
        prepared = load(mapping_path)
        assert prepared['items'] == rule['items'] and prepared['users'] == rule['users']
        assert prepared['splits']['testing']['ambiguous_sid_targets'] == axis['colliding_sid_target_users']
        provenance = prepared
    if 'data_files' in provenance:
        for shard in axis['shards']:
            relative = Path(shard['path']).relative_to(ROOT).as_posix()
            assert provenance['data_files'][relative] == shard['sha256']
    return dict(dataset=rule['dataset'], train_seed=42, eval_seed=2026, expected_users=rule['users'],
                item_count=rule['items'], checkpoint=checkpoint_id, best_step=rule['step'],
                old_conditions=['N','S3a','S4'], new_conditions=['S2','S3b'],
                sid=sid_id, source=check_source(source_root, source_file, rule.get('source_sha')),
                test_axis=axis, mapping=mapping, user_mapping=user_mapping,
                effective_config=identity(run/'.hydra/config.yaml'),
                provenance=identity(audit), stage_result=identity(stage),
                control_config=identity(GRID_CONTROL/'config.yaml') if run.parent == GRID_INSTRUMENTS else None,
                publication=rule['publication'], result_path=rule['result_path'])


def main():
    tf.config.set_visible_devices([], 'GPU')
    result = {key: gather(job) for key, job in JOBS.items()}
    assert result['G1']['test_axis']['ordered_user_item_sequence_sha256'] == result['G2']['test_axis']['ordered_user_item_sequence_sha256']
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
