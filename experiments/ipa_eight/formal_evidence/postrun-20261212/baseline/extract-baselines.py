"""Extract fixed B0 evidence, checking it against the live IPA asset bindings."""

import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
DEST = HERE / 'baseline-originals'
REPOSITORY = HERE.parent.parent / 'recommend-worktrees/ipa-formal-eight-20261211'
CURRENT = 'cfc6e90580cc9695c71a9c09673a2a7457f8cd4b'
DECODER = 'cdd8d1b63da95978cfee26d6f52cc251b91adc1c'
FIVE_SEED = 'a614d9f13871a90c7f4629bf1bf1f7cecfecdee2'
SUPPLEMENT = '86642e8f976b09d695827e0092b3229390232593'
FOLLOWUP = 'Baseline Results/GRID SID Order/Follow-up'
SUPPLEMENT_ROOT = 'Baseline Results/GRID SID Order/Seed 42 Shuffle Supplement'
LETTER = 'experiments/experiment_e/evidence/postrun-20261211/baseline'
NAMES = {'Normal': ('unshuffle', 'unshuffled'), 'S2': ('keep2_shuffle_suffix',),
         'S3a': ('shuffle3', 'shuffle_3'), 'S3b': ('keep1_shuffle_suffix',),
         'S4': ('shuffle4', 'shuffle_4')}
METRICS = ('loss', 'ndcg@5', 'ndcg@10', 'recall@5', 'recall@10')
MANIFEST = {}
GIT = ['git', '-c', 'gc.auto=0', '-c', 'maintenance.auto=false']


def evidence(commit, source, target):
    raw = subprocess.check_output([*GIT, 'show', f'{commit}:{source}'], cwd=REPOSITORY)
    output = DEST / target
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(raw)
    MANIFEST[target] = {'source': f'{commit}:{source}', 'sha256': sha256(raw).hexdigest(), 'bytes': len(raw)}
    return raw


def read(commit, source, target):
    return json.loads(evidence(commit, source, target))


def grid_values(record, source, suffix, expected_sha, expected_users):
    assert record['checkpoint_sha256'] == expected_sha, (source, suffix, 'checkpoint')
    assert record.get('users', expected_users) == expected_users, (source, suffix, 'users')
    assert record.get('full_test', record.get('full_test_set', record.get('completed'))), (source, suffix, 'full test')
    assert record.get('eval_seed', 2026) == 2026, (source, suffix, 'evaluation seed')
    values = record.get('metrics', record.get('native_metrics'))
    if isinstance(values, list):
        assert len(values) == 1
        values = values[0]
    return {'source': MANIFEST[source]['source'] + f'#{suffix}', 'checkpoint_sha256': expected_sha,
            'users': expected_users, 'users_source': 'native test receipt' if 'users' in record else
            'matched archived test axis; native receipt marks the full split',
            'metrics': {key: values[f'test/{key}'] for key in METRICS}}


def stage_source(dataset, framework, binding):
    if framework == 'ed' and dataset in ('beauty', 'toys'):
        return FIVE_SEED, f'5seed Results/delivery/runtime_records/{dataset}/shuffle/seed_42/stage_result.json'
    if framework == 'ed':
        return DECODER, 'Baseline Results/GRID SID Order/causal-instruments/formal/run/bidirectional_control/stage_result.json'
    return binding['source']['commit'], binding['source']['historical_stage']


def archived_suffix(dataset, framework, prefix_len):
    arch = {'causal-ed': 'causal', 'decoder': 'decoder'}[framework]
    if dataset == 'toys':
        run = f'followup/toys-{arch}-seed42/' + ('keep1_formal_v1' if prefix_len == 1 else 'formal_v1')
    else:
        run = f'prior_suffix/{arch}-{dataset}/formal_v1'
    filename = f'test_keep{prefix_len}_shuffle_suffix.json'
    return f'{FOLLOWUP}/{run}/run/{filename}', filename


def prefetch(requests):
    object_ids = []
    for commit, path in requests:
        entry = subprocess.check_output([*GIT, 'ls-tree', commit, '--', path], cwd=REPOSITORY, text=True)
        assert entry, (commit, path)
        object_ids.append(entry.split()[2])
    subprocess.run([*GIT, 'fetch', '--quiet', '--no-tags', '--no-write-fetch-head', 'origin',
                    *sorted(set(object_ids))], cwd=REPOSITORY, check=True)


runtime = json.loads((HERE / 'independent-readback.json').read_bytes())
assert not runtime['discrepancies']
mapping = {}
source_rel = f'{SUPPLEMENT_ROOT}/formal-g5-g6-r0/all-14-native-results.json'
supplement_name = 'grid/supplement/all-14-native-results.json'
supplement_files = ('bindings/G3.json', 'bindings/g3-control-source-receipt.json', 'FORMAL_RESULT_REVIEW.md',
                    'NONAUTHOR_GRID_REVIEW.md', 'formal-r0/G3/S2.verify.json', 'formal-r0/G3/S3b.verify.json',
                    'formal-r0/G3/S2/binding.json', 'formal-r0/G3/S3b/binding.json',
                    'formal-r0/G3/S2/effective_config.yaml', 'formal-r0/G3/S3b/effective_config.yaml')
followup_files = ('README.md', 'metrics.md', 'audit.md', 'reproduction.md')
letter_files = ('README.md', 'baseline-audit.json', 'check_b0.py', 'b0-metrics.csv')
requests = [(SUPPLEMENT, source_rel)]
requests.extend((SUPPLEMENT, f'{SUPPLEMENT_ROOT}/{p}') for p in supplement_files)
requests.extend((DECODER, f'{FOLLOWUP}/{p}') for p in followup_files)
requests.extend((CURRENT, f'{LETTER}/{p}') for p in letter_files)
for unit, binding in runtime['grid_axes'].items():
    dataset, framework = unit.removeprefix('grid-').removesuffix('-42').split('-', 1)
    requests.append(stage_source(dataset, framework, binding))
    if framework != 'ed':
        requests.extend((DECODER, archived_suffix(dataset, framework, n)[0]) for n in (1, 2))
prefetch(requests)

supplement = read(SUPPLEMENT, source_rel, supplement_name)
for path in supplement_files:
    evidence(SUPPLEMENT, f'{SUPPLEMENT_ROOT}/{path}', f'grid/supplement/{path}')

for file in followup_files:
    evidence(DECODER, f'{FOLLOWUP}/{file}', f'grid/followup/{file}')

for unit, binding in runtime['grid_axes'].items():
    dataset, framework = unit.removeprefix('grid-').removesuffix('-42').split('-', 1)
    expected_sha = binding['b0']['sha256']
    expected_users = binding['test_axis']['users']
    results = {}
    mapping[f'{dataset.title()}|{framework}'] = results
    prefix = f'grid/{dataset}/{framework}'
    commit, path = stage_source(dataset, framework, binding)
    source = f'{prefix}/stage_result.json'
    archive = read(commit, path, source)
    for condition, aliases in NAMES.items():
        for alias in aliases:
            if alias in archive['test_metrics']:
                results[condition] = grid_values(archive['test_metrics'][alias], source, alias,
                                                 expected_sha, expected_users)
                break
    if framework == 'ed' and dataset in ('beauty', 'instruments'):
        group = {'beauty': 'G1', 'instruments': 'G3'}[dataset]
        for row in supplement:
            if row['model'] == group:
                condition = row['condition']
                results[condition] = grid_values(row, supplement_name, f'{group}/{condition}',
                                                 expected_sha, expected_users)
    elif framework != 'ed':
        for condition, prefix_len in (('S2', 2), ('S3b', 1)):
            path, filename = archived_suffix(dataset, framework, prefix_len)
            source = f'{prefix}/{filename}'
            raw = read(DECODER, path, source)
            assert raw['prefix_length'] == prefix_len
            measured = grid_values(raw, source, condition, expected_sha, expected_users)
            if condition in results:
                assert measured['metrics'] == results[condition]['metrics'], (unit, condition)
            results[condition] = measured

for file in ('README.md', 'baseline-audit.json', 'check_b0.py'):
    evidence(CURRENT, f'{LETTER}/{file}', f'letter/{file}')
native = evidence(CURRENT, f'{LETTER}/b0-metrics.csv', 'letter/b0-metrics.csv')
llama = runtime['llama_cells']['llama-letter-instruments-a0-42-pu']
mapping['Instruments|llama'] = {}
for row in csv.DictReader(io.StringIO(native.decode())):
    condition = row.pop('condition')
    users = int(row.pop('test_users'))
    assert users == llama['test_users']
    mapping['Instruments|llama'][condition] = {
        'source': MANIFEST['letter/b0-metrics.csv']['source'] + f'#{condition}', 'users': users,
        'checkpoint_sha256': llama['b0_adapter_sha256'], 'metrics': {k: float(v) for k, v in row.items()}}

for path, data in ((HERE / 'baseline.json', mapping), (DEST / 'source-manifest.json', MANIFEST)):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
