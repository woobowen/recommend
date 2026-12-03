"""Read every original committed chunk after failed G2 and produce a byte-identical metric audit view."""

from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from collections import Counter

from lc_rec.beauty_history_attention.prediction_store import (
    CONDITIONS, PREDICTIONS, SPEC, open_store, read_json, verify_final,
)
from lc_rec.beauty_llama_ed.independent_metrics import DATA, REPLAY, evaluate
from lc_rec.shuffle_v2.core import canonical_sha256

base = Path('/data/bwwu/lc-rec/beauty-llama-ed-20261203/preflight-r3')
source = base/'generation'
destination = base/'failed-generation-audit'
root = Path('/home/bwwu/grid-audits/sid-extensions-p0/jobs')
names = ('letter-beauty-v2-ed-preflight-r3-generate1-r1', 'letter-beauty-v2-ed-preflight-r3-generate2-r1')

def identity(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha256(path.read_bytes()).hexdigest())

def seconds(stage):
    return (datetime.fromisoformat(stage['ended_at'])-datetime.fromisoformat(stage['started_at'])).total_seconds()

statuses = [read_json(root/name/'status.json') for name in names]
assert not (source/'final').exists(), 'Original final exists; audit the authoritative store directly'
assert [s['status'] for s in statuses] == ['SUCCEEDED', 'FAILED']
assert all(s['cleanup']['verified'] and not s['worker_may_be_live'] for s in statuses)
assert statuses[1]['exit_code'] == 1
log_path = root/names[1]/'work.log'
log = log_path.read_text()
assert 'beam cohort divergence: no_cache' in log
observations = [json.loads(line) for line in log.splitlines() if line.startswith('{"event": "chunk"')]
assert observations[-1]['committed'] == 4
spec = read_json(source/SPEC)
runtime = read_json(source/'generation-runtime.json')
assignment_path = Path('/data/bwwu/lc-rec/beauty-llama-ed-audit-20261203-r0/output/preflight_users.json')
assert spec['assignment'] == read_json(assignment_path)
assert spec['chunk_users'] == 3 and len(spec['assignment']) == 12
chunks = sorted((source/'chunks').iterdir())
assert len(chunks) == 4
spec_sha = identity(source/SPEC)['sha256']
checks, verified = [], []
joined = {mode: sha256() for mode in CONDITIONS}
for ordinal, chunk in enumerate(chunks):
    assert chunk.is_dir() and not chunk.is_symlink()
    receipt_path = chunk/'chunk.json'
    receipt = read_json(receipt_path)
    expected = spec['assignment'][ordinal*3:ordinal*3+3]
    assert receipt['assignment'] == expected and receipt['ordinal'] == ordinal and receipt['spec_sha256'] == spec_sha
    assert set(receipt['files']) == set(CONDITIONS)
    assert {p.name for p in chunk.iterdir()} == {'chunk.json', *(m+'.jsonl' for m in CONDITIONS)}
    modes = {}
    for mode in CONDITIONS:
        p = chunk/(mode+'.jsonl')
        assert p.is_file() and not p.is_symlink()
        raw = p.read_bytes()
        claim = receipt['files'][mode]
        assert claim == {'bytes': len(raw), 'sha256': sha256(raw).hexdigest()}, (mode, chunk)
        joined[mode].update(raw)
        rows = [json.loads(line) for line in raw.splitlines()]
        assert [row['row_idx'] for row in rows] == expected
        modes[mode] = rows
    checks.append(dict(path=str(chunk), receipt=identity(receipt_path), **receipt))
    verified.append(modes)

destination.mkdir()
view = destination/'metric-audit-view'
binding = dict(scope='derived CPU scoring view of committed raw hours; original GPU generation FAILED',
               original=spec['binding'], gpu_terminal='FAILED', error='beam cohort divergence: no_cache')
resources = dict(last_observed_chunk=observations[-1]['memory'], exact_full_generation_time_available=False)
def validate(row, idx, mode):
    assert row['row_idx'] == idx and row['shuffle']['mode'] == mode
with open_store(view, binding, spec['assignment'], spec['chunk_users']) as store:
    store.bind_runtime(runtime)
    for ordinal, expected in enumerate(store.ranges):
        with store.chunk(ordinal, validate) as write:
            for j, row in enumerate(expected):
                write(row, {m: verified[ordinal][m][j] for m in CONDITIONS})
    assert len(store.committed(validate)) == 4
    header = dict(prediction_binding=binding, assignment_sha256=canonical_sha256(spec['assignment']),
                  assigned_users=len(spec['assignment']), exclusively_derived_for_cpu_scoring=True,
                  original_generation_status='FAILED', original_generation_has_final=False, timings=[x['totals'] for x in checks],
                  resource=resources)
    store.publish(header, {m:dict(original_generation_status='FAILED', derived_metric_scoring_only=True)
                           for m in CONDITIONS})
verify_final(view)
for mode in CONDITIONS:
    assert identity(view/'final'/mode/PREDICTIONS)['sha256'] == joined[mode].hexdigest()
result = evaluate(view, destination/'metrics', DATA, REPLAY, assignment_path)
record = dict(status='PASS_ACTUAL_RAW_CANDIDATE_RECOMPUTATION', generation_status='FAILED',
              cache_and_beam_validation_status='FAILED', original_final_exists=False,
              original_requests=[identity(root/name/'request.json') for name in names],
              original_status=[identity(root/name/'status.json') for name in names], stopped_stage_log=identity(log_path),
              failure='beam cohort divergence: no_cache', original_spec=identity(source/SPEC),
              original_runtime=identity(source/'generation-runtime.json'), original_chunks=checks,
              view_candidates_sha256={m: h.hexdigest() for m,h in joined.items()}, stage_wall_seconds=[seconds(s) for s in statuses],
              actual_cpu_metrics_summary=identity(destination/'metrics/summary.json'),
              scored_users=result['users_per_condition'], scored_candidates=result['candidates'],
              measured_only=resources)
(destination/'audit-view-receipt.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:record[k] for k in ('status','generation_status','failure','scored_users','scored_candidates',
                                          'actual_cpu_metrics_summary','stage_wall_seconds')},ensure_ascii=False))
