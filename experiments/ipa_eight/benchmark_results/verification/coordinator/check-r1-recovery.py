"""CPU-only review checks for the R1 telemetry and origin changes."""
import ast
from contextlib import nullcontext
import copy
import errno
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest.mock import patch

repo, capture = map(Path, sys.argv[1:])
sys.path.insert(0, str(repo))
from experiments.ipa_eight import benchmark_coordinator as coordinator


def proc_fixture():
    pid = os.getpid()
    target = Path('/proc') / str(pid) / 'io'
    process = SimpleNamespace(pid=pid, identity=coordinator.proc_identity(pid))
    reference = coordinator.proc_usage(process)
    assert reference['io']['read_bytes'] >= 0
    original = Path.read_text
    for error in (PermissionError(errno.EACCES, "synthetic EACCES"), FileNotFoundError(errno.ENOENT, "synthetic ENOENT"),
                  ProcessLookupError(errno.ESRCH, "synthetic ESRCH")):
        def limited(self, *args, **kwargs):
            if self == target:
                raise error
            return original(self, *args, **kwargs)
        with patch.object(Path, 'read_text', limited):
            row = coordinator.proc_usage(process)
        assert row['io_unavailable'] == {'kind': type(error).__name__, 'errno': error.errno}, row
        assert 'io' not in row and row['cpu_ticks'] >= reference['cpu_ticks'] and row['pid'] == pid
        assert row['VmRSS'] > 0 and row['start_ticks'] == process.identity['start_ticks']
    assert coordinator.proc_usage(SimpleNamespace(pid=pid, identity={'start_ticks': -1}))['identity_changed']
    return {'EACCES_ENOENT_ESRCH_io_partial_rows': True, 'other_process_counters_retained': True,
            'reused_identity_refused': True}


def origin_fixture(directory):
    worker_file = repo / 'experiments/ipa_eight/benchmark_worker.py'
    tree = ast.parse(worker_file.read_text())
    names = {'continuation', 'checkpoint_receipt', 'evaluate'}
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in tree.body} == names
    read_json = lambda source: json.loads(source.read_text())
    json_file = lambda dest, value: dest.write_text(json.dumps(value))
    file_hash = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    def native(config, weights, split, conditions, count, output, measurement):
        assert config['checkpoint_identity'] == {'synthetic_asset': True}
        assert weights == {'weights': 'placeholder'} and split == 'validation' and conditions == ['Normal']
        output.mkdir()
        json_file(output / 'ipa_validation_axis.json', {'history_lengths': [18] * count})
        measurement.update(start_monotonic_ns=1, end_monotonic_ns=2)
        return {'Normal': {'users': count}}
    state_holder = {}
    module = SimpleNamespace(evaluate_checkpoint=native)
    namespace = {'read_json': read_json, 'json_file': json_file, 'file_hash': file_hash,
                 'route_module': lambda _config: module, 'torch': SimpleNamespace(
                     load=lambda path, **_: copy.deepcopy(state_holder['state'])),
                 'gc': gc, 'os': os, 'time': time, 'Path': Path}
    exec(compile(tree, str(worker_file), 'exec'), namespace)
    original = capture / 'run/solo-llama-qu/llama-qu-01'
    real_identity = read_json(original / 'identity.json')
    original_cfg = read_json(original / 'effective.json')
    next_commit = '418af296' + '0' * 32
    next_cfg = {**original_cfg, 'source_commit': next_commit}
    original_job = real_identity['job_id']
    previous_commit = real_identity['source_commit']
    args = SimpleNamespace(job='ipa-eight-bench-simulated-r1', commit=next_commit,
                           unit=real_identity['unit'], method=real_identity['method'],
                           checkpoint_origin=(original_job, previous_commit), checkpoint_from=directory / 'source')
    args.checkpoint_from.mkdir()
    checkpoint = args.checkpoint_from / 'step-4.pt'
    checkpoint.write_bytes(b'synthetic content')
    receipt = {'sha256': file_hash(checkpoint), 'file': str(checkpoint), 'step': 4}
    json_file(args.checkpoint_from / 'training_complete.json', {'checkpoint': receipt})
    json_file(args.checkpoint_from / 'identity.json', real_identity)
    original_args = SimpleNamespace(**(vars(args) | {'job': original_job, 'commit': previous_commit}))
    good_state = {'config': original_cfg, 'mode': original_cfg['mode'], 'step': 4,
                  'continuation': namespace['continuation'](original_args, original_cfg, real_identity['inputs'], 4),
                  'identity': {'synthetic_asset': True}, 'parameters': {'weights': 'placeholder'}}
    def attempt(label, args, config, mutated_state=None, error_expected=None):
        args = SimpleNamespace(**(vars(args) | {'output': directory / label}))
        args.output.mkdir()
        state_holder['state'] = mutated_state or good_state
        try:
            namespace['evaluate'](args, config, SimpleNamespace(stage=lambda _: nullcontext()))
        except ValueError as exc:
            if error_expected and error_expected in str(exc):
                return
            raise
        assert error_expected is None
        assert read_json(args.output / 'evaluation.json')['Normal']['users'] == original_cfg['evaluation_rows']
        assert read_json(args.output / 'evaluated_checkpoint_origin.json')['job_id'] == original_job
    attempt('match', args, next_cfg)
    missing_origin = SimpleNamespace(**(vars(args) | {'checkpoint_origin': None}))
    attempt('missing-origin', missing_origin, next_cfg, error_expected='provenance')
    same_job = SimpleNamespace(**(vars(args) | {'job': original_job, 'commit': previous_commit,
                                               'checkpoint_origin': None}))
    attempt('same-job', same_job, original_cfg)
    attempt('wrong-cursor', args, next_cfg,
            {**good_state, 'continuation': {**good_state['continuation'], 'schedule_sha256': 'unexpected'}},
            error_expected='provenance')
    attempt('wrong-profile', args, {**next_cfg, 'group': 999}, error_expected='provenance')
    checkpoint.write_bytes(b'changed content')
    attempt('wrong-hash', args, next_cfg, error_expected='checkpoint changed')
    return {'uses_captured_r0_config_identity_metadata': True, 'mock_checkpoint_tensor_content': True,
            'matching_cross_job_origin_and_legacy_same_job_origin_pass': True,
            'missing_origin_mutated_cursor_profile_hash_rejected': True}


with TemporaryDirectory() as directory:
    print(json.dumps({'proc_fixture': proc_fixture(), 'origin_fixture': origin_fixture(Path(directory))},
                     indent=2, sort_keys=True))
