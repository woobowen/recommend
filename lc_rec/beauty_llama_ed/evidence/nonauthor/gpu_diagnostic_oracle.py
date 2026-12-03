"""Summarize frozen diagnostic outputs independently of the generation acceptance gate."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(diagnostic, training, job):
    receipt = load(job / 'status.json')
    assert receipt['status'] == 'SUCCEEDED' and receipt['exit_code'] == 0
    assert receipt['cleanup']['verified'] and receipt['worker_may_be_live'] is False
    request = load(job / 'request.json')
    work = Path(request['cwd']) / 'lc_rec/beauty_llama_ed'
    inputs = {entry['path']: entry['sha256'] for entry in request['inputs']}
    assert sha(work / 'diagnose_beams.py') == inputs[str(work / 'diagnose_beams.py')]
    summary = load(diagnostic / 'summary.json')
    complete = load(training / 'complete.json')
    assert summary['status'] == 'DIAGNOSTIC_ONLY'
    assert summary['selection'] == complete['selected_sha256']
    for name, expected in summary['hashes'].items():
        path = work / name
        assert sha(path) == expected == inputs[str(path)]
    possibilities = load(diagnostic / 'raw-beam-candidates.json')
    forced = load(diagnostic / 'raw-forced-prefix-scores.json')
    assert summary['source_lengths'] == [79, 159]
    comparisons = []
    for index, cases in enumerate(forced):
        variants = [{tuple(ids): score for ids, score in group[index]} for group in possibilities.values()]
        root = {tuple(ids): score for ids, score in possibilities['cached_batched'][index]}
        paths = {}
        force_by_sid = {}
        self_allowed, cross_allowed, vocab_self, vocab_cross = 0., 0., 0., 0.
        for batch in cases:
            names = ['reused_cross_full_self', 'recomputed_cross_full_self', 'reused_cross_cached_self']
            self_allowed = max(self_allowed, *batch['self_cache_allowed_logprob_max'])
            cross_allowed = max(cross_allowed, *batch['cross_reuse_allowed_logprob_max'])
            vocab_self = max(vocab_self, batch['self_cache_logit_max'])
            vocab_cross = max(vocab_cross, batch['cross_reuse_logit_max'])
            for n, sid in enumerate(batch['sequences']):
                key = tuple(sid)
                assert key not in force_by_sid and len(key) == 5 and key[-1] == 2
                rows = [batch['per_token_logprob'][path][n] for path in names]
                assert all(len(row) == 5 and all(math.isfinite(v) for v in row) for row in rows)
                force_by_sid[key] = [sum(row) / 5. for row in rows]
        assert set(force_by_sid) == set().union(*variants)
        for name, values in zip(possibilities, variants, strict=True):
            common = set(values) & set(root)
            drift = max(abs(values[key]-root[key]) for key in common)
            assert summary['cohorts'][name][index]['common'] == len(common)
            assert summary['cohorts'][name][index]['max_common_abs'] == drift
            route = 2 if name.startswith('cached') else 0 if name.endswith('projected_cross') else 1
            teacher_error = max(abs(score-force_by_sid[key][route]) for key, score in values.items())
            paths[name] = dict(intersection=len(common), margin_between_two_lowest_cached_scores=
                               sorted(root.values())[1]-min(root.values()),
                               max_common_score_drift=drift,
                               fixed_prefix_score_error=teacher_error)
        cross_scores = max(abs(x[1]-x[0]) for x in force_by_sid.values())
        self_scores = max(abs(x[2]-x[0]) for x in force_by_sid.values())
        comparisons.append(dict(user=summary['users'][index], union=len(force_by_sid), paths=paths,
                                max_full_vocab_logit_delta=dict(self_cache=vocab_self, cross_reuse=vocab_cross),
                                max_allowed_logprob_delta=dict(self_cache=self_allowed, cross_reuse=cross_allowed),
                                max_fixed_prefix_score_delta=dict(self_cache=self_scores, cross_reuse=cross_scores)))
    visibility = summary['visibility']
    assert visibility['future_source_changes_first_token'] > 0
    assert visibility['changed_history_changes_early_decoder'] > 0
    assert all(visibility[k] == 0 for k in ('future_target_change_on_early', 'padding_change_on_encoder',
                                           'padding_change_on_decoder', 'other_user_change'))
    print(json.dumps(dict(status='DIAGNOSIS_CERTIFIED_ONLY', request_commit=request['capture_version'],
                          weight_sha256=summary['selection'], comparisons=comparisons,
                          visibility=visibility, resource=summary['resource']), allow_nan=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('diagnostic', 'training', 'job'):
        ap.add_argument(name, type=Path)
    args = ap.parse_args()
    run(args.diagnostic, args.training, args.job)


if __name__ == '__main__':
    main()
