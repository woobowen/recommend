"""Read-only replay of the retained Instruments QF failure. No evaluation or formal updates."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

# Invoke from the frozen original cwd. This script is external to that release.
sys.path.insert(0, os.getcwd())
from experiments.ipa_eight.formal_dispatch import GPU0, lease_gpu, gpu_snapshot, DATA
from experiments.ipa_eight.lifecycle.compile_workers import close_compile_workers

PARENT = 'e73fd021ef48fcf033692c18a43312c65c304713'
UNIT = 'grid-instruments-decoder-42-qf'
BASE = DATA / 'formal-runs/ipa-72-grid-1-pu-20261210'
OLD = BASE / 'jobs' / UNIT / 'attempt-001'
ROW = 124774
EXPECTED = 'old/current candidate replay differs by 0.010052144527435303 at row 124774'


def check(condition, why):
    if not condition:
        raise RuntimeError(why)


def inspect_failure(out):
    import torch
    from experiments.ipa_eight import grid_route, formal_grid as fg, probe
    from experiments.experiment_e.runtime import Stages, restore, save, json_file

    config = fg.effective_config(fg.read_json(OLD / 'job.json'))
    check(config == fg.read_json(OLD / 'effective.json') and config['source_commit'] == PARENT
          and config['id'] == UNIT and config['method'] == 'QF', 'source or config')
    check(torch.cuda.device_count() == 1 and os.getenv('CUDA_VISIBLE_DEVICES') == GPU0, 'visibility')
    probe.seed_all(config)
    route = grid_route.Route(config)
    rows = route.train_rows()
    schedule = fg.training_schedule(rows, route, config)
    check(schedule == config['schedule'], 'schedule')
    route.model.train()
    params = {n: p for n, p in route.model.named_parameters() if p.requires_grad}
    gen = probe.seed_all(config)
    opt = probe.make_optimizer(config, params)
    stages = Stages(out, False)
    checkpoint = OLD / 'last.pt'
    record = fg.file_record(checkpoint)
    check(record['sha256'] == '167b738c9190cd08fec28377379c028854909e1b3e5bd7764a85bb1385d820c0',
          'parent checkpoint changed')

    def continuation(step):
        return dict(id=UNIT, source_commit=PARENT, method='QF',
                    sample_schedule_sha256=schedule['identity'], windows_consumed=step*16)

    step0, state = restore(checkpoint, route, params, opt, gen, config, continuation(550), audit=True)
    validations = [fg.read_json(OLD / f'validation-{i:06d}/validation.json') for i in range(100, 501, 100)]
    check(step0 == 550 and state == dict(best=max(validations, key=lambda v:v['score']),
                                         validations=validations), 'selection')
    check(all(int(v['step']) == step0 for v in opt.state.values()) and len(opt.state) == len(params)
          and all(g['lr'] == config['lr'] for g in opt.param_groups), 'optimizer cursor')
    original = [json.loads(s) for s in (OLD / 'updates.jsonl').read_text().splitlines()]
    check(len(original) == 554 and [r['step'] for r in original] == list(range(1,555)) and
          sum((r['training_row_indices'] for r in original), []) == schedule['indices'][:8864], 'ledger')
    report = dict(checkpoint=record, step=step0, restore_audit=True, training_tensors=len(params),
                  adam_states=len(opt.state), lr=opt.param_groups[0]['lr'], source=PARENT,
                  device=GPU0, python=sys.executable, argv=sys.argv, cwd=os.getcwd(), pid=os.getpid(),
                  validation_steps=[v['step'] for v in validations], best=state['best']['step'],
                  previous_max=max((r['max_abs_ratio_delta'], r['step']) for r in original),
                  time=time.time(), replay=[])
    json_file(out / 'restore.json', report)
    excluded = {'pid','wall_sec','phase','start_monotonic_ns','end_monotonic_ns',
                'cuda_peak_allocated_B','cuda_peak_reserved_B'}

    def replay(step):
        stages.update = step
        for group in opt.param_groups:
            group['lr'] = config['lr'] * min(1.0, step / config['warmup'])
        return probe.train_update(route, rows, schedule['indices'][16*(step-1):16*step],
                                  opt, params, gen, config, stages, out,
                                  measurement={'phase':'diagnostic','pid':os.getpid()})

    for step in range(551,555):
        new = json.loads(json.dumps(replay(step)))
        prior = original[step-1]
        diff = sorted(k for k in (new.keys() | prior.keys()) - excluded if new.get(k) != prior.get(k))
        report['replay'].append(dict(step=step, different_fields=diff, ignored_runtime_fields=sorted(excluded),
                                     compared_fields=sorted(set(prior)-excluded)))
        json_file(out / 'restore.json', report)
        check(not diff, f'nonidentical replay at {step}: {diff}')
    # Seal the exact pre-555 state before touching its RNG or gradients.
    save(out / 'reconstructed-554.pt', route, params, opt, gen, 554, config, state, continuation(554))
    report['reconstructed'] = fg.file_record(out / 'reconstructed-554.pt')
    json_file(out / 'restore.json', report)

    def digest(value):
        return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

    def rng():
        return dict(candidate=digest(gen.get_state()), cuda=digest(torch.cuda.get_rng_state()),
                    cpu=digest(torch.get_rng_state()))

    captured = {}
    sample = route.sample
    def observe(row, n, generator):
        if row is not rows[ROW]:
            return sample(row, n, generator)
        captured['before'] = rng()
        captured['model_start'] = grid_route.e_grid.state_digest(route.model)
        captured['sample_training'] = route.model.training
        ids, old = sample(row,n,generator)
        captured.update(ids=ids, old=old, after=rng())
        return ids, old
    route.sample = observe
    try:
        replay(555)
    except ValueError as exc:
        (out / 'original-traceback.txt').write_text(traceback.format_exc())
        check(str(exc) == EXPECTED, str(exc))
    else:
        raise RuntimeError('original check did not fail')
    row = rows[ROW]
    ids, old = captured.pop('ids'), captured.pop('old')
    captured.update(model_end=grid_route.e_grid.state_digest(route.model), after_error=rng())
    head = dict(step=555, row=ROW, slot=schedule['indices'][8864:8880].index(ROW),
                input=route.row_key(row), target=route.target(row), candidates=ids.tolist(),
                old_logp=old.tolist(), **captured, torch_version=torch.__version__,
                cuda=torch.version.cuda, active_policy=route._active is route.model,
                precision=torch.get_float32_matmul_precision(), allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                comparisons={})
    check(head['model_start']==head['model_end'] and head['after_error']==head['after'], 'drift')
    with route.policy():
        head['current_training'] = route.model.training
        head['active_dropout'] = [n for n,m in route.model.named_modules()
                                  if isinstance(m,torch.nn.Dropout) and m.training]
        with torch.no_grad():
            history, mask = route._encode(row)
            prefixes = [route.model._sequence(history.expand(10,-1,-1),mask.expand(10,-1),
                        ids[:,:i] if i else None) for i in range(4)]
            full, pad, pos = prefixes[-1]
            head['prefixes'] = [dict(width=x.shape[1], positions=idx[0].tolist(),
                     same_embeddings=torch.equal(x,full[:,:x.shape[1]]),
                     same_mask=torch.equal(m,pad[:,:m.shape[1]]),
                     same_position=torch.equal(idx,pos[:,:idx.shape[1]])) for x,m,idx in prefixes]

        def measure(prefix, grad):
            with torch.set_grad_enabled(grad):
                if prefix:
                    fn = route.rollout_step(row)
                    logits = [fn(ids[:,:i]) for i in range(4)]
                else:
                    logits = route.action_logits(row,ids)
                dist = probe.log_distributions(logits)
                return torch.stack([p.gather(1,ids[:,i:i+1]).squeeze(-1) for i,p in enumerate(dist)],1).detach()
        try:
            for precision in [head['precision'],'highest']:
                torch.set_float32_matmul_precision(precision)
                ref = measure(True,False)
                for prefix in [False,True]:
                    for grad in [False,True]:
                        score = measure(prefix,grad)
                        delta = (score.sub(old).exp()-1).abs()
                        head['comparisons'][f'{precision}_{"prefix" if prefix else "full"}_grad{int(grad)}'] = dict(
                            selected=score.tolist(), delta_vs_old=delta.tolist(),
                            max_vs_old=delta.max().item(), max_vs_same_precision_prefix=float(
                                (score.sub(ref).exp()-1).abs().max()), worst=(delta==delta.max()).nonzero()[0].tolist())
        finally:
            torch.set_float32_matmul_precision(head['precision'])
    head['after_probes'] = rng()
    json_file(out / 'failure-replay.json',head)
    check(head['comparisons'][head['precision']+'_prefix_grad1']['max_vs_old'] <= 0.01,
          'prefix still fails')
    print('Reproduced original failure and measured paired path controls.',flush=True)


if __name__ == '__main__':
    check(Path.cwd() == (DATA/'releases'/PARENT).resolve(), 'run in parent release')
    job = json.loads((BASE/'queue.json').read_text())['jobs'][UNIT]
    check(job['state']=='FAILED' and len(job['attempts'])==1 and
          list(OLD.parent.glob('attempt-*'))==[OLD], 'unexpected recovery')
    lease = lease_gpu(GPU0)
    check(lease is not None, 'GPU leased')
    device = gpu_snapshot()[GPU0]
    check(not device['apps'] and device['free']>5000, 'GPU busy')
    out = Path(sys.argv[1])
    out.mkdir(mode=0o700)
    with lease, close_compile_workers():
        inspect_failure(out)
