"""Native Lightning B0 pipeline with explicit, disjoint pilot and formal purposes."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IPA = HERE.parent / 'ipa_eight'
SET = json.loads((HERE / 'settings.json').read_text())
os.environ['PROJECT_ROOT'] = str(ROOT)
import torch
from experiments.ipa_eight.grid_route import grid_identity, e_grid, GridDecoderOnly
from .model import BidirectionalHistoryDO
import lightning as L
from lightning.pytorch.callbacks import Callback
from hydra.utils import instantiate
from omegaconf import OmegaConf
import src.utils.custom_hydra_resolvers
from src.utils.launcher_utils import pipeline_launcher
from transformers.models.t5 import modeling_t5
from transformers import cache_utils


def save(path, record):
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False, default=str) + '\n')
    tmp.replace(path)


def append(path, **event):
    with path.open('a') as f:
        print(json.dumps(event, allow_nan=False), file=f)


def tick():
    torch.cuda.synchronize()
    return time.monotonic()


def gpu():
    def query(mode, cols):
        return subprocess.check_output(['nvidia-smi', '--query-' + mode + '=' + cols,
                                        '--format=csv,noheader,nounits'], text=True).splitlines()
    return dict(utc_epoch=time.time(), pid=os.getpid(), device=os.environ['CUDA_VISIBLE_DEVICES'],
                gpu=query('gpu', 'index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu'),
                processes=query('compute-apps', 'gpu_uuid,pid,used_memory'))


def peak():
    return dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


def config(domain, unit, data, sid, out, pilot):
    source = IPA / unit['assets']['native_config']
    raw = OmegaConf.load(source)
    assert raw.model.dataset_name == domain and raw.seed == SET['seed'] and raw.ckpt_path is None
    assert raw.model.eval_seed == 2026 and not raw.model.shuffle_embedding_on_test
    assert raw.trainer.val_check_interval == 1600 and raw.trainer.accumulate_grad_batches == 16
    assert raw.trainer.max_steps == 320000 and raw.trainer.deterministic and raw.sequence_length == 120
    # Archived configs are resolved, including values duplicated under datamodule.
    text = source.read_text().replace(raw.semantic_id_path, str(sid)).replace(raw.data_dir, str(data))
    cfg = OmegaConf.create(text)
    cfg.paths.update(dict(output_dir=str(out), log_dir=str(out/'logs'), profile_dir=str(out/'profile'),
                          metadata_dir=str(out/'metadata'), work_dir=str(ROOT), root_dir=str(e_grid.NATIVE)))
    cfg.id = 'grid-bido/' + domain + '/' + out.name
    cfg.trainer.default_root_dir = cfg.logger.csv.save_dir = str(out)
    cfg.callbacks.model_checkpoint.dirpath = str(out/'checkpoints')
    cfg.model._target_ = 'experiments.grid_bido.model.BidirectionalHistoryDO'
    cfg.model.purpose = SET['purpose'] if pilot else 'formal-b0'
    cfg.model.sid_sha256 = e_grid.sha256(sid)
    if pilot:
        cfg.trainer.update(SET['pilot'])
    assert '/home/jcy/' not in OmegaConf.to_yaml(cfg)
    return cfg


def read_axes(data, sid, domain):
    """Independent synchronous TFRecord read for mapping and denominator checks."""
    axes, stats = {}, {}
    for split in ('train', 'validation', 'test'):
        rows = list(e_grid.interaction_rows(data, sid.size(1), split))
        lengths = [min(len(x), 30)-1 for _, x in rows]
        stats[split] = dict(rows=len(rows), distinct=len({u for u, _ in rows}),
                            histories=Counter(lengths),
                            batch_max=Counter(max(lengths[i:i+8]) for i in range(0, len(rows), 8)))
        if split != 'train':
            assert len(rows) == SET['domains'][domain][1] == stats[split]['distinct']
            assert min(lengths) > 0
            axes[split] = rows
    return axes, stats


def inspect_batch(batch):
    x, y = batch
    codes = x.transformed_sequences['sequence_data']
    target = y.labels['sequence_data'].reshape(-1, 4)
    valid = x.mask.bool()
    lengths = valid.sum(1)
    assert codes.shape == valid.shape and codes.shape[1] == 120
    ok = (valid == codes.ne(-1)) & (valid == (torch.arange(120, device=codes.device) < lengths[:, None]))
    assert (ok.all() & (lengths % 4 == 0).all() & (lengths >= 4).all() & (lengths <= 116).all()
            & (target >= 0).all() & (target < 256).all())
    return codes, target, lengths // 4


class Evidence(Callback):
    def __init__(self, out, axes, sid):
        self.out, self.axes, self.sid = out, axes, sid
        self.catalog = {tuple(row): i for i, row in enumerate(sid.T.tolist())}
        self.validation, self.micros, self.gradients = [], [], []
        self.sample = None
        self.phase = None

    def log_gpu(self, phase, step):
        append(self.out/'gpu.jsonl', phase=phase, step=step, **gpu())

    def on_train_start(self, trainer, pl_module):
        opt, = trainer.optimizers
        assert type(opt) is torch.optim.Adam and not trainer.lr_scheduler_configs
        assert [id(p) for g in opt.param_groups for p in g['params']] == [id(p) for p in pl_module.parameters()]
        assert opt.param_groups[0]['lr'] == .001 and opt.param_groups[0]['weight_decay'] == .0001
        self.log_gpu('start', trainer.global_step)
        self.start = tick()
        torch.cuda.reset_peak_memory_stats()

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        norms = torch.stack([p.grad.detach().norm() for p in pl_module.parameters()])
        self.gradients.append(norms.cpu())
        assert torch.isfinite(norms).all() and norms.max() > 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        b = batch[0] if not hasattr(batch[0], 'mask') else batch
        _, _, lengths = inspect_batch(b)
        loss = float(pl_module.last_ce)
        assert math.isfinite(loss) and len(lengths) <= 128
        self.micros.append([loss, len(lengths), int(lengths.max())])
        if len(self.micros) < 16:
            return
        step = trainer.global_step
        grad = self.gradients[-1]
        event = dict(step=step, utc_epoch=time.time(), seconds=tick()-self.start,
                     mean_ce=sum(x[0] for x in self.micros)/16, micros=self.micros,
                     grad_norm=float(grad.norm()), min_tensor_grad=float(grad.min()), **peak())
        append(self.out/'updates.jsonl', **event)
        if step == 1 or step % 10 == 0:
            self.log_gpu('train', step)
            print('update', step, event['mean_ce'], event['seconds'], event['allocated'], flush=True)
        self.micros = []
        self.start = tick()
        torch.cuda.reset_peak_memory_stats()

    def begin(self, trainer, model, name):
        self.phase, self.n, self.batch_times = name, 0, []
        self.log_gpu(name+'-start', trainer.global_step)
        self.wall = self.prev = tick()
        torch.cuda.reset_peak_memory_stats()
        model.capture = self.capture

    def capture(self, ids, scores, use_cache):
        assert use_cache and ids.shape[1:] == (10, 4) and torch.isfinite(scores).all()
        self.pred = (ids.tolist(), scores.tolist(), torch.topk(scores, 5).indices.tolist(),
                     torch.topk(scores, 10).indices.tolist())

    def record(self, model, batch, idx):
        codes, target, lengths = inspect_batch(batch)
        uids = batch[0].transformed_sequences['user_id'][:, 0].tolist()
        split = 'validation' if self.phase.startswith('val-') else 'test'
        if self.sample is None and split == 'test' and int(lengths.min()) < int(lengths.max()):
            self.sample = deepcopy(batch)
        ids, scores, k5, k10 = self.pred
        self.pred = None
        rows = []
        for i, (uid, seq, gold, n) in enumerate(zip(uids, codes.tolist(), target.tolist(), lengths.tolist())):
            raw_uid, raw = self.axes[split][self.n]
            assert raw_uid == uid and n == len(raw[-30:-1])
            assert self.sid[:, raw[-1]].tolist() == gold
            assert self.sid.T[list(raw[-30:-1])].flatten().tolist() == seq[:4*n]
            perm = model.protocol_last_permutation[i].tolist() if model.shuffle_embedding_on_test else None
            if perm:
                assert all(p == [0,1,2,3] for p in perm[n:])
            rows.append(dict(index=self.n, uid=uid, n=n, target=gold, target_item=raw[-1],
                             history_sha=hashlib.sha256(bytes(seq[:4*n])).hexdigest(), perm=perm[:n] if perm else None,
                             ids=ids[i], scores=scores[i], items=[self.catalog.get(tuple(x)) for x in ids[i]],
                             top5=k5[i], top10=k10[i]))
            self.n += 1
        self.batch_times.append(tick()-self.prev)
        append(self.out/(self.phase+'.jsonl'), batch=idx, ce=float(model.last_ce), rows=rows,
               seconds=self.batch_times[-1], peak=peak()['allocated'])
        self.prev = time.monotonic()

    def end(self, trainer, model):
        elapsed = tick()-self.wall
        model.capture = None
        record = dict(phase=self.phase, step=trainer.global_step, rows=self.n, batches=len(self.batch_times),
                      seconds=elapsed, metrics={k:float(v) for k,v in trainer.callback_metrics.items()
                                               if k.startswith(('test/', 'val/'))}, **peak())
        self.log_gpu(self.phase+'-end', trainer.global_step)
        print(record, flush=True)
        self.start = tick()
        torch.cuda.reset_peak_memory_stats()
        return record

    def on_validation_start(self, trainer, pl_module):
        assert not pl_module.shuffle_embedding_on_test
        self.begin(trainer, pl_module, f'val-{trainer.global_step}')

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self.record(pl_module, batch, batch_idx)

    def on_validation_end(self, trainer, pl_module):
        self.validation.append(self.end(trainer, pl_module))
        save(self.out/'validation.json', self.validation)

    def on_test_start(self, trainer, pl_module):
        self.begin(trainer, pl_module, self.condition)

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self.record(pl_module, batch, batch_idx)

    def on_test_end(self, trainer, pl_module):
        self.last_test = self.end(trainer, pl_module)


def profile(model, axes, sid, out):
    """Length probes after result capture. No step or checkpoint write."""
    rows = sorted(axes['test'], key=lambda x: -len(x[1]))
    measurements = []
    for n in (1, 5, 10, 20):
        group = [(u,x) for u,x in rows if len(x)>n][:8]
        if len(group) < 8:
            continue
        ids = torch.full((8,120), -1, dtype=torch.long)
        for j, (_, x) in enumerate(group):
            ids[j,:4*n] = sid.T[list(x[-n-1:-1])].flatten()
        gold = torch.stack([sid[:, x[-1]] for _,x in group]).cuda()
        ids = ids.cuda()
        fields = dict(input_ids=ids, attention_mask=ids.ne(-1).long(),
                      user_id=torch.tensor([[u] for u,x in group], device='cuda'))
        for mode in ('generate', 'forward_backward'):
            model.train(mode != 'generate')
            times, peaks = [], []
            copies = 1 if mode == 'generate' else 16
            inp = {k:v.repeat(copies,1) for k,v in fields.items()}
            y = gold.repeat(copies,1)
            for it in range(5):
                model.zero_grad(set_to_none=True)
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                start = tick()
                if mode == 'generate':
                    model.generate(**inp)
                else:
                    h = model(**inp, future_ids=y)
                    loss = sum(model.loss_function(head(h[:,j]),y[:,j]) for j,head in enumerate(model.output_heads))
                    loss.backward()
                    del h, loss
                times.append(tick()-start)
                peaks.append(peak()['allocated'])
            model.zero_grad(set_to_none=True)
            measurements.append(dict(mode=mode, histories=n, batch=8*copies, base=base, seconds=times,
                                     allocated=peaks, sample='eight longest test rows, cropped, tiled for backward'))
    model.eval()
    save(out/'lengths.json', measurements)


def restore_checks(model, cfg, weights, unit, sid, probe, initial, init_hash, out):
    from .checks import verify
    model.cuda().eval()
    model.shuffle_embedding_on_test = model.is_testing = False
    model._permutation_cache.clear()
    model.suffix_start = None
    model.on_load_checkpoint(weights)
    model.load_state_dict(weights['state_dict'], strict=True)
    opt = model.optimizer(params=model.parameters())
    opt.load_state_dict(weights['optimizer_states'][0])
    assert len(opt.state) == len(list(model.parameters()))
    assert all(int(s['step']) == weights['global_step'] for s in opt.state.values())
    assert all(torch.isfinite(s['exp_avg']).all() and torch.isfinite(s['exp_avg_sq']).all()
               for s in opt.state.values())
    for key in model.identity:
        try:
            model.on_load_checkpoint({'grid_identity': {**model.identity, key:'mismatch'}})
        except ValueError:
            continue
        raise AssertionError('foreign checkpoint accepted')
    dcfg = deepcopy(cfg.model)
    del dcfg.sid_sha256, dcfg.purpose
    dcfg._target_ = 'experiments.ipa_eight.grid_sources.native_decoder.GridDecoderOnly'
    L.seed_everything(42, workers=True)
    instantiate(cfg.data_loading.datamodule)
    original = instantiate(dcfg)
    assert type(original) is GridDecoderOnly and init_hash == e_grid.state_digest(original)
    assert original.optimizer(params=original.parameters()).defaults == opt.defaults
    assert [k for k,p in original.named_parameters()] == [k for k,p in model.named_parameters()]
    unchanged = [k for k,p in model.named_parameters() if torch.equal(p.cpu(), initial[k])]
    assert not unchanged
    old = torch.load(unit['assets']['checkpoint'], map_location='cpu', weights_only=False)
    assert old['global_step'] == unit['assets']['checkpoint_step']
    original.load_state_dict(old['state_dict'], strict=True)
    result = dict(identical_initial_state=init_hash, archived_D_step=old['global_step'],
                  archived_D_state=e_grid.state_digest(original), best_state=e_grid.state_digest(model),
                  best_step=weights['global_step'], optimizer_restored_states=len(opt.state),
                  rejected_mismatches=list(model.identity), unchanged_tensors=unchanged,
                  max_grad_by_tensor=dict(zip(initial,torch.stack(probe.gradients).amax(0).tolist())))
    assert min(result['max_grad_by_tensor'].values()) > 0
    save(out/'restore.json', result)
    del opt
    assert probe.sample is not None
    save(out/'checks.json', verify(model, probe.sample, original.cuda().eval(), sid))


def run(domain, out, commit, pilot=True):
    out.mkdir(parents=True, exist_ok=False)
    unit = json.loads((IPA/'grid_units.json').read_text())[f'grid-{domain}-decoder-42']
    assert sys.executable == unit['assets']['python'] and torch.cuda.device_count() == 1
    assert version('transformers') == '4.47.0' and version('lightning') == '2.5.0'
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    stamp = time.time()
    save(out/'runtime.json', dict(argv=sys.argv, commit=commit, host=socket.gethostname(),
         job=os.environ['GRID_JOB_ID'], pid=os.getpid(), cwd=Path.cwd(), executable=sys.executable,
         python=sys.version, gpu=gpu(), torch=torch.__version__, cuda=torch.version.cuda,
         versions={k:version(k) for k in ('transformers','lightning','tensorflow-cpu','hydra-core','torchmetrics')},
         imports={m.__name__:str(m.__file__) for m in list(sys.modules.values()) if getattr(m,'__file__',None)
                  and str(m.__file__).startswith(str(ROOT))},
         transformers_sources={m.__name__:e_grid.sha256(Path(m.__file__)) for m in (modeling_t5,cache_utils)}))
    ck, old_hash, sidpath, sid_hash, data, files, binding, source = grid_identity(unit)
    sid = torch.load(sidpath, map_location='cpu', weights_only=True)
    assert sid.dtype == torch.long and list(sid.shape) == [4, SET['domains'][domain][0]]
    assert sid.min() >= 0 and sid.max() == 255 and len(set(map(tuple,sid.T.tolist()))) == sid.size(1)
    axes, stats = read_axes(data, sid, domain)
    save(out/'inputs.json',dict(unit=unit, sha=old_hash, path=ck, sid=sidpath, sid_sha=sid_hash,
         unique=sid.size(1), maxima=sid.max(1).values.tolist(), data=data, verified=files, binding=binding,
         source=source, axes=stats))
    formal = config(domain,unit,data,sidpath,out.parent/('formal-template-'+domain),False)
    OmegaConf.save(formal, out/'formal-template.yaml', resolve=True)
    cfg = config(domain,unit,data,sidpath,out,pilot)
    OmegaConf.save(cfg, out/'effective.yaml', resolve=True)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('medium')
    with pipeline_launcher(cfg) as p:
        model, trainer = p.model, p.trainer
        assert type(model) is BidirectionalHistoryDO and not model.should_check_prefix
        assert model.top_k_for_generation == 10 and torch.equal(model.codebooks,sid.T)
        assert sum(x.numel() for x in model.parameters()) == 12340800 and all(x.requires_grad for x in model.parameters())
        initial = {k:v.detach().clone() for k,v in model.named_parameters()}
        init_hash = e_grid.state_digest(model)
        probe = Evidence(out, axes, sid)
        trainer.callbacks.append(probe)
        print(domain, model.identity, init_hash, flush=True)
        start = tick()
        trainer.fit(model,datamodule=p.datamodule,ckpt_path=None)
        fit_seconds = tick()-start
        assert model.shuffle_calls == 0 and not probe.micros and len(probe.gradients)==trainer.global_step
        if pilot:
            assert trainer.global_step == 100 and len(probe.validation)==1 and probe.validation[0]['rows']==2048
        best = Path(trainer.checkpoint_callback.best_model_path).resolve()
        assert best.is_relative_to(out) and best.is_file()
        sha = e_grid.sha256(best)
        weights = torch.load(best, map_location='cpu', weights_only=False)
        assert weights['grid_identity'] == model.identity
        best_val = max(probe.validation, key=lambda v:v['metrics']['val/recall@5'])
        assert weights['global_step'] == best_val['step']
        assert best_val['metrics']['val/recall@5'] == float(trainer.checkpoint_callback.best_model_score)
        info = dict(domain=domain, identity=model.identity, commit=commit, fit_seconds=fit_seconds,
                    updates=trainer.global_step, best=best, sha256=sha, checkpoint_bytes=best.stat().st_size,
                    best_step=weights['global_step'], best_val=best_val, test={}, completed=False)
        save(out/'result.json',info)
        for name,(count, suffix) in SET['conditions'].items():
            L.seed_everything(2026, workers=True)
            probe.condition = name
            model._permutation_cache.clear()
            model.suffix_start = suffix
            model.hierarchies_to_shuffle = count or 3
            model.shuffle_embedding_on_test = bool(count)
            before = model.shuffle_calls
            start = tick()
            metrics, = trainer.test(model, datamodule=p.datamodule, ckpt_path=str(best))
            elapsed = tick()-start
            calls = model.shuffle_calls-before
            rec = probe.last_test
            assert rec['rows'] == (1024 if pilot else len(axes['test']))
            assert calls == (2*rec['batches'] if count else 0)
            assert all(map(math.isfinite, metrics.values())) and e_grid.sha256(best)==sha
            info['test'][name] = dict(rec, total_seconds=elapsed, metrics=metrics, calls=calls, sha256=sha)
            save(out/'result.json',info)
        if pilot:
            restore_checks(model,cfg,weights,unit,sid,probe,initial,init_hash,out)
            profile(model, axes,sid,out)
        info.update(completed=True, wall_seconds=time.time()-stamp)
        save(out/'result.json',info)
        print('finished',domain,info['wall_seconds'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('domain', choices=SET['domains'])
    parser.add_argument('out',type=Path)
    parser.add_argument('commit')
    parser.add_argument('--authorized-formal-b0',action='store_true',
                        help='only for separately authorized future jobs')
    args = parser.parse_args()
    run(args.domain,args.out.resolve(),args.commit,not args.authorized_formal_b0)
