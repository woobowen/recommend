"""Read only local exports. From the parent of ed/, do/ and main/ run python3 grid/grid_audit.py."""
import ast
import csv
import hashlib
import json
import platform
import re
import sys
import time
from pathlib import Path
import yaml

start = time.perf_counter()
ed = Path('ed/5seed Results/delivery')
do = Path('do/Baseline Results')
d = do / 'GRID SID Order'
f = d / 'Follow-up'
i = do / 'Instruments GRID Qwen/run'
m = Path('main/Baseline Results/Instruments GRID Qwen/Seeds 43 and 44/run')
res = {'python':sys.version, 'machine':platform.machine(),'yaml':yaml.__version__,
       'inputs':{'do':'86642e8f976b09d695827e0092b3229390232593','ed':'a614d9f13871a90c7f4629bf1bf1f7cecfecdee2','main':'3632b0524ebf6ac09b87b53945025bf4334aaff1'},
       'round_0_note':'Exploratory discovery included test-only prior_suffix CSV and encountered KeyError val/recall@5. Explicitly select training jobs below; supplement jobs are checked separately.', 'runs':{}}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def compare(base, files):
    issues = {}
    for key,digest in files.items():
        p=base/key
        if not p.is_file():
            issues[key]='not available in export'
        elif sha(p)!=digest:
            issues[key]={'expected':digest,'actual':sha(p)}
    return {'root':str(base),'entries':len(files),'exact':len(files)-len(issues),'exceptions':issues}
def take(root, cols):
    return {k:root[k] for k in cols.split()}
sources={}
def run(name, path, origin=None, pre=None, suffix=None, suffixbase=None):
    native=origin in (i,m)
    v=path/'csv/version_0'
    h=yaml.safe_load((v/'hparams.yaml').read_bytes())
    cfg=path/('.hydra/config.yaml' if origin is None or native else 'config.yaml')
    orig=yaml.safe_load(cfg.read_bytes())
    mp=(origin if native else path)/'source_manifest.json'
    man=read(mp)
    if origin is None:
        origin=ed/'source_snapshots'/man['sha256']
        assert hashlib.sha256(json.dumps(man['files'],sort_keys=True).encode()).hexdigest()==man['sha256']
        man=man['files']
    record=read(path/'stage_result.json')
    runinfo={'run':str(path),'config':str(cfg),'config_sha':sha(cfg),'hparams_sha':sha(v/'hparams.yaml'),
             'manifest_path':str(mp),'manifest_sha':sha(mp),'source_check':compare(origin,man)}
    if pre:
        match=sha(mp)==sha(pre/'source_manifest.json')
        evidence=next(pre.glob('*_checks.json'))
        runinfo['preflight']={'path':str(evidence),'same_manifest_bytes':match,
                               'same_manifest_fields':read(pre/'source_manifest.json')==man,'observed_checks':read(evidence)}
    if suffix:
        sm=read(suffix/'source_manifest.json')
        runinfo['suffix']={'path':str(suffix),'same_manifest':sm['historical_files']==man,
                           'same_config_hash':sm['historical_config_sha256']==sha(cfg),
                           'eval_check':compare(suffixbase,sm['evaluation_files'])}
    model=h['model']
    dm=h['data_loading']['datamodule']
    tr=dm['train_dataloader_config']
    t=h['trainer']
    runinfo.update(seed=h['seed'],model=model['_target_'],params=take(h,'model/params/total model/params/trainable model/params/non_trainable'),
                   trainer=take(t,'precision deterministic devices max_epochs max_steps val_check_interval accumulate_grad_batches num_sanity_val_steps'),
                   checkpoint=take(h['callbacks']['model_checkpoint'],'monitor mode save_top_k save_weights_only'),
                   stop=take(h['callbacks']['early_stopping'],'monitor patience min_delta mode'),
                   no_resume=orig['ckpt_path'] is None and h['ckpt_path'] is None,
                   resolved_cfg_vs_logged_equal={k:h[k]==orig[k] for k in ('seed','model','data_loading','trainer','callbacks')},
                   optimizer=model['optimizer'],scheduler=model['scheduler'],loss=model['loss_function'],
                   evaluator=model['evaluator'],beam=model.get('top_k_for_generation','tiger_generation_model.py: default 10'),
                   encoder=model.get('huggingface_model',{}).get('config'),decoder=model.get('decoder_config') or model['decoder']['config'],
                   mlp_layers=model['mlp_layers'],user_bins=model['num_user_bins'],
                   train=take(tr,'batch_size_per_device num_workers sequence_length padding_token masking_token drop_last should_shuffle_rows collate_fn'))
    sid=model['codebooks']['_args_'][0]['file_path']
    runinfo['sid_same_path_by_split']={k:dm[k+'_dataloader_config']['dataset_config']['semantic_id_map']['sequence_data']['_args_'][0]['file_path']==sid for k in ('train','val','test')}
    normalized=json.dumps(dm,sort_keys=True).replace(sid,'<SID>').replace(h['paths']['data_dir'],'<DATA>')
    runinfo['datamodule_normalized_sha256']=hashlib.sha256(normalized.encode()).hexdigest()
    vals=[(int(r['step'])+1,float(r['val/recall@5'])) for r in csv.DictReader((v/'metrics.csv').open()) if r['val/recall@5']]
    best,score=max(vals,key=lambda x:x[1])
    last=record.get('global_step',record.get('train_steps'))
    ckstep=int(re.search(r'step=(\d+)',record['checkpoint'])[1])
    runinfo['selection']={'csv_sha256':sha(v/'metrics.csv'),'validation_rows':len(vals),'first_max_step':best,
        'best_value':score,'ties':[j for j,x in vals if x==score],'saved_step':ckstep,'final_step':last,
        'grid_100':list(range(100,last+1,100))==[j for j,x in vals],
        'step_matches':ckstep==best,'score_matches':record['best_validation_recall5']==score if 'best_validation_recall5' in record else None,
        'end_after_ten_checks':last==best+1000,
        'nominal_source_rows_to_best_if_all_full':best*t['accumulate_grad_batches']*tr['batch_size_per_device']}
    if (path/'events.jsonl').exists():
        events=[json.loads(l) for l in (path/'events.jsonl').read_text().splitlines()]
        bs=[r['actual_batch_size'] for r in events if 'actual_batch_size' in r]
        runinfo['batch_size_samples']={'count':len(bs),'min':min(bs),'max':max(bs),'first':bs[0]} if bs else None
        val_events=[(r.get('global_step',r.get('step')),r['metrics']['val/recall@5']) for r in events if r['state'] in ('validation_completed','validated')]
        runinfo['val_event_count']=len(val_events)
        runinfo['val_csv_equals_events']=vals==val_events
    res['runs'][name]=runinfo
    for key,digest in man.items():
        if key.endswith('.py') and ('/src/' in '/'+key or key.endswith(('protocol.py','sid_order_shuffle_model.py','decoder_only.py','causal_encoder.py'))):
            basename=re.sub('^.*?((?:src|codex)/.*)$',r'\1',key)
            if basename.endswith(('decoder_only.py','causal_encoder.py')):
                basename=Path(key).name
            sources.setdefault(basename,{}).setdefault(digest,[]).append(name)
for domain in ('beauty','toys'):
    for seed in range(42,47):
        run(f'{domain}-ED-{seed}',ed/f'runtime_records/{domain}/shuffle/seed_{seed}')
run('instruments-ED-42',i/'formal',i)
for seed in (43,44):
    run(f'instruments-ED-{seed}',m/f'seed_{seed}/formal',m)
for domain in ('beauty','instruments'):
    for arch in ('causal','decoder'):
        key=f'{arch}-{domain}'
        if key=='decoder-beauty':
            root=do/'Beauty GRID Decoder Only'
            stage,runtime,pre='formal_v1','runtime_v3','preflight_v3'
        else:
            root=d/key
            stage,runtime,pre='formal','runtime','attempts/'+(domain+'_' if arch=='causal' else '')+'preflight_v1'
        run(f'{domain}-{arch}-42',root/stage/'run',root/runtime,root/pre/'run',
            f/'prior_suffix'/key/'formal_v1/run',f/'prior_suffix/runtime_v2')
for domain,seed in [('instruments',43),('toys',42)]:
    for arch in ('causal','decoder'):
        key=f'{domain}-{arch}-seed{seed}'
        root=f/'followup'/key
        version='v3' if key=='toys-decoder-seed42' else 'v2'
        run(key,root/'formal_v1/run',root.parent/('runtime_'+version),root/('preflight_'+version)/'run',
            root/'keep1_formal_v1/run',root.parent/'keep1_runtime_v1')
res['shared_module_sha256_to_runs']={k:{h:sorted(set(j)) for h,j in v.items()} for k,v in sorted(sources.items())}
control=d/'causal-instruments/formal/run/bidirectional_control'
res['native42_control_matches_all_Normal_floats']=read(control/'stage_result.json')['test_metrics']['unshuffle']['metrics']==read(i/'formal/stage_result.json')['test_metrics'][0]
a=(do/'Beauty GRID Decoder Only/runtime_v3/decoder_only.py').read_text()
b=(d/'decoder-instruments/runtime/decoder_only.py').read_text()
res['DO_equal_except_error_message']=a.replace('This experiment uses the Beauty baseline without user embeddings','This configuration requires the GRID baseline without user embeddings')==b
res['time_seconds']=time.perf_counter()-start
print(json.dumps(res,ensure_ascii=False,indent=2,allow_nan=False))
