"""Rebuild the optimizer ledger, check replay controls and verify native receipts from user-package evidence."""
import argparse
from pathlib import Path
import json
import csv
from datetime import datetime,timezone,timedelta
from hashlib import sha256
import math
import statistics
import sys

def read(path):
    return json.loads(path.read_bytes())

def jsonlines(path):
    with path.open('rb') as in_file:
        for row in in_file:
            yield json.loads(row)

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def require(ok, detail):
    if not ok:
        raise ValueError(detail)

def summary(rows):
    mx=max(rows,key=lambda v:v['max_abs_ratio_delta'])
    return dict(first=rows[0]['step'],last=rows[-1]['step'],count=len(rows),
                loss_mean=statistics.mean(t['total_loss'] for t in rows),
                final_loss=rows[-1]['total_loss'], max_ratio_delta=mx['max_abs_ratio_delta'],
                step_of_first_max=mx['step'], peak_reserved_B=max(t['cuda_peak_reserved_B'] for t in rows),
                peak_allocated_B=max(t['cuda_peak_allocated_B'] for t in rows),
                mean_wall_s=statistics.mean(t['wall_sec'] for t in rows),
                clipped=sum(t['gradient_clipped'] for t in rows),windows=sum(t['windows'] for t in rows))

def check_file(path,receipt):
    pred=receipt['predictions']
    require(pred['sha256']==digest(path) and pred['bytes']==path.stat().st_size,str(path))

def main(base,full_window=False):
    a=base/'attempt-001'
    b=base/'attempt-002'
    diag=base/'reproduction/diagnostic'
    c0=read(a/'effective.json')
    c1=read(b/'effective.json')
    request=read(base/'runner/request.json')
    uid='grid-instruments-decoder-42-qf'
    job=read(b/'job.json')
    old=read(base/'original-events.json')['events'][1]['event']
    require(old['exit_code']==1 and old['state']=='FAILED' and old['result'] is None and
            old['id']==job['id']==uid and job['method']=='QF' and job['seed']==42, 'job')
    require(c0==dict(c1,source_commit=old['source_commit']) and c1['source_commit']==request['capture_version']
            and read(a/'identity.json')['assets']==read(b/'identity.json')['assets'], 'runtime or assets')
    require(job['attempt']==2 and job['runner_job_id']==request['job_id'], 'attempt')
    require(c1['replay_ratio_tolerance']==0.01 and c1['candidate_seed']==42 and
            c1['candidate_chunk']==c1['group']==10 and c1['batch']==16 and c1['updates']==600,'settings')
    failed=read(diag/'failure-replay.json')
    replay=read(b/'replay-555.json')
    tolerance=c1['replay_ratio_tolerance']
    row=failed['row']
    step=failed['step']
    comparisons=failed['comparisons']
    require(all(failed[k]==replay[k] for k in ['step','row','slot','candidates','old_logp']), 'different candidates')
    require(failed['model_start']==failed['model_end'] and failed['after']==failed['after_error']==failed['after_probes']
            and failed['before']['candidate']!=failed['after']['candidate']
            and failed['current_training']==failed['sample_training']==False and not failed['active_dropout'],'policy')
    require(all(v['same_position'] and v['same_mask'] and v['same_embeddings'] for v in failed['prefixes']), 'prefix')
    regression=read(b/'launch.json')['regression']
    require(regression==read(base/('regression-'+c1['source_commit']+'.json')) and
            regression['samples']==replay['candidates'] and regression['negative_control_delta']>tolerance,'regression')
    raw=comparisons['medium_full_grad1']
    require(raw['max_vs_old']==0.010052144527435303 and raw['worst']==[0,2]
            and raw['selected']==comparisons['medium_full_grad0']['selected']
            and comparisons['medium_prefix_grad1']['selected']==failed['old_logp']
            and comparisons['highest_full_grad1']['max_vs_same_precision_prefix']==0
            and replay['max_delta']==0 and all(t==1 for sub in replay['ratio'] for t in sub),'paired replay')
    require(f"differs by {raw['max_vs_old']} at row {row}" in (a/'worker.log').read_text(),'original failure')
    restore=read(diag/'restore.json')
    recovery=read(b/'recovery-audit.json')
    require(restore['step']==550 and recovery['parent']==restore['reconstructed'] and
            recovery['restore_audit'] and restore['restore_audit'] and
            recovery['cursor']['windows_consumed']==8864 and read(b/'resume.json')['step']==554, 'restored cursor')
    original=list(jsonlines(a/'updates.jsonl'))
    recon=list(jsonlines(diag/'updates.jsonl'))
    new=list(jsonlines(b/'updates.jsonl'))
    for fields,reference,recreated in zip(restore['replay'],original[550:],recon,strict=True):
        keys=set(reference)-set(fields['ignored_runtime_fields'])
        require(keys==set(fields['compared_fields']) and all(reference[k]==recreated[k] for k in keys),
                'nonidentical reconstruction')
    formal=original[:550]+recon+new
    require(len(original)==554 and len(new)==46 and len(recon)==4,'ledger partition')
    require([r['step'] for r in jsonlines(a/'step_starts.jsonl')]==list(range(1,556)) and
            [r['step'] for r in jsonlines(b/'step_starts.jsonl')]==list(range(555,601)), 'step starts')
    indices=c1['schedule']['indices']
    require(indices[(step-1)*16+failed['slot']]==row==124774 and step==555 and len(set(indices))==9600, 'axis')
    for i,t in enumerate(formal,1):
        require(t['step']==i and t['training_row_indices']==indices[16*i-16:16*i], f'cursor {i}')
        require(t['trainable_tensors_with_grad']==105 and not t['frozen_tensors_with_grad']
                and math.isfinite(t['gradient_norm_preclip']) and 0<=t['max_abs_ratio_delta']<=tolerance
                and t['lr']==c1['lr']*min(1,i/c1['warmup']), f'training {i}')
        v=t['actor']+c1['beta']*t['forward_kl']+c1['lambda_ntp']*t['gold_ntp']
        require(math.isfinite(v) and v==t['total_loss'], f'objective {i}')
    audit=read(b/'route_audit.json')
    require(audit['reference_start_sha256']==audit['reference_end_sha256']==read(a/'identity.json')['assets']['reference_state_sha256']
            and audit['reference_eval_mode'] and audit['reference_grad_tensors']==0, 'fixed B0')
    v=[]
    for i in range(100,601,100):
        folder=(a if i<600 else b)/f'validation-{i:06d}'
        r=read(folder/'validation.json')
        check_file(folder/'Normal.jsonl',r)
        require(r['step']==i and r['metrics']['users']==512 and r['metrics']['recall@5']==r['score'],'validation')
        v.append(r)
    best=max(v,key=lambda t:t['score'])
    options={'best':best,'last':v[-1]}
    baseline=read(base/'b0/matching.json')['historical']
    metrics=('recall@5','recall@10','ndcg@5','ndcg@10')
    results=[]
    missing=[]
    for role,selection in options.items():
        for condition in c1['evaluation_conditions']:
            folder=b/f'test-{role}'/condition
            if not (folder/'result.json').exists():
                missing.append(role+'/'+condition)
                continue
            r=read(folder/'result.json')
            pred=folder/(condition+'.jsonl')
            check_file(pred,r)
            require(r['condition']==condition and r['axis']==c1['test_axis'] and
                    r['checkpoint']['path']==selection['checkpoint'],'test receipt')
            expected_hash=('69e62f7f6974e1547a3715be6a699cfdd208983db6e9a4ee5eac6dc1fd39830a'
                           if selection['step']==300 else '8b704e92c186b3b5663715ba65dab863d881aa69599e7c83885dbaa6b4229496')
            require(r['checkpoint']['sha256']==expected_hash,'selected hash')
            stats=r['metrics']
            reference=baseline[condition]
            require(reference['users']==stats['users']==27530 and reference['checkpoint_sha256']==c1['assets']['checkpoint_sha256'],'denominator or B0')
            sums=dict.fromkeys(metrics,0.)
            ids=set()
            axis=sha256()
            count=0
            for p in jsonlines(pred):
                count+=1
                ids.add(p['user_id'])
                key={k:p[k] for k in ['user_id','history_items','target_item']}
                axis.update(json.dumps(key,sort_keys=True,separators=(',',':')).encode()+b'\n')
                for name in metrics:
                    sums[name]+=p['metrics'][name]
            require(count==len(ids)==27530 and axis.hexdigest()==c1['test_axis']['identity'],'test axis')
            errors={k:abs(sums[k]/count-stats[k]) for k in metrics}
            require(max(errors.values())<=1e-7,'aggregate mismatch')
            results.append(dict(role=role,step=selection['step'],condition=condition,**stats,
                            delta_recall5_pp=100*(stats['recall@5']-reference['metrics']['recall@5']),
                            max_mean_abs_error=max(errors.values()),prediction_sha256=digest(pred)))
    observations=[]
    for path in sorted((base/'monitor').glob('*.json')):
        d=read(path)
        status=d['runner']
        p=d['progress']
        s=d['seconds_from_555']
        require(d['first_start']['start_monotonic_ns']==new[0]['start_monotonic_ns'] and
                status['job_id']==request['job_id'] and status['status'] in ['RUNNING','SUCCEEDED']
                and not d['errors'], 'observation identity or errors')
        latest=json.loads(d['last_update'])
        require(latest==new[latest['step']-555],'observation update')
        if status['status']=='RUNNING':
            require(status['supervisor_alive'] and status['worker_alive'] and status['workgroup_live']
                    and len(d['processes'])==3 and all(x['fds'][0]=='/dev/null' for x in d['processes'].values()),
                    'independent process')
            worker=d['processes'][str(new[0]['pid'])]
            require(worker['cwd']==read(b/'identity.json')['cwd'] and 'formal_grid' in worker['argv'] and
                    any(job['gpu_uuid'] in lock for lock in worker['locks']),'worker')
        else:
            require(status['exit_code']==0 and status['cleanup_verified'] and not status['workgroup_live'],'exit')
        gpus=list(csv.DictReader(d['devices'].splitlines(),skipinitialspace=True))
        require(len(gpus)==2 and gpus[0]['uuid']==job['gpu_uuid'],'GPU')
        def number(idx,key):
            return int(next(value for k,value in gpus[idx].items() if k.startswith(key)).split()[0])
        observations.append(dict(utc=d['utc'],seconds=s,phase=p['phase'],step=latest['step'],loss=latest['total_loss'],
                            max_delta=latest['max_abs_ratio_delta'],role=p.get('selection'),condition=p.get('condition'),
                            receipts=len(d['conditions']),state=status['status'],gpu0_mib=number(0,'memory.used'),
                            gpu0_util=number(0,'utilization.gpu'),gpu1_mib=number(1,'memory.used'),
                            gpu1_util=number(1,'utilization.gpu'),processes=list(d['processes'])))
    duration=observations[-1]['seconds']
    if full_window:
        require(duration>=1800 and observations[0]['seconds']<60 and observations[-1]['step']==600 and
                max(y['seconds']-x['seconds'] for x,y in zip(observations,observations[1:]))<=600, '30-minute coverage')
    start=datetime.fromisoformat(observations[0]['utc'])-timedelta(seconds=observations[0]['seconds'])
    terminal=(b/'result.json').exists() and (base/'runner/status.json').exists()
    if terminal:
        status=read(base/'runner/status.json')
        require(not missing and status['status']=='SUCCEEDED' and status['exit_code']==0 and
                read(b/'exit.json')['exit_code']==0 and read(b/'result.json')['status']=='COMPLETE' and
                read(b/'result.json')['selection']==dict(validations=v,best=best), 'completion')
    return dict(unit=uid,old_commit=c0['source_commit'],execution_commit=c1['source_commit'],
                parent_checkpoint=restore['checkpoint'],reconstructed=restore['reconstructed'],
                logged_original=summary(original),reconstructed_only=summary(recon),
                resumed=summary(new),counted_updates=len(formal),counted_windows=sum(r['windows'] for r in formal),
                validation=[dict(step=r['step'],**r['metrics']) for r in v],best=best['step'],last=v[-1]['step'],
                results=results,pending=missing,terminal_verified=terminal,
                first_update_utc=start.isoformat(),observed_seconds=duration,window_verified=full_window,
                observations=observations)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence',type=Path)
    parser.add_argument('--full-window',action='store_true')
    a=parser.parse_args()
    print(json.dumps(main(a.evidence,a.full_window),indent=2,allow_nan=False))
