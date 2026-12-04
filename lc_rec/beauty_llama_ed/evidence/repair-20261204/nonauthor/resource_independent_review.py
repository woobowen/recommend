#!/usr/bin/env python3
"""Independent stdlib recomputation of final timing/disk envelope and unchanged caps."""
import json,pathlib,math,statistics,collections,hashlib
b=pathlib.Path(__file__).parent/'final-direct-readback'
def load(n):return json.loads((b/n).read_text())
def ev(n):return [r for s in (b/n).read_text().splitlines() if s.startswith('{') for r in [json.loads(s)] if 'event' in r]
r=load('resource-envelope.json');caps=load('resource-caps-check.json');audit=load('cpu-full-data-audit.json');complete=load('training/complete.json')
limits=caps['unchanged_limits'];logs=[ev('phases/train1.log'),ev('phases/train2.log')];batch={};valid={};loads=[];saves=[];checkpoints=[]
for log in logs:
 first=next(z['cursor'] for z in log if z['event']=='microbatch')
 for z in log:
  if z['event']=='microbatch' and z['cursor']!=first:batch.setdefault(z['cursor'],z['seconds'])
  if z['event']=='selection':valid.setdefault(z['validation']['epoch'],z['validation']['seconds']/z['validation']['batches']);saves.append(z['seconds'])
  if z['event']=='checkpoint':saves.append(z['seconds']);checkpoints.append(z['bytes'])
  if z['event'] in ('loaded','restored'):loads.append(z['seconds'])
for z in complete['evaluations']:valid.setdefault(z['epoch'],z['seconds']/z['batches'])
assert {str(k):v for k,v in batch.items()}==r['measured']['training_seconds_per_cursor']
phase={k:[s for cursor,s in batch.items() if (cursor%8==0)==k] for k in (True,False)}
def aggregate(f):return (7*f(phase[False])+f(phase[True]))/8
def p90(v):return statistics.quantiles(v,n=10,method='inclusive')[-1] if len(v)>1 else v[0]
batches=sum(v['rows']//8 for v in audit['training']);assert batches==65712
train=batches*aggregate(statistics.mean);trainupper=batches*aggregate(p90)
validation=4*audit['validation']['batches']*statistics.mean(valid.values());validupper=4*audit['validation']['batches']*max(valid.values())
setup=math.fsum(loads);serialization=8*max(saves);lengths={int(k):v for k,v in audit['testing']['source_length'].items()};assert sum(lengths.values())==22363
conditions=['normal','shuffle2','shuffle3a','shuffle3b','shuffle4'];core=upper=byte_sum=0.;generation_rows=0
for mode in conditions:
 rows=list(map(json.loads,(b/'generation/final'/mode/'predictions.rank0.jsonl').read_text().splitlines()));generation_rows+=len(rows)
 timed=collections.defaultdict(list);sizes=collections.defaultdict(list)
 for z in rows:
  n=z['input_nonpadding_tokens']
  if mode!='normal' or z['row_idx'] not in {0,734}:timed[n].append(z['generation_seconds'])
  z.pop('beam',None);sizes[n].append(len((json.dumps(z,ensure_ascii=False,allow_nan=False)+'\n').encode()))
 def expand(store,f):return sum(count*f(store[min(store,key=lambda k:(abs(k-n),k))]) for n,count in lengths.items())
 a=expand(timed,statistics.mean);u=expand(timed,max);bs=math.ceil(expand(sizes,statistics.mean));core+=a;upper+=u;byte_sum+=bs
 expected=r['generation_conditions'][mode];assert a==expected['inference_seconds'] and u==expected['nearest_bucket_upper_seconds'] and bs==expected['candidate_jsonl_bytes']
attempts=[json.loads(p.read_text()) for p in sorted((b/'generation/attempts').glob('*/attempt.json'))];stagewall=sum(z['load_and_run_seconds'] for z in attempts)
gen=load('generation/final/generation.json');extra=max(0.,stagewall-sum(v['seconds'] for chunk in gen['timings'] for v in chunk.values()))
metrics=load('metrics/summary.json');pair=load('comparison-fixture.json');t=metrics['timings'];cpuseconds=t['frozen_asset_load_seconds']+22363/12*(t['storage_integrity_seconds']+t['raw_candidate_audit_and_metric_compute_seconds']+t['csv_npz_write_seconds'])+pair['elapsed_seconds']
selected=r['measured']['selected_weights_bytes'];checkpoint=max(checkpoints);used=2*checkpoint+4*selected+2*byte_sum;disk=math.ceil((1.2*used+checkpoint+selected)/2**30)*2**30
proposed={'train_seconds':math.ceil(1.25*(trainupper+validupper+setup+serialization)),'generation_seconds':math.ceil(1.25*(upper+extra)),'metrics_seconds':math.ceil(1.5*cpuseconds),'minimum_free_bytes':disk}
proposed['chain_seconds']=proposed['train_seconds']+proposed['generation_seconds']+proposed['metrics_seconds'];assert proposed==r['suggested_hard_limits']
values={'train':train,'validation_all_epochs':validation,'load':setup,'serialization':serialization,'generation_core':core,'generation_extra':extra,'cpu_metrics_and_pairing':cpuseconds,'gpu_device_time':train+validation+setup+serialization+core+extra}
for k,v in values.items():assert math.isclose(v,r['estimate_seconds'][k],rel_tol=0,abs_tol=1e-9),(k,v,r['estimate_seconds'][k])
checks={'train_suggested_within_stage':proposed['train_seconds']<=limits['train_seconds'],'generation_suggested_within_stage':proposed['generation_seconds']<=limits['generation_seconds'],'train_within_runner':proposed['train_seconds']<=limits['train_job_seconds'],'evaluation_within_runner':proposed['generation_seconds']+limits['metrics_seconds']+limits['comparison_seconds']<=limits['evaluation_job_seconds'],'disk_reserve_within_entry':disk<=limits['minimum_free_bytes']};assert checks==caps['checks']
for m in r['inputs']:
 suffix=m['path'].split('/repair-final-r3/')[-1]
 p=b/suffix if '/repair-final-r3/' in m['path'] else b/('cpu-full-data-audit.json' if 'audit-20261203-resume/output/summary.json' in m['path'] else 'comparison-fixture.json')
 assert p.stat().st_size==m['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==m['sha256'],p
out=dict(status='PARTIAL',arithmetic='PASS',reviewer='/root/independent_review',estimate_seconds=values,estimate_hours={k:v/3600 for k,v in values.items()},suggested=proposed,checks=checks,runner_overage_seconds={'train':proposed['train_seconds']-limits['train_job_seconds'],'evaluation':proposed['generation_seconds']+limits['metrics_seconds']+limits['comparison_seconds']-limits['evaluation_job_seconds']},unchanged_limits=limits,mean_gpu_change_percent=100*(values['gpu_device_time']/3600/74.88-1),required_decision='Current empirical p90/max bucket envelope plus unchanged25% allowance exceeds current stage/runner hard caps; revise authorized caps or provide new justified evidence before formal submission. This audit does not lower allowance or start a run.',limitations=r['assumptions'])
p=pathlib.Path(__file__).parent/'final-resource-independent-review.json';p.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps(out,ensure_ascii=False,indent=2))
