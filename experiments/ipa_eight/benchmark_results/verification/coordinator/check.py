import json,os,sys
from pathlib import Path
from experiments.ipa_eight import benchmark_coordinator as c
root=Path(sys.argv[1])
gpu='GPU-12345678-1234-1234-1234-123456789abc'
job=root/'runner'
(job/'output').mkdir(parents=True)
(root/'locks').mkdir()
c.LOCKS=root/'locks'; c.BENCHMARK_ROOT=root/'runs'
def mock_gpu(_):
 return {'apps':[],'devices':[{'uuid':gpu,'memory.used':0}], 'host_memory':{'MemAvailable':'90000000 kB'}}
def units():
 return {name:{'route':name,'assets': {'python': str(root/'fake-worker')}} for name in ('grid','llama')}
c.snapshot=mock_gpu; c.units=units
os.environ.update(GRID_JOB_DIR=str(job),GRID_JOB_ID='fake-coordinator-job',CUDA_VISIBLE_DEVICES=gpu)
def worker(id,unit='grid',steps=512):
 return {'id':id,'unit':unit,'method':'PU','profile':{'max_updates':steps,'warmup_updates':1,'evaluation_rows':8}}
def scen(name, mode, workers):
 return dict(id=name,lifecycle=mode,workers=workers,threads=2,ready_timeout_seconds=20,run_timeout_seconds=35,
             launch_gap_seconds=.001,min_measure_seconds=.20,min_measure_updates=3)
def mixed(name):
 return scen(name,'mixed',[worker('llama-worker','llama',5),worker('grid-a'),worker('grid-b')])
plan=dict(schema=1,host_ram_floor_gib=0,disk_floor_gib=0,scenarios=[
 scen('solo-llama','anchor',[worker('llama-worker','llama',4)]),
 scen('solo-grid','anchor',[worker('grid-worker',steps=7)]),
 mixed('mixed-pass'),
 dict(mixed('mixed-oom'),llama_anchor='solo-llama'),
 dict(mixed('mixed-staggered'),allow_staggered_eval=True),
 *[scen(f'grid-{n}','grid',[worker(f'grid-{i}') for i in range(n)]) for n in (8,12,16)]])
plan_file=root/'plan.json'
plan_file.write_text(json.dumps(plan))
sys.argv=['coordinator','--plan',str(plan_file),'--gpu',gpu,'--commit','a'*40]
rc=c.main()
output=c.BENCHMARK_ROOT/'fake-coordinator-job'
events=[json.loads(line) for line in (output/'coordinator.jsonl').read_text().splitlines()]
res={row['scenario']:row for row in events if row['event']=='scenario_result'}
assert rc==1 and list(res)==[scene['id'] for scene in plan['scenarios']], res
assert [key for key,row in res.items() if row['outcome']!='completed']==['mixed-oom','mixed-staggered'],res
assert all(res[s]['failed_stages'][0]['cuda_oom'] for s in ['mixed-oom','mixed-staggered']),res
assert (output/'mixed-oom/evaluation-after-train-oom/direct-evaluation/evaluation.json').is_file()
assert (output/'mixed-staggered/staggered-evaluation/evaluation.json').is_file()
assert (output/'mixed-staggered/grid-a/resume_complete.json').is_file()
assert not any(row['event']=='cleanup_signal' and row['scenario'] in ('grid-8','grid-12','grid-16')
               for row in events)
assert all((output/f'grid-{n}/grid-0/resume_complete.json').is_file() for n in (8,12,16))
print(json.dumps({'returncode':rc,'outcomes':{s:r['outcome'] for s,r in res.items()},
                  'mixed_evaluations':[r for r in events if r['event']=='mixed_evaluation'],
                  'measurement_windows': [r for r in events if r['event']=='measurement_end'],
                  'asserted_synthetic_only':True,'output':str(output)},indent=2))
