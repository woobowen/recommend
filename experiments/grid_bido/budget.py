"""Resource scenarios derived from preserved native B0 events and the current pilot."""
import math
from statistics import mean, median
import sys
import json
from pathlib import Path

from replay import HERE, read, lines, CONDITIONS


def historical(d):
    root = HERE/'history'/d
    base, extra = [lines(root/f'{x}.jsonl') for x in ('training','suffix')]
    start = [e['time'] for e in base if e['state']=='validating']
    end = [e['time'] for e in base if e['state']=='validated']
    sel = read(root/'binding.json')['selection']
    steps = sel['final_step']
    assert len(start)==len(end)==steps//100 and steps==sel['first_max_step']+1000
    fit = end[-1]-base[0]['time']
    val = sum(y-x for x,y in zip(start,end))
    tests = base[-1]['time']-next(x['time'] for x in base if x['state']=='testing')
    tests += extra[-1]['time']-extra[0]['time']
    return dict(steps=steps, fit_hours=fit/3600, validation_hours=val/3600,
                seconds_per_update=(fit-val)/steps, seconds_per_validation=val/len(end),
                test_minutes=tests/60, gpu=read(root/'model.json')['gpu'],
                sampled_peak=max(e.get('peak_gpu_bytes',0) for e in base))


def scale(batch, hist, event):
    # Bin by padded width. Separate first-batch cost. No extrapolation of GPU vendor speed.
    widths = [max(row['n'] for row in b['rows']) for b in batch]
    times = [b['seconds'] for b in batch]
    n = sum(hist.values())
    assert len(times)==event['batches'] and len(times)>1 and max(widths)<=20
    write = max(0.,event['seconds']-sum(times))/len(times)
    setup = event.get('total_seconds',event['seconds'])-event['seconds']
    first = max(0.,times[0]-median(times[1:]))
    estimate = 0.
    bins = []
    for lo,hi in ((1,9),(10,14),(15,19),(20,20)):
        sample = [x for x,w in zip(times[1:],widths[1:]) if lo<=w<=hi]
        population = sum(v for k,v in hist.items() if lo<=int(k)<=hi)
        rate = mean(sample or times[1:])
        estimate += rate*population
        bins.append(dict(range=[lo,hi],sample=len(sample),population=population,mean_s=rate))
    assert sum(b['population'] for b in bins)==n
    center = setup+first+estimate+n*write
    # Observed contiguous blocks retain contention; take extreme block-rate scenarios.
    blocks = [mean(times[i:i+16]) for i in range(1,len(times),16)]
    low,high = [setup+first+n*write+estimate*x/mean(times[1:]) for x in (min(blocks),max(blocks))]
    return dict(seconds=center, low=low, high=high, bins=bins, full_batches=n,
                sample_seconds=event['seconds'], per_batch_write_s=write, first_extra_s=first, setup_s=setup)


def report(root):
    r = read(root/'result.json')
    assert r['completed'] and r['identity']['purpose']=='engineering-only'
    d = r['domain']
    h = historical(d)
    axes = read(root/'inputs.json')['axes']
    updates = lines(root/'updates.jsonl')
    lengths = read(root/'lengths.json')
    val = scale(lines(root/'val-100.jsonl'),axes['validation']['batch_max'],r['best_val'])
    tests = {name:scale(lines(root/f'{name}.jsonl'),axes['test']['batch_max'],r['test'][name]) for name in CONDITIONS}
    steady = [x['seconds'] for x in updates[10:]]
    train_blocks = [mean(steady[i:i+10]) for i in range(0,len(steady),10)]
    fit_overhead = r['fit_seconds']-sum(x['seconds'] for x in updates)-r['best_val']['seconds']
    assert fit_overhead>=0
    # One observed first-cycle overhead per 100 updates. Includes checkpoint I/O and telemetry.
    warm = sum(x['seconds'] for x in updates[:10])-10*mean(steady)
    def training(steps, update, validation):
        return (steps*update+steps//100*(validation+fit_overhead)+warm)/3600
    def evaluate(which):
        return sum(x[which] for x in tests.values())/60
    steps=h['steps']
    gpu = lines(root/'gpu.jsonl')
    proc = [dict(phase=q['phase'],mib=int(line.split(', ')[-1])) for q in gpu for line in q['processes']
            if line.split(', ')[:2]==[q['device'],str(q['pid'])]]
    assert proc
    mem = dict(train=max(u['allocated'] for u in updates), train_reserved=max(u['reserved'] for u in updates),
               validation=r['best_val']['allocated'], test=max(e['allocated'] for e in r['test'].values()),
               generation=max(max(p['allocated']) for p in lengths if p['mode']=='generate'),
               process_sample_mib=max(x['mib'] for x in proc),
               process_mib_by_phase={x['phase']:max(y['mib'] for y in proc if x['phase']==y['phase']) for x in proc})
    disk = dict(checkpoint=r['checkpoint_bytes'],val_per_cycle=(root/'val-100.jsonl').stat().st_size*val['full_batches']/256,
                test=sum((root/f'{k}.jsonl').stat().st_size*v['full_batches']/128 for k,v in tests.items()),
                updates=(root/'updates.jsonl').stat().st_size*steps/100)
    disk['raw_bytes_with_repeated_val']=disk['checkpoint']+disk['val_per_cycle']*(steps//100)+disk['test']+disk['updates']
    lo,hi = min(5900,steps-1000),max(7300,steps+1000)
    return dict(domain=d,history=h,steady_s=mean(steady),train_block_s=train_blocks,
                warm_s=warm,cycle_overhead_s=fit_overhead,validation=val,tests=tests,
                planning_steps=[lo,steps,hi],
                fit_hours=[training(lo,min(train_blocks),val['low']),training(steps,mean(steady),val['seconds']),
                           training(hi,max(train_blocks),val['high'])],
                hours_per_1000_updates=training(1000,mean(steady),val['seconds'])-warm/3600,
                evaluation_minutes=[evaluate(x) for x in ('low','seconds','high')],
                memory_bytes_unless_mib=mem,storage=disk)


if __name__=='__main__':
    print(json.dumps([report(Path(p)) for p in sys.argv[1:] or sorted((HERE/'results').glob('grid-bido-*/'))],
                     indent=2,allow_nan=False))
