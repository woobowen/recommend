#!/usr/bin/env python3
"""Join recorded actual candidates to final-state fixed-prefix full-vocab teacher scores."""
import json,pathlib,math
b=pathlib.Path(__file__).parent/'final-direct-readback'
events=[json.loads(s) for s in (b/'phases/generate2.log').read_text().splitlines() if s.startswith('{')]
probe=[r for r in events if r.get('event')=='generation_probe'];assert len(probe)==1;probe=probe[0]
actual={r['row_idx']:r for r in map(json.loads,(b/'generation/final/normal/predictions.rank0.jsonl').read_text().splitlines())}
reports=[];budget=.000244140625
for user,teacher in zip(probe['user_indices'],probe['fixed_prefix'],strict=True):
 row=actual[user];candidates={tuple(r['generated_token_ids']):r for r in row['candidates']};assert len(candidates)==20
 assert len(teacher['target_ids'])==len(teacher['per_token_full_logprob'])==20
 assert {tuple(v) for v in teacher['target_ids']}==set(candidates)
 values=[]
 for ids,parts in zip(teacher['target_ids'],teacher['per_token_full_logprob'],strict=True):
  assert len(parts)==5 and ids[-1]==2
  full=math.fsum(parts)/5;beam=candidates[tuple(ids)]['sequence_score'];err=abs(full-beam)
  assert err<=budget
  values.append(dict(target_ids=ids,per_token_full_logprob=parts,full_prefix_score_fp64=full,actual_published_beam_score_fp32=beam,absolute_error=err))
 reports.append(dict(user=user,source_length=row['input_nonpadding_tokens'],status='PASS',candidates=values,max_abs=max(v['absolute_error'] for v in values)))
out=dict(status='PASS',reviewer='/root/independent_review',scope='40 actual selected-state Normal candidates from original 79/159 source users; same physical five positions and all-vocab denominator including EOS',native_reference_budget=budget,reports=reports,limitation='Teacher probabilities were recorded by real GPU generation_probe; this independent check joins and recomputes every score without another model forward.')
p=pathlib.Path(__file__).parent/'final-candidate-teacher-independent-review.json';p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'status':out['status'],'users':[r['user'] for r in reports],'max_abs':max(r['max_abs'] for r in reports)}))
