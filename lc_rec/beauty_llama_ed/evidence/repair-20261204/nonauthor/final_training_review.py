#!/usr/bin/env python3
"""Independent audit of captured final training metadata and raw JSON events."""
import json,math,pathlib,hashlib
b=pathlib.Path(__file__).parent/'final-direct-readback'
def load(p):return json.loads((b/p).read_text())
def events(p):return [json.loads(s) for s in (b/p).read_text().splitlines() if s.startswith('{')]
def one(es,k):
 a=[x for x in es if x.get('event')==k];assert len(a)==1,(k,len(a));return a[0]
a,c=events('phases/train1.log'),events('phases/train2.log')
f1,f2=load('training/attempt-1/effective.json'),load('training/attempt-2/effective.json')
assert f1['binding']==f2['binding'];meta=f1['model']['parameters'];train={n:r for n,r in meta.items() if r['trainable']}
assert len(train)==470;num=sum(math.prod(r['shape']) for r in train.values());assert num==323608576
assert f1['optimizer']['groups']==f2['optimizer']['groups'];groups=f1['optimizer']['groups'];names=[n for g in groups for n in g];assert len(names)==len(set(names))==470 and set(names)==set(train)
probe=load('training/attempt-1/training-probes.json');assert probe['frozen_before']==probe['frozen_after'];assert len(probe['frozen_before'])==289
changed=[n for n in probe['trainable_before'] if probe['trainable_before'][n]!=probe['trainable_after'][n]];assert len(changed)==470
parity=probe['checkpoint_parity'];assert parity['loss_without']==parity['loss_with'];assert len(parity['gradients'])==24
assert all(r['max_abs']==0 and r['l2']==0 for r in parity['gradients'].values())
rest=one(c,'exact_restoration_audit');assert rest['trainable_tensors']==rest['pending_tensors']==rest['optimizer_entries']==470
r=one(c,'restored');assert (r['cursor'],r['pending_microbatches'])==(20,4)
ref=load('training/resume-reference.json');trace=[x for x in c if x.get('event')=='microbatch' and 21<=x['cursor']<=24];assert len(ref)==len(trace)==4
for u,v in zip(ref,trace):
 for k in ('cursor','loss','rows','templates','parameters_or_pending'):assert u[k]==v[k],(u['cursor'],k)
 assert len(u['parameters_or_pending'])==24
rr=one(c,'resume_reference_verified');assert rr['exact'] and not rr['max_abs_tensor_residuals']
complete=load('training/complete.json');assert complete['updates']==5 and len(complete['evaluations'])==2
assert [x['cursor'] for x in complete['evaluations']]==[20,40];assert [x['pending'] for x in complete['evaluations']]==[4,0]
assert all(x['valid_rows']==32 for x in complete['evaluations']);assert complete['best']==min(complete['evaluations'],key=lambda x:x['loss'])
loss=one(a,'loss_audit');assert abs(loss['loss']-loss['independent_loss'])<4e-6
for labels,decoder in zip(loss['labels'],loss['decoder_ids']):assert labels[-1]==2 and decoder==[1]+labels[:-1]
tail=one(a,'validation_tail_audit');assert tail['actual_row_indices']==list(range(44720,44726)) and tail['genuine_rows']==6 and tail['filler_rows']==2;assert abs(tail['loss']-tail['independent'])<4e-6
out=dict(status='PASS',reviewer='/root/independent_review',basis='independent stdlib recomputation from raw captured events and effective metadata, plus separate source review',source_commit=complete['binding']['source_commit'],trainable_parameters=num,optimizer_unique_complete_tensors=len(names),frozen_unchanged=len(probe['frozen_before']),all_trainable_changed=len(changed),checkpoint_gradient_parity_tensors=len(parity['gradients']),restore=rest,trajectory={'microbatches':[21,22,23,24],'tensor_probes_each':24,'exact_all_recorded_fields':True,'all_model_trajectory_verified':False},genuine_validation_tail=tail,selection=complete['best'],selected_sha256=complete['selected_sha256'],scope_limits=['No new 7B model load in this independent audit','All optimizer/scheduler/RNG exact restoration is asserted by reviewed runtime source and real log receipt; original cursor20 optimizer payload is not independently deserialized here','Continued trajectory audit covers recorded 24 tensors at four microbatches, not every tensor at all steps'])
path=pathlib.Path(__file__).parent/'final-training-independent-review.json';path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps(out,ensure_ascii=False,indent=2))
