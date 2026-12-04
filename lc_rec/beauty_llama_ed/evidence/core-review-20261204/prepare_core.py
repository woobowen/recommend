"""Curate existing evidence and extract exact CPU numerical payloads; never run models."""
from collections import Counter,defaultdict
import csv,hashlib,json,math,shutil,subprocess,zipfile
from pathlib import Path
import numpy as np
from tensor_archive import load,Tensor

HERE=Path(__file__).resolve().parent
PREVIOUS=Path('/home/addaswsw/recommend-support/beauty-ed-repair-20261204')
OLD=PREVIOUS/'review_staging'
ARCHIVE=Path('/home/addaswsw/recommend/LETTER_Beauty_LLaMA_ED_repair_review_20261204.zip')
REPO=Path('/home/addaswsw/recommend-worktrees/shuffle-v2')
EXECUTION='d372569b26a377db598d5e6cdc9b57b195e1ca71'
PUBLICATION='840cae25aa930603e89d30a2793c53e0a74b344d'
OUT=HERE/'core'
assert not OUT.exists()
OUT.mkdir(mode=0o700)
origins={}
with zipfile.ZipFile(ARCHIVE) as z:
    original_manifest=json.loads(z.read('MANIFEST.json'))
    infos=z.infolist()

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def write(dest,data,origin):
    p=OUT/dest
    assert not p.exists()
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_bytes(data)
    origins[dest]=dict(**origin,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    return p

def js(dest,value,origin):return write(dest,(json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode(),origin)

def copy(src,dest):
    src=Path(src)
    assert src.is_file() and not src.is_symlink()
    relative=src.relative_to(OLD).as_posix()
    b=src.read_bytes()
    assert hashlib.sha256(b).hexdigest()==original_manifest[relative]['sha256'],relative
    return write(dest,b,dict(kind='UNCHANGED_ORIGINAL',original_logical_path=relative,
                            source_sha256=original_manifest[relative]['sha256']))

def numeric_npz(dest,arrays,metadata):
    p=OUT/dest;p.parent.mkdir(parents=True,exist_ok=True)
    np.savez(p,**arrays)
    with np.load(p,allow_pickle=False) as loaded:
        assert set(loaded.files)==set(arrays)
        for name,a in arrays.items():
            assert loaded[name].dtype==a.dtype and loaded[name].shape==a.shape
            assert loaded[name].tobytes()==a.tobytes(),name
    origins[dest]=dict(kind='LOSSLESS_NUMERICAL_EXTRACTION',bytes=p.stat().st_size,sha256=sha(p),**metadata)

def category(n):
    lower=n.lower()
    if lower.endswith('.pt'):
        return 'weights_checkpoint' if any(x in lower for x in ['selected','selection','resume-cross']) else 'diagnostic_tensors'
    if lower.endswith(('.py','.cu','.diff')):return 'source_and_diff'
    if any(x in lower for x in ['predictions','raw-beam-candidates','raw-forced-prefix']):return 'candidates_and_scores'
    if '/metrics/' in lower or lower.endswith(('.csv','.npz')):return 'metrics_and_arrays'
    if lower.endswith(('.log','.stdout','.stderr')):return 'logs'
    if lower.endswith(('.md','.txt')) or 'requirements' in lower:return 'reports_and_requirements'
    if '/data/' in lower and not any(x in lower for x in ['config','audit','assets']):return 'data_and_tokenizer'
    if 'config' in lower or lower.endswith('formal_limits.json') or lower.endswith('numerical_policy.json'):return 'configuration'
    if 'history-' in lower or 'previous-' in lower:return 'historical_other'
    return 'runtime_and_audit_records'

stats=defaultdict(lambda:dict(logical_files=0,logical_bytes=0,stored_files=0,stored_raw_bytes=0,zip_compressed_bytes=0))
for name,r in original_manifest.items():
    d=stats[category(name)];d['logical_files']+=1;d['logical_bytes']+=r['bytes']
for i in infos:
    if i.filename=='MANIFEST.json':continue
    d=stats[category(i.filename)];d['stored_files']+=1;d['stored_raw_bytes']+=i.file_size;d['zip_compressed_bytes']+=i.compress_size
size_report=dict(original_zip=str(ARCHIVE),bytes=ARCHIVE.stat().st_size,
    reliable_sha256_reused=json.loads((PREVIOUS/'zip-verification.json').read_text())['sha256'],
    identity_note='Prior full build/extract and actual GitHub re-download verification reused; no model/checkpoint rehash in this task.',
    categories=dict(stats),logical_files=len(original_manifest),stored_members=len(infos),
    logical_bytes=sum(x['bytes'] for x in original_manifest.values()),
    stored_payload_raw_bytes=sum(i.file_size for i in infos if i.filename!='MANIFEST.json'),
    dedup_saved_raw_bytes=sum(x['bytes'] for x in original_manifest.values())-sum(i.file_size for i in infos if i.filename!='MANIFEST.json'),
    nested_old_zip_members=[i.filename for i in infos if i.filename.lower().endswith(('.zip','.tgz','.tar'))],
    largest_stored=[dict(path=i.filename,raw_bytes=i.file_size,zip_compressed_bytes=i.compress_size)
                    for i in sorted(infos,key=lambda i:i.compress_size,reverse=True)[:30]])
(HERE/'original-size-analysis.json').write_text(json.dumps(size_report,indent=2)+'\n')
with (HERE/'original-members.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['logical_path','category','raw_bytes','stored_as','zip_compressed_bytes_for_stored_member'])
    zip_by_name={i.filename:i for i in infos}
    for name,r in original_manifest.items():w.writerow([name,category(name),r['bytes'],r['stored_as'],zip_by_name[r['stored_as']].compress_size if name==r['stored_as'] else 0])

# One exact executed source version, with only directly relevant dependencies.
critical=['model.py','inference.py','generate.py','train.py','state.py','data.py','train_config.py',
          'config.json','formal_limits.json','numerical_policy.json','numerical_audit.py','independent_metrics.py',
          'formal_gate.py','launch.py','pipeline.py','comparisons.py','cpu_audit.py',
          'tools/reference_native_fp32.py','tools/beam_same_logits.py','tools/extrapolate.py']
deps=['beauty_history_attention/identity.py','beauty_history_attention/prediction_store.py',
      'beauty_history_attention/train.py','beauty_history_attention/evaluate.py','beauty_history_attention/formal.py',
      'beauty_history_attention/aprime_results.py','beauty_history_attention/config_causal.json',
      'beauty_history_attention/config_bidirectional.json','a0_beauty/single_gpu_training.py',
      'shuffle_v2/core.py','shuffle_v2/independent_beauty_review.py','shuffle_v2/reference.py',
      'shuffle_v2/replay.py','letter/scripts/compat.py','letter/review/final_audit_20261113/external/official_cce.py',
      'letter/vendor/LETTER/LETTER-LC-Rec/data.py','letter/vendor/LETTER/LETTER-LC-Rec/collator.py',
      'letter/vendor/LETTER/LETTER-LC-Rec/prompt.py','letter/vendor/LETTER/LETTER-LC-Rec/modeling_letter.py']
for path in ['lc_rec/beauty_llama_ed/'+n for n in critical]+['lc_rec/'+n for n in deps]:
    data=subprocess.check_output(['git','show',EXECUTION+':'+path],cwd=REPO)
    current=subprocess.check_output(['git','show',PUBLICATION+':'+path],cwd=REPO)
    assert data==current,path
    write('source/'+path,data,dict(kind='EXACT_GIT_BLOB',commit=EXECUTION,path=path))
diff=subprocess.check_output(['git','diff','--binary','16309abf4e76ac8949f2e8555072f01a89e4e722',EXECUTION,'--','lc_rec/beauty_llama_ed'],cwd=REPO)
write('source/repair-vs-start.diff',diff,dict(kind='EXACT_GIT_DIFF',base='16309abf4e76ac8949f2e8555072f01a89e4e722',tip=EXECUTION))
copy(OLD/'FINAL_REPORT.md','REPORT.original.md')
copy(OLD/'evidence/current-source-binding.json','evidence/execution-binding.json')

NEW=OLD/'evidence/repair-20261204'
RUN=NEW/'runs/repair-final-r3'
DIAG=NEW/'runs/repair-20261204'
HIST=OLD/'evidence/history-20261203'
N=OLD/'evidence/nonauthor-current/0-nonauthor'
D=OLD/'evidence/nonauthor-current/1-delivery_audit'
for f in ['summary.json','raw-beam-candidates.json','raw-forced-prefix-scores.json']:
    copy(HIST/'raw/runs/preflight-r3/diagnostic'/f,'evidence/original-failure/'+f)
for f in ['readback.json','request.json','work.log']:
    copy(HIST/'raw/runner/letter-beauty-v2-ed-preflight-r3-diagnose-r1'/f,'evidence/original-failure/runner-'+f)
copy(HIST/'raw/runs/preflight-r3/training/complete.json','evidence/original-failure/training-complete.json')
for tag in ['trace-0-v2','trace-8-v2']:
    copy(DIAG/tag/'operator-trace.json','evidence/diagnosis/'+tag+'.json')
copy(DIAG/'precision-diagnostic-r2/diagnostic.json','evidence/diagnosis/fp32-self-cache-failure.json')
for job in sorted((NEW/'runner').iterdir()):
    if job.is_dir():
        for f in ['readback.json','work.log']:
            p=job/f
            if p.is_file() and p.stat().st_size:copy(p,'evidence/attempts/'+job.name+'/'+f)
copy(NEW/'local-observations/task-execution-duration.json','evidence/attempts/durations.json')

for rel in ['training/complete.json','training/resume-reference.json','training/attempt-1/effective.json',
            'training/attempt-2/effective.json','training/attempt-1/training-probes.json',
            'selected-state/selected-tensors.json','preflight-complete.json','resource-caps-check.json',
            'resource-envelope.json','resource-execution.json','training/large-state-assets.json']:
    copy(RUN/rel,'evidence/final/'+rel)
for p in sorted((RUN/'phases').iterdir()):
    if p.is_file() and p.stat().st_size:copy(p,'evidence/final/phases/'+p.name)
for f in ['request.json','cleanup.json','readback.json']:
    copy(NEW/'runner/letter-beauty-v2-ed-repair-final-r3'/f,'evidence/final/runner/'+f)
for attempt in sorted((RUN/'generation/attempts').iterdir()):
    copy(attempt/'attempt.json','evidence/final/generation-attempts/'+attempt.name+'.json')
for chunk in sorted((RUN/'generation/chunks').iterdir()):
    copy(chunk/'chunk.json','evidence/final/generation-chunks/'+chunk.name+'.json')
for name in ['generation-spec.json','generation-runtime.json']:
    copy(RUN/'generation'/name,'results/generation/'+name)
for p in sorted((RUN/'generation/final').rglob('*')):
    if p.is_file():copy(p,'results/generation/final/'+p.relative_to(RUN/'generation/final').as_posix())
for p in sorted((RUN/'metrics').iterdir()):
    if p.is_file():copy(p,'results/metrics/'+p.name)
copy(OLD/'references/data/Beauty/Beauty.index.json','results/Beauty.index.json')
copy(OLD/'references/evaluation/frozen-author/lc_rec/a0_beauty/offline_metrics.py','source/frozen_beauty_evaluator.py')

# Reuse distinct actual audit records, not duplicate directories or a new model audit.
for p in sorted(N.iterdir()):
    if p.is_file() and (p.name.startswith('final-') or p.name.startswith('calibration-r3-cpu-') or
       p.name in ['REVIEW.md','FINAL_VERDICT.json','metrics_recompute.py','replay_saved_beam.py','layer_divergence.py',
                  'reference_native_fp32.py','beam_same_logits.py','final_training_review.py','final_candidate_teacher_review.py',
                  'resource_independent_review.py','cpu_rounding_probe.py','cpu-rounding-probe.stdout',
                  'pytorch-v2.6.0-BinaryDivTrueKernel.cu','gate-readonly-fixture.stdout','gate_readonly_fixture.py']):
        if p.stat().st_size:copy(p,'evidence/reviews/nonauthor/'+p.name)
for name in ['AUDIT.md','inventory.stdout','effects-d372569b.stdout','audit_inventory.py','audit_effects.py',
             'audit_formal_entries.py','audit_phase_failure.py','gate-tests.stdout']:
    copy(D/name,'evidence/reviews/delivery/'+name)
for folder in ['formal-entry-audit-d372569b','phase-failure-audit-d372569b']:
    for p in sorted((D/folder).rglob('*')):
        if p.is_file() and p.stat().st_size:copy(p,'evidence/reviews/delivery/'+folder+'/'+p.relative_to(D/folder).as_posix())
copy(NEW/'internal-review-static.json','evidence/reviews/internal-static.json')
for f in ['final_preflight.py','final_numerical.py','layer_divergence.py','resource_update.py','task-budget.json']:
    copy(NEW/'local-control'/f,'tools/original/'+f)
for f in ['transformers.models.llama.modeling_llama.py','transformers.generation.beam_search.py','identity.json']:
    copy(DIAG/'installed-source-final'/f,'source/installed-reference/'+f)

# Full 40 heldout and ten calibration case records, not selected favorable examples.
copy(RUN/'heldout/summary.json','evidence/numerical/heldout-all40.json')
copy(RUN/'heldout/actual-projected-batch-padding.json','evidence/numerical/actual-projected-batch-padding.json')
copy(DIAG/'calibration-r3-audit/summary.json','evidence/numerical/calibration-all10.json')
numeric_summary=dict(status='EXTRACTION_CONSISTENCY_NOT_NEW_MODEL_AUDIT',q_witnesses=[],beam_fixtures=[])
for user in [0,8]:
    src=DIAG/f'trace-{user}-v2/first-divergence-witness.pt'
    witness=load(src)
    arrays={};mapping={}
    for key,value in witness.items():
        if key.startswith('layer.0.self.q_proj:'):
            name=key.replace('.','_').replace(':','__')
            arrays[name]=np.ascontiguousarray(value.array)
            mapping[key]=dict(array=name,torch_storage=value.torch_dtype,shape=list(value.array.shape),numpy_dtype=value.array.dtype.str)
    assert len(arrays)==6
    a=witness['layer.0.self.q_proj:full:input'];b=witness['layer.0.self.q_proj:incremental:input']
    assert np.array_equal(a.array,b.array)
    q=np.max(np.abs(witness['layer.0.self.q_proj:full:output'].fp().astype('f8')-witness['layer.0.self.q_proj:incremental:output'].fp().astype('f8')))
    fp=np.max(np.abs(witness['layer.0.self.q_proj:fp32_full'].fp().astype('f8')-witness['layer.0.self.q_proj:fp32_incremental'].fp().astype('f8')))
    source_rel=src.relative_to(OLD).as_posix()
    metadata=dict(source_logical_path=source_rel,source_sha256_reused=original_manifest[source_rel]['sha256'],
                  scope='All 20 beams x 5 positions x 4096 features for all six first-Q projection tensors; other RoPE/cache tensors remain archived.',arrays=mapping)
    numeric_npz(f'evidence/numerical/q-user-{user}.npz',arrays,metadata)
    numeric_summary['q_witnesses'].append(dict(user=user,input_equal=True,q_bf16_max=float(q),q_fp32_max=float(fp),**metadata))

item_index=json.loads((OUT/'results/Beauty.index.json').read_text())
names=sorted({token for sid in item_index.values() for token in sid})
name_to_id={name:i+32000 for i,name in enumerate(names)}
slots=[np.array(sorted({name_to_id[sid[i]] for sid in item_index.values()}),dtype='<i8') for i in range(4)]+[np.array([2],dtype='<i8')]
for phase,root in [('calibration',DIAG/'calibration-r3-audit'),('heldout',RUN/'heldout')]:
    for fixture in sorted(root.glob('native-*')):
        records=json.loads((fixture/'native-scorer-replay.json').read_text())
        raw=load(fixture/'same-logits.pt');top=load(fixture/'production-top40.pt')
        assert len(raw)==len(records['per_step'])==len(top)==5
        arrays={};rows=[];all_counts=[]
        for step,(capture,r,t) in enumerate(zip(raw,records['per_step'],top)):
            logits=capture['logits'].array;logp=capture['logp'].array
            assert logits.shape==logp.shape==(20,32965)
            allowed=slots[step]
            x=logits.astype('<f8');mx=x.max(axis=-1)
            lse=mx+np.log(np.exp(x-mx[:,None]).sum(axis=-1))
            reference=x-lse[:,None]
            error=np.abs(reference-logp.astype('<f8'))
            assert float(error.max())<0.000244140625
            expected_scores=np.asarray(r['top40_scores'],dtype='<f4')
            expected_indices=np.asarray(r['top40_parents'],dtype='<i8')*32965+np.asarray(r['top40_tokens'],dtype='<i8')
            assert np.array_equal(t['scores'].array,expected_scores)
            assert np.array_equal(t['indices'].array,expected_indices)
            for key,value in dict(ids=capture['ids'].array,allowed_token_ids=allowed,
                    logits_allowed=logits[:,allowed],logp_allowed=logp[:,allowed],
                    full_vocab_lse_fp64=lse,full_vocab_logits_max=mx,
                    full_vocab_logprob_error_max_per_row=error.max(axis=-1)).items():
                arrays[f'step{step}_{key}']=np.ascontiguousarray(value)
            rows.append(dict(step=step,rows=20,full_vocab=32965,allowed=len(allowed),
                             fp64_logprob_max=float(error.max()),source_dtype='float32'))
            all_counts.append(int(logits.size))
        source_rel=(fixture/'same-logits.pt').relative_to(OLD).as_posix()
        metadata=dict(source_logical_path=source_rel,source_sha256_reused=original_manifest[source_rel]['sha256'],
            scope='All five steps and all 20 beam rows: every position-legal token logits/logp, exact prefix IDs, FP64 full-vocabulary normalizer and per-row whole-vocabulary error. No allowed-subset renormalization.',
            excluded='Non-position-legal vocabulary values are not stored here; original full logits/logp remain in the preserved original Release archive. Full-vocabulary denominators scan every original value.',
            steps=rows)
        dest=f'evidence/numerical/beam/{phase}-{fixture.name}'
        numeric_npz(dest+'/probabilities.npz',arrays,metadata)
        copy(fixture/'native-scorer-replay.json',dest+'/scorer.original.json')
        numeric_summary['beam_fixtures'].append(dict(case=phase+'-'+fixture.name,full_vocab_values_scanned=sum(all_counts),**metadata))
assert len(numeric_summary['beam_fixtures'])==20
js('evidence/numerical/extraction.json',numeric_summary,dict(kind='CPU_EXTRACTION_METADATA'))

# Source rows for the exact users are enough for traceability; preserve all 60 predictions verbatim.
wanted=set(range(12))|{123,2345,6789,9012,12001,15003,19007,22001}
input_path=OLD/'references/data/v2/inputs.jsonl'
lines=[]
for line in input_path.read_text().splitlines():
    if json.loads(line)['row_idx'] in wanted:lines.append(line)
assert len(lines)==len(wanted)
write('results/replay-users.original-lines.jsonl',('\n'.join(lines)+'\n').encode(),dict(kind='WHOLE_ORIGINAL_LINE_SELECTION',
      source_logical_path=input_path.relative_to(OLD).as_posix(),row_idx=sorted(wanted),
      scope='All 12 final generated users and eight predeclared heldout users; whole original JSONL records, not the full 22363-user replay.'))

# A single origin map and the exact lightweight extraction code.
for f in ['tensor_archive.py','prepare_core.py']:
    write('tools/'+f,(HERE/f).read_bytes(),dict(kind='THIS_REPACKAGING_CPU_TOOL'))
js('evidence/original-size-analysis.json',size_report,dict(kind='ORIGINAL_ZIP_DIRECTORY_STATISTICS'))
js('evidence/material-origins.json',origins,dict(kind='CURATION_ORIGIN_MAP'))
(HERE/'prepare-result.json').write_text(json.dumps(dict(status='CURATED_NOT_ZIPPED',files=len(origins),
    bytes=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()),
    beam_fixtures=len(numeric_summary['beam_fixtures']),q_witnesses=len(numeric_summary['q_witnesses'])),indent=2)+'\n')
print((HERE/'prepare-result.json').read_text())
