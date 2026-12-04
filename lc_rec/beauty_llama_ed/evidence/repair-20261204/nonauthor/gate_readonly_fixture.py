"""Independent synthetic gate fixture. Never submits jobs or creates real approvals."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

SOURCE = Path('/home/addaswsw/recommend-worktrees/shuffle-v2/lc_rec/beauty_llama_ed/formal_gate.py')
spec = importlib.util.spec_from_file_location('actual_gate',SOURCE)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)
commit = 'd372569b26a377db598d5e6cdc9b57b195e1ca71'

with tempfile.TemporaryDirectory(prefix='synthetic-ed-gate-') as temporary:
    root = Path(temporary)
    snapshot = root/commit
    snapshot.mkdir()
    (snapshot/'SOURCE.sha256').write_text('synthetic fixture only; never an execution snapshot\n')
    binding = dict(source_commit=commit,source_manifest_sha256=gate.sha(snapshot/'SOURCE.sha256'))
    def put(name, value):
        path = root/name
        path.write_text(json.dumps(value) if not isinstance(value,str) else value)
        return dict(path=str(path),sha256=gate.sha(path))
    missing, _ = gate.formal_gate(snapshot,commit)
    assert missing['status'] == 'PENDING'
    try:
        gate.formal_gate(snapshot,commit,required=True)
        raise AssertionError('missing gate accepted')
    except ValueError:
        pass
    proof = put('synthetic-preflight.json',dict(status='PASS',scope='preflight',prediction_binding=dict(commit=commit)))
    implementation = put('synthetic-implementation.json',dict(kind='IMPLEMENTATION_READY',
        status='PRE_FORMAL_READY_PENDING_WEB_REVIEW',preflight_receipt=proof,**binding))
    web = put('synthetic-web.json',dict(kind='WEB_SECOND_REVIEW',status='PASS',reviewer='SYNTHETIC TEST ONLY',
        implementation_ready_sha256=implementation['sha256'],evidence=put('synthetic-web.txt','SYNTHETIC TEST; NOT A REAL REVIEW'),**binding))
    authorization = dict(kind='USER_TASK_FORMAL_RUN',formal_run_authorized=False,
        web_review_sha256=web['sha256'],evidence=put('synthetic-user.txt','SYNTHETIC TEST; NOT USER AUTHORIZATION'),**binding)
    auth = put('synthetic-authorization.json',authorization)
    payload = dict(schema=1,experiment='LETTER-Beauty-LLaMA-ED',implementation_ready=implementation,
        web_second_review=web,formal_authorization=auth,**binding)
    record = put('synthetic-gate.json',payload)
    negative, _ = gate.formal_gate(snapshot,commit,record['path'],record['sha256'])
    assert negative['status'] == 'INVALID'
    try:
        gate.formal_gate(snapshot,commit,record['path'],record['sha256'],required=True)
        raise AssertionError('explicit false authorization accepted')
    except ValueError:
        pass
    authorization['formal_run_authorized'] = True
    payload['formal_authorization'] = put('synthetic-authorization.json',authorization)
    record = put('synthetic-gate.json',payload)
    positive, _ = gate.formal_gate(snapshot,commit,record['path'],record['sha256'],required=True)
    assert positive['status'] == 'PASS'
    changed, _ = gate.formal_gate(snapshot,'0'*40,record['path'],record['sha256'])
    assert changed['status'] == 'INVALID'
    Path(web['path']).write_text('altered synthetic fixture')
    altered, _ = gate.formal_gate(snapshot,commit,record['path'],record['sha256'])
    assert altered['status'] == 'INVALID'

print(json.dumps(dict(status='PASS_SYNTHETIC_GATE_FIXTURES',source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    missing='PENDING or rejection',formal_authorization_false='rejected',source_mismatch='rejected',
    altered_review_hash='rejected',valid_synthetic_records='accepted',
    formal_submissions=0,note='Synthetic temp records are not real user or web approvals and are never passed to a runner.')))
