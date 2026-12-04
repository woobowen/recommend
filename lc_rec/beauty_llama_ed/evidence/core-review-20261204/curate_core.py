"""Remove byte-identical staged copies and exact duplicate Q arrays; originals untouched."""
import hashlib,json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
root=here/'core'
metadata_path=root/'evidence/material-origins.json'
origins=json.loads(metadata_path.read_text())
numeric_path=root/'evidence/numerical/extraction.json'
numeric=json.loads(numeric_path.read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
q_array_aliases={}
for user in [0,8]:
    relative=f'evidence/numerical/q-user-{user}.npz'
    path=root/relative
    unique={};seen={};aliases={}
    with np.load(path,allow_pickle=False) as archive:
        all_arrays={name:archive[name] for name in archive.files}
    for name,array in all_arrays.items():
        identity=(array.dtype.str,array.shape,hashlib.sha256(array.tobytes()).hexdigest())
        canonical=seen.setdefault(identity,name)
        aliases[name]=canonical
        if name==canonical:unique[name]=array
    assert len(aliases)==6 and len(unique)==5
    # This file is a newly generated extraction, not an original experiment file.
    with path.open('wb') as stream:np.savez(stream,**unique)
    with np.load(path,allow_pickle=False) as archive:
        for name,canonical in aliases.items():assert archive[canonical].tobytes()==all_arrays[name].tobytes()
    for record in [origins[relative],next(r for r in numeric['q_witnesses'] if r['user']==user)]:
        for value in record['arrays'].values():value['array']=aliases[value['array']]
        record['array_aliases']=aliases
    origins[relative].update(bytes=path.stat().st_size,sha256=sha(path))
    q_array_aliases[relative]=aliases
numeric_path.write_text(json.dumps(numeric,ensure_ascii=False,indent=2)+'\n')
origins['evidence/numerical/extraction.json'].update(bytes=numeric_path.stat().st_size,sha256=sha(numeric_path))

# Preserve source/primary records as canonical; map distinct provenance to one byte copy.
def priority(path):
    name=path.relative_to(root).as_posix()
    order=next((i for i,prefix in enumerate(['source/','results/','evidence/final/',
        'evidence/numerical/','evidence/original-failure/','evidence/diagnosis/','evidence/reviews/','tools/']) if name.startswith(prefix)),20)
    return order,len(name),name
seen={};aliases={}
for path in sorted((p for p in root.rglob('*') if p.is_file() and p!=metadata_path),key=priority):
    relative=path.relative_to(root).as_posix()
    digest=sha(path)
    canonical=seen.setdefault(digest,relative)
    if canonical!=relative:
        assert path.read_bytes()==(root/canonical).read_bytes()
        path.unlink()  # Only a derived duplicate in this new staging directory.
        aliases[relative]=canonical
        origins[relative]['stored_as']=canonical
    else:
        origins.setdefault(relative,{}).update(bytes=path.stat().st_size,sha256=digest,stored_as=relative)
summary=dict(kind='REPACKAGING_CURATION_ONLY',duplicate_files_removed_from_new_staging=len(aliases),
    aliases=aliases,q_array_aliases=q_array_aliases,original_files_deleted=False,
    excluded_categories=['complete model/checkpoint/optimizer tensors','full intermediate vocabulary dumps',
       'unrelated A/Aprime/B result payloads','full datasets/tokenizer payloads','duplicate source trees',
       'old packaging transport files and historical backup material'],
    limitation='Only task-created duplicate staging copies are unlinked. Original ZIP, extracted original evidence and server assets are untouched.')
(root/'evidence/curation.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
metadata_path.write_text(json.dumps(origins,ensure_ascii=False,indent=2)+'\n')
for name in ['curate_core.py']:
    (root/'tools'/name).write_bytes((here/name).read_bytes())
print(json.dumps(dict(status='CURATED',physical_files=sum(p.is_file() for p in root.rglob('*')),
      logical_origins=len(origins),staged_duplicate_files=len(aliases),unique_q_arrays_per_user=5),indent=2))
