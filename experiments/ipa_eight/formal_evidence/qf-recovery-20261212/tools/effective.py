"""Recreate and hash the actual config using the already versioned frozen rows."""
from pathlib import Path
import json, hashlib, sys
def restore(document,axis_path):
    axis=axis_path.read_bytes()
    data=json.loads(axis)
    record=document['settings']
    assert hashlib.sha256(axis).hexdigest()==record['validation_axis_sha256']
    assert record['validation_axis']=={'from':'formal_grid_axes/instruments.json','field':'rows'}
    record['validation_axis']=data['rows']
    raw=(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    assert hashlib.sha256(raw).hexdigest()==document['sha256']
    return raw
if __name__=='__main__':
    doc=json.loads(Path(sys.argv[1]).read_bytes())
    sys.stdout.buffer.write(restore(doc,Path(sys.argv[2])))
