"""CPU-only reader for the known tensor-only torch.save archives in this review.

No torch import, model construction, GPU access or arbitrary pickle globals.
BF16 is represented by its exact uint16 bits; fp32/fp64/int64 retain their dtype.
"""
import collections
import io
import pickle
import zipfile
import numpy as np


class Tensor:
    def __init__(self, storage, offset, shape, stride, requires_grad=False, hooks=None, metadata=None):
        dtype, payload = storage
        self.torch_dtype = dtype
        numerical = {'BFloat16Storage':'<u2','FloatStorage':'<f4','DoubleStorage':'<f8',
                     'LongStorage':'<i8','IntStorage':'<i4','BoolStorage':'?','HalfStorage':'<f2'}[dtype]
        dt = np.dtype(numerical)
        assert offset >= 0 and all(s >= 0 for s in stride)
        maximum = offset + sum((int(n)-1)*int(s) for n,s in zip(shape,stride)) if all(shape) else offset
        assert not all(shape) or (maximum+1)*dt.itemsize <= len(payload)
        self.array = np.ndarray(tuple(shape), dtype=dt, buffer=payload, offset=int(offset)*dt.itemsize,
                                strides=tuple(int(s)*dt.itemsize for s in stride))

    def fp(self):
        if self.torch_dtype == 'BFloat16Storage':
            return (self.array.astype('<u4') << 16).view('<f4')
        return self.array


def load(path):
    with zipfile.ZipFile(path) as archive:
        names=archive.namelist()
        pickles=[n for n in names if n.endswith('/data.pkl')]
        assert len(pickles)==1
        root=pickles[0][:-len('data.pkl')]
        storage={}
        class Restricted(pickle.Unpickler):
            def find_class(self,module,name):
                if (module,name)==('collections','OrderedDict'):return collections.OrderedDict
                if module=='torch' and name in {'BFloat16Storage','FloatStorage','DoubleStorage',
                                                'LongStorage','IntStorage','BoolStorage','HalfStorage'}:return name
                if (module,name)==('torch._utils','_rebuild_tensor_v2'):return Tensor
                raise ValueError('unsupported pickle global '+module+'.'+name)
            def persistent_load(self,pid):
                kind,dtype,key,location,count=pid
                assert kind=='storage' and isinstance(key,str)
                if key not in storage:storage[key]=(dtype,archive.read(root+'data/'+key))
                return storage[key]
        return Restricted(io.BytesIO(archive.read(pickles[0]))).load()
