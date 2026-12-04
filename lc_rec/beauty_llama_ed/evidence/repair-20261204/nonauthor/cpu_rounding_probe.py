"""Read-only CPU scalar-division counterexample in the actual installed torch."""
import json
import struct
import torch
import transformers

fp32 = lambda value: struct.unpack("<f",struct.pack("<f",value))[0]
value = -10.014598846435547
cpu_divide = float(torch.tensor(value,dtype=torch.float32)/5.)
reciprocal = fp32(value*fp32(.2))
native = fp32(value/5.)
assert cpu_divide == native and reciprocal != native
print(json.dumps(dict(status="PASS_CPU_COUNTEREXAMPLE", torch=torch.__version__,
    transformers=transformers.__version__, value=value, cpu_divide=cpu_divide,
    cuda_source_predicted_reciprocal=reciprocal, hf_python_divide_then_fp32=native,
    difference=reciprocal-native,
    note="No CUDA context or model loaded; CUDA behavior is predicted from pinned official kernel source and checked in real GPU scorer.")))
