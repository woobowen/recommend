"""CPU callback boundary test using the three actual candidate B0 configs."""
from pathlib import Path
import json
from types import SimpleNamespace
import torch
import lightning
from hydra.utils import instantiate
from omegaconf import OmegaConf

results = {}
trainer = SimpleNamespace(strategy=SimpleNamespace(reduce_boolean_decision=bool))
for domain in ('beauty','toys','instruments'):
    native = Path('experiments/ipa_eight/grid_sources')/f'{domain}-decoder-42-config.yaml'
    callbacks = OmegaConf.load(native).callbacks
    ck = instantiate(callbacks.model_checkpoint, dirpath=None)
    stop = instantiate(callbacks.early_stopping)
    assert ck.monitor == stop.monitor == 'val/recall@5' and ck.save_top_k==1 and not ck.save_weights_only
    trace = []
    for i, v in enumerate([.05,.04,.06,.06]+[.05]*9,1):
        t = torch.tensor(v)
        changed = ck.check_monitor_top_k(trainer,t)
        if changed:
            ck.kth_best_model_path = str(i)
            ck.best_k_models = {str(i):t}
        end,reason = stop._evaluate_stopping_criteria(t)
        trace.append(dict(check=i,value=v,selected=ck.kth_best_model_path,stop=end,reason=reason))
        assert end == (i==13) and ck.kth_best_model_path == ('1' if i<3 else '3')
    assert stop._evaluate_stopping_criteria(torch.tensor(float('nan')))[0]
    results[domain]=trace
print(json.dumps(dict(lightning=lightning.__version__,torch=torch.__version__,
                      kind='synthetic callback boundary inputs, no fit, no checkpoint write',
                      nan_stop=True,trace=results),indent=2))
