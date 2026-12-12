"""Nonzero and tail-batch controls for the native SID evaluator, without changing data or training."""
import json
import math
from pathlib import Path
import sys
from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch

sys.path.insert(0,str(Path('experiments/experiment_e/grid_native').resolve()))
results={}
for name in ('beauty','toys','instruments'):
    config=OmegaConf.load(f'experiments/ipa_eight/grid_sources/{name}-decoder-42-config.yaml')
    metric=instantiate(config.model.evaluator)
    labels=torch.tensor([[3,5,7,1]]*5)
    # Candidates have the same first three codewords, off by one or more at level four.
    candidates=labels[:,None].expand(-1,10,-1).clone()
    candidates[:,:,3]=torch.arange(2,12)
    for row,rank in enumerate((1,5,6,10)):
        candidates[row,rank-1]=labels[row]
    scores=torch.arange(10,0,-1).float().expand(5,-1)/55
    for part in (slice(0,4),slice(4,5)):
        metric(marginal_probs=scores[part].flip(1),generated_ids=candidates[part].flip(1),labels=labels[part])
    got={k:float(v.compute()) for k,v in metric.metrics.items()}
    expected={'recall@5':2/5,'recall@10':4/5,
              'ndcg@5':sum(1/math.log2(i+1) for i in (1,5))/5,
              'ndcg@10':sum(1/math.log2(i+1) for i in (1,5,6,10))/5}
    assert set(got)==set(expected) and max(abs(got[k]-v) for k,v in expected.items())<1e-6
    results[name]=dict(expected=expected,actual=got)
print(json.dumps(dict(kind='synthetic, metric only',batches=[4,1],hit_ranks=[1,5,6,10,None],results=results),indent=2))
