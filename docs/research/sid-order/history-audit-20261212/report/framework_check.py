"""Read exact published upstream sources in memory. Only file digests and line ranges are saved."""
import ast,urllib.request,hashlib,json,time,sys
from pathlib import Path
snap='snap-research/GRID/2fe3475b2d369580234093f35d52b1a2f54d0472/'
hf='huggingface/transformers/'
src=next(Path('ed/5seed Results/delivery/source_snapshots').glob('34057*'))
urls=[(snap+'src/data/loading/components/collate_functions.py',['def collate_with_sid_causal_duplicate','torch.randint','if current_idx in select_seqs']),
 (snap+'src/models/modules/semantic_id/tiger_generation_model.py',['def _beam_search_one_step','marginal_log_prob.repeat_interleave','reorder_cache']),
 (hf+'v4.47.0/src/transformers/models/t5/modeling_t5.py',['bidirectional=(not self.is_decoder)','scores = torch.matmul','position_bias = position_bias + causal_mask','position_bias = layer_outputs[2]','module.q.weight.data']),
 (hf+'v4.47.0/src/transformers/cache_utils.py',['def reorder_cache','def batch_repeat_interleave']),
 (hf+'v4.31.0/src/transformers/models/llama/modeling_llama.py',['def apply_rotary_pos_emb','attn_weights = torch.matmul','shift_logits = logits','position_ids = attention_mask','past_state.index_select']),
 (hf+'v4.31.0/src/transformers/generation/utils.py',['self._reorder_cache(model_kwargs']),
 ('pytorch/pytorch/v2.6.0/torch/nn/functional.py',['scaled_dot_product_attention =','attn_bias +=','upper left causal bias'])]
start=time.monotonic()
records=[]
for path,terms in urls:
 url='https://raw.githubusercontent.com/'+path
 row={'url':url}
 for attempt in range(2):
  try:
   data=urllib.request.urlopen(url,timeout=20).read();break
  except OSError as err:row.setdefault('read_errors',[]).append(str(err))
 else:records.append(row);continue
 row.update(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),line_numbers={k:[n for n,l in enumerate(data.decode().splitlines(),1) if k in l] for k in terms})
 if path.startswith(snap):
  local=src/path[len(snap):]
  row.update(local=str(local),equal_bytes=data==local.read_bytes())
  def functions(raw):
   return {n.name:ast.dump(n) for n in ast.walk(ast.parse(raw)) if isinstance(n,ast.FunctionDef) and n.name in ('collate_with_sid_causal_duplicate','_beam_search_one_step')}
  a,b=functions(data),functions(local.read_bytes())
  assert a and a.keys()==b.keys()
  row['same_method_AST']={key:a[key]==b[key] for key in a}
 records.append(row)
print(json.dumps(dict(seconds=time.monotonic()-start,python=sys.version,records=records),indent=2))
