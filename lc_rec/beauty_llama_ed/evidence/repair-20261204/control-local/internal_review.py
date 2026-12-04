"""Author's internal audit; independent review is separate."""
import ast,hashlib,json,subprocess
from pathlib import Path
root=Path('/home/addaswsw/recommend-worktrees/shuffle-v2')
p=root/'lc_rec/beauty_llama_ed'
sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
files={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in p.rglob('*.py')}
for f in files: ast.parse((root/f).read_text())
config=json.loads((p/'config.json').read_text()); limits=json.loads((p/'formal_limits.json').read_text())
checks=dict(syntax_all_ed_python=True,config_cross_layers=config['cross_layers']==[7,15,23,31],
 config_cross_width=config['cross_width']==512,
 user_approved_caps_unchanged=(limits['train_job_seconds'],limits['evaluation_job_seconds'])==(59*3600,47*3600),
 final_production_explicit_fixed_prefix='model = FixedPrefixInference(model)' in (p/'generate.py').read_text(),
 causal_cache_retired='supports_self_cache = False' in (p/'inference.py').read_text(),
 teacher_tail_excludes_fillers='logits[:count]' in (p/'train.py').read_text(),
 optimizer_restore_exact='exact_tree(state["optimizer"], optim.state_dict()' in (p/'train.py').read_text(),
 launcher_requires_actual_gate='required=args.submit' in (p/'launch.py').read_text())
# Text assertions are limited source wiring evidence, never a runtime proof.
record=dict(status='PASS' if all(checks.values()) else 'PARTIAL',reviewer='/root (production author)',
 source_commit=sha,checks=checks,source_hashes=files,
 limits='Static syntax/wiring plus direct code inspection only. Runtime behavior must be backed by final real-7B and separate reviewer evidence.')
out=Path('/home/addaswsw/recommend-support/beauty-ed-repair-20261204/internal-review-static.json')
out.write_text(json.dumps(record,indent=2)+'\n'); print(json.dumps({k:v for k,v in record.items() if k!='source_hashes'},indent=2))
assert all(checks.values())
