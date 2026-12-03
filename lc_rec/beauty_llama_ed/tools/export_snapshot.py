"""Export precise pinned files, excluding archived logs and large assets."""
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tarfile

rev, dest = sys.argv[1:]
roots = ("lc_rec/beauty_llama_ed/", "lc_rec/beauty_history_attention/", "lc_rec/a0_beauty/",
         "lc_rec/letter/scripts/", "lc_rec/letter/vendor/LETTER/LETTER-LC-Rec/",
         "lc_rec/shuffle_v2/", "lc_rec/shuffle/")
fixed = {"lc_rec/beauty_history_attention/config_causal.json",
         "lc_rec/shuffle_v2/a0_beauty_letter_aprime.json",
         "lc_rec/shuffle_v2/a0_beauty_letter.json",
         "lc_rec/letter/review/final_audit_20261113/external/official_cce.py",
         "lc_rec/shuffle/results/v2-a0-beauty-letter/final-r0/metrics.csv"}
files = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", rev]).decode().splitlines()
selected = [p for p in files if p in fixed or (p.startswith(roots) and (
    ((p.endswith(".py") or p.endswith("ds_z2_bf16.json")) and
     not {"evidence", "results"}.intersection(Path(p).parts)) or
    (p.startswith(roots[0]) and not {"evidence", "__pycache__"}.intersection(Path(p).parts))))]

with tarfile.open(dest, "x:gz") as tar:
    def put(name, payload):
        entry = tarfile.TarInfo(name)
        entry.mode, entry.size = 0o400, len(payload)
        tar.addfile(entry, io.BytesIO(payload))
    manifest = []
    for name in selected:
        data = subprocess.check_output(["git", "show", f"{rev}:{name}"])
        manifest.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
        put(name, data)
    put("SOURCE.sha256", "".join(manifest).encode())
print(len(selected))
