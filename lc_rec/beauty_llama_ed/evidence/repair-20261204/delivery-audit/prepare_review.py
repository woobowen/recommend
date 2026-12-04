"""Prepare one curated, lossless review tree; never copy a whole working tree.

Run only after raw-new has been curated and the final report is truthful.
This script does not build/publish a ZIP or export large states from the server.
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile


SECRET = re.compile(rb"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}"
                    rb"|github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{30,}")
FORBIDDEN = {'.git', '__pycache__', '.ssh', '.env', 'node_modules', '.venv'}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def safe_relative(name):
    p = PurePosixPath(name)
    return (not p.is_absolute() and '..' not in p.parts and '\\' not in name
            and all(part not in FORBIDDEN and not part.startswith(('id_rsa', 'id_ed25519')) for part in p.parts))


def check_file(path, relative):
    require(safe_relative(relative) and path.is_file() and not path.is_symlink(), f'unsafe input {path}')
    tail = b''
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            data = tail + block
            require(SECRET.search(data) is None, f'possible credential in {path}')
            tail = data[-1024:]


def inventory_tree(root, prefix, plan, origin, exclusions=None):
    require(root.is_dir() and not root.is_symlink(), f'missing input tree {root}')
    for path in sorted(root.rglob('*')):
        require(not path.is_symlink(), f'symlink input {path}')
        relative_path = path.relative_to(root)
        if '__pycache__' in relative_path.parts or path.suffix in {'.pyc', '.pyo'}:
            if exclusions is not None:
                exclusions.append(dict(source=str(path), logical_destination=(PurePosixPath(prefix)/relative_path.as_posix()).as_posix(),
                    reason='Python runtime cache; excluded from review material, original retained'))
            continue
        if path.is_dir():
            continue
        relative = (PurePosixPath(prefix) / path.relative_to(root).as_posix()).as_posix()
        check_file(path, relative)
        require(relative not in plan, f'duplicate logical destination {relative}')
        plan[relative] = path
        origin[relative] = str(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--git-root', type=Path, required=True)
    ap.add_argument('--source-commit', required=True)
    ap.add_argument('--start-commit', default='16309abf4e76ac8949f2e8555072f01a89e4e722')
    ap.add_argument('--old-stage', type=Path, required=True)
    ap.add_argument('--raw-new', type=Path, required=True)
    ap.add_argument('--nonauthor', type=Path, action='append', default=[])
    ap.add_argument('--current-task', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--status', choices=('PRE_FORMAL_READY_PENDING_WEB_REVIEW', 'PARTIAL', 'BLOCKED'), required=True)
    ap.add_argument('--staged', type=Path, required=True)
    ap.add_argument('--plan-only', action='store_true')
    args = ap.parse_args()
    git_root = args.git_root.resolve()
    old = args.old_stage.resolve()
    require(re.fullmatch(r'[0-9a-f]{40}', args.source_commit), 'a full fixed source commit is required')
    actual = subprocess.check_output(['git', 'rev-parse', args.source_commit+'^{commit}'], cwd=git_root, text=True).strip()
    require(actual == args.source_commit, 'commit resolution mismatch')
    staged = args.staged.resolve()
    require(not staged.exists() and not staged.is_relative_to(old) and not staged.is_relative_to(args.raw_new.resolve()),
            'staging must be a fresh separate directory')
    plan, origin, exclusions = {}, {}, []
    # Keep old originals under explicit historical identities. This is a filtered
    # previous review tree, not an old ZIP, environment or repository clone.
    inventory_tree(old/'references', 'references', plan, origin, exclusions)
    inventory_tree(old/'evidence', 'evidence/history-20261203', plan, origin, exclusions)
    inventory_tree(old/'source', 'references/previous-delivery-source', plan, origin, exclusions)
    inventory_tree(args.raw_new.resolve(), 'evidence/repair-20261204', plan, origin, exclusions)
    for number, folder in enumerate(args.nonauthor):
        inventory_tree(folder.resolve(), f'evidence/nonauthor-current/{number}-{folder.name}', plan, origin, exclusions)
    for src, dest in ((old/'requirements.md', 'requirements-history-20261203.md'),
                      (old/'README.md', 'references/previous-delivery-README.md'),
                      (args.current_task.resolve(), 'requirements-current.md'),
                      (args.report.resolve(), 'FINAL_REPORT.md')):
        check_file(src, dest)
        plan[dest], origin[dest] = src, str(src)
    # Exact exported final code/dependencies, not mutable working-tree bytes.
    with tempfile.TemporaryDirectory(prefix='beauty-ed-review-export-') as tmp:
        archive = Path(tmp)/'source.tgz'
        exporter = git_root/'lc_rec/beauty_llama_ed/tools/export_snapshot.py'
        subprocess.run([sys.executable, '-B', str(exporter), args.source_commit, str(archive)], cwd=git_root, check=True)
        unpacked = Path(tmp)/'export'
        unpacked.mkdir()
        with tarfile.open(archive) as tar:
            names = [member.name for member in tar.getmembers()]
            require(len(names) == len(set(names)), 'duplicate export member')
            require(all(member.isfile() and safe_relative(member.name) for member in tar.getmembers()),
                    'unsafe source export')
            tar.extractall(unpacked)
        inventory_tree(unpacked, 'source', plan, origin, exclusions)
        for name in list(origin):
            if name.startswith('source/'):
                origin[name] = 'git:'+args.source_commit+':'+name.removeprefix('source/')
        source_manifest = unpacked/'SOURCE.sha256'
        for line in source_manifest.read_text().splitlines():
            digest, relative = line.split('  ', 1)
            require(sha(unpacked/relative) == digest, 'source export payload differs')
        print(json.dumps(dict(status='CURATED_MATERIAL_PLAN', source_commit=args.source_commit,
            logical_files=len(plan), logical_bytes=sum(p.stat().st_size for p in plan.values()),
            curation_exclusions=exclusions,
            largest=sorted(((p.stat().st_size, dest) for dest,p in plan.items()), reverse=True)[:20]),
            indent=2), flush=True)
        if args.plan_only:
            return
        staged.mkdir(mode=0o700, parents=True)
        for dest, path in plan.items():
            out = staged/dest
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, out, follow_symlinks=False)
            require(out.stat().st_ino != path.stat().st_ino or out.stat().st_dev != path.stat().st_dev,
                    'staged file must not be a writable hardlink to original')
            require(sha(out) == sha(path), f'copied bytes differ {dest}')
        # Same immutable baseline in the user prompt; old failures remain intact.
        diff = subprocess.check_output(['git', 'diff', '--binary', args.start_commit, args.source_commit,
                                       '--', 'lc_rec/beauty_llama_ed'], cwd=git_root)
        (staged/'source/repair-vs-start.diff').write_bytes(diff)
        (staged/'evidence/material-origins.json').write_text(json.dumps(origin, ensure_ascii=False, indent=2)+'\n')
        (staged/'evidence/curation-exclusions.json').write_text(json.dumps(exclusions, ensure_ascii=False, indent=2)+'\n')
        binding = dict(source_commit=args.source_commit, start_commit=args.start_commit,
                       source_manifest_sha256=sha(staged/'source/SOURCE.sha256'),
                       status=args.status, formal_run_started=False, web_second_review='PENDING',
                       source_export_tool=identity(exporter),
                       limitation='The final selected trainable state includes all 470 tensors (embedding/head, LoRA and cross). External base checkpoints and the final full optimizer state remain on the user server with identities and recovery paths; epoch20 latest was atomically replaced after successful restoration. See FINAL_REPORT.md for exact scope; this is not a bundled training environment.')
        (staged/'evidence/current-source-binding.json').write_text(json.dumps(binding, ensure_ascii=False, indent=2)+'\n')
        readme = f'''# LETTER–Beauty–LLaMA ED 本轮修复审核\n\n总状态：`{args.status}`。正式实验未启动，网页二审待进行。各项验收以 `FINAL_REPORT.md` 的实际结论为准。\n\n- `requirements-current.md`：本轮任务与授权原文。`requirements-history-20261203.md`：上轮任务，保留历史身份。\n- `source/`：最终固定 Git 源码、依赖、有效配置与相对指定起点的 diff，commit `{args.source_commit}`。\n- `evidence/repair-20261204/`：本轮已整理的原始执行、诊断、预跑、恢复、候选、逐用户复算、资源及发布证据。\n- `evidence/nonauthor-current/`：实际独立审阅脚本和原始输出；作者编写的检查须按其记录标明，不能自动当作非作者 PASS。\n- `evidence/history-20261203/` 与 `references/previous-delivery-source/`：旧失败及其源码，始终保持失败事实；不能把其中的派生 audit-view 或 diagnostic 退出 0 当成本轮最终预跑成功。\n- `references/`：固定 Beauty 数据、V2 replay、方法依据、A/A′/B 必要材料及原评价实现。重复字节可由 ZIP 构建器在 `MANIFEST.json` 中指向一份存储。\n\n本包保存审核所需证据；完整 LLaMA 原资产及未入包的大型状态继续保存在用户服务器。身份、来源、内容提取范围及取回办法见各状态清单和最终报告。缺项应按实际结论标 PARTIAL/BLOCKED，不能由打包检查推定通过。\n\n直接解压可审读所有存储成员；如需恢复所有逻辑路径，使用 `source/lc_rec/beauty_llama_ed/tools/restore_review.py ZIP NEW_DIRECTORY`。构建器会实际校验成员、CRC、危险路径、秘密、解压及所有逻辑成员 SHA-256，最终 ZIP 大小和整体 SHA-256 在包外。\n'''
        (staged/'README.md').write_text(readme)
    print(json.dumps(dict(staged=str(staged), status='STAGED_NOT_ZIPPED',
                         next_command=[sys.executable, str(git_root/'lc_rec/beauty_llama_ed/tools/build_review_zip.py'),
                                       str(staged), 'ABSOLUTE_FINAL_ZIP_PATH']), ensure_ascii=False, indent=2))


def identity(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


if __name__ == '__main__':
    main()
