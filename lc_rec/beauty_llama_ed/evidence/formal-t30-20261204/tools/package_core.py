import hashlib
import json
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath


MANIFEST = 'SHA256SUMS.txt'
FORBIDDEN_SUFFIXES = {'.tgz', '.zip', '.tar', '.gz', '.pt', '.safetensors', '.bin'}
SECRET = re.compile(rb'-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:github_pat_|gh[pousr]_)[A-Za-z0-9_]{22,}'
                    rb'|\bAKIA[A-Z0-9]{16}\b|\bsk-(?:proj-|live-)?[A-Za-z0-9_-]{24,}'
                    rb'|(?:bearer|password|access[_ -]?token)\s*[:=]\s*["\x27]?[A-Za-z0-9_./+@=-]{20,}', re.I)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def check_name(name):
    path = PurePosixPath(name)
    if not re.fullmatch(r'[A-Za-z0-9._/-]+', name) or path.is_absolute() or path.as_posix() != name or any(
            part in {'.', '..', '.git', '.ssh'} for part in path.parts) or path.suffix in FORBIDDEN_SUFFIXES:
        raise ValueError(f'unsafe or out-of-scope member: {name}')


def collect(folder):
    manifest = {}
    for path in sorted(folder.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'symlink not allowed: {path}')
        if path.is_dir():
            continue
        name = path.relative_to(folder).as_posix()
        if name == MANIFEST:
            continue
        check_name(name)
        raw = path.read_bytes()
        if SECRET.search(raw):
            raise ValueError(f'potential secret; manual review needed: {name}')
        raw.decode('utf-8')
        manifest[name] = dict(sha256=digest(raw), size=len(raw))
    if not manifest:
        raise ValueError('no review material')
    return manifest


def main():
    folder, file = map(Path, sys.argv[1:])
    if file.exists() or file.with_name(file.name + '.part').exists():
        raise FileExistsError(file)
    manifest = collect(folder)
    (folder / MANIFEST).write_text(''.join(f'{info["sha256"]}  {name}\n' for name, info in manifest.items()))
    candidate = file.with_name(file.name + '.part')
    with zipfile.ZipFile(candidate, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
        for name in sorted([*manifest, MANIFEST]):
            bundle.write(folder / name, name)
    with zipfile.ZipFile(candidate) as bundle, tempfile.TemporaryDirectory(prefix='ed-t30-verify-') as scratch:
        names = bundle.namelist()
        if len(names) != len(set(names)) or set(names) != {*manifest, MANIFEST} or bundle.testzip() is not None:
            raise ValueError('ZIP member set or CRC differs')
        for name in names:
            check_name(name)
        bundle.extractall(scratch)
        if collect(Path(scratch)) != manifest or (Path(scratch) / MANIFEST).read_bytes() != (folder / MANIFEST).read_bytes():
            raise ValueError('extracted digests differ')
    os.replace(candidate, file)
    print(json.dumps(dict(path=str(file.resolve()), bytes=file.stat().st_size, sha256=digest(file.read_bytes()),
                          members=len(manifest)+1, sum_member_bytes=sum(entry['size'] for entry in manifest.values()),
                          largest_uncompressed=sorted(manifest.items(), key=lambda item: -item[1]['size'])[:8],
                          unique_members_and_safe_paths=True, zip_crc32_and_extraction='PASS',
                          member_sha256_and_secret_pattern_scan='PASS'), indent=2))


if __name__ == '__main__':
    main()
