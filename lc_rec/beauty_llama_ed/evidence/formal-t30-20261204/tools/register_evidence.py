import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path


COMMIT = '00693c7b793a5f2e6528159efe1617155bc36e50'
MANIFEST = 'd138b79c03f424215be46cfe7808cbe0b44e7b1140f8c8a05ca5334806dfe2a5'
READY_COMMIT = '6ef30673b1208d1a51b571ea7463bd03f4136b4b'
READY_SHA = '67b9a6d074f32b6ae6f79f195b347e2e7c4297565e20192aa08632c16a73e483'
REPO = '/home/addaswsw/recommend-worktrees/shuffle-v2'
SERVER = Path('/data/bwwu/lc-rec/beauty-llama-ed-20261203')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write_exact(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f'refusing to replace different evidence: {path}')
    else:
        with path.open('xb') as stream:
            stream.write(raw)


def extract(source, label):
    start = re.search(r'(?m)^【' + label + r'开始】[^\n]*\n', source)
    end = re.search(r'(?m)^【' + label + r'结束】', source)
    if not start or not end or start.end() >= end.start():
        raise ValueError(f'missing original evidence: {label}')
    return source[start.end():end.start()].encode()


def main():
    os.umask(0o077)
    session, output, gpu = sys.argv[1:]
    output = Path(output)
    if output.parent != SERVER or not re.fullmatch(r'formal-[a-z0-9][a-z0-9-]{0,39}', output.name):
        raise ValueError('invalid formal output')
    if not re.fullmatch(r'GPU-[0-9a-f-]{36}', gpu):
        raise ValueError('invalid GPU UUID')
    stage = Path(__file__).resolve().parents[1]
    messages = []
    for line in Path(session).open():
        item = json.loads(line)
        if item.get('type') == 'response_item' and item['payload'].get('role') == 'user':
            messages.extend(part['text'] for part in item['payload']['content']
                            if part.get('type') == 'input_text' and part['text'].startswith(
                                '这是一次性任务，请完全按照提示词的要求完成：# LETTER Beauty LLaMA ED'))
    if len(messages) != 1:
        raise ValueError('unable to identify unique exact current task')
    task, = messages
    write_exact(stage / 'task-user-original.txt', task.encode())
    remote_gate = SERVER / 'authorizations' / COMMIT / output.name
    gate_dir = stage / 'gate'
    binding = dict(source_commit=COMMIT, source_manifest_sha256=MANIFEST)
    run = dict(formal_output=str(output), gpu_uuid=gpu)

    def save(name, raw):
        write_exact(gate_dir / name, raw)
        return dict(path=str(remote_gate / name), sha256=digest(raw))

    def record(name, mapping):
        return save(name, (json.dumps(mapping, indent=2, ensure_ascii=False) + '\n').encode())

    ready_bytes = subprocess.check_output(['git', '-C', REPO, 'show', READY_COMMIT +
        ':lc_rec/beauty_llama_ed/evidence/closeout-20261204/implementation-ready.json'])
    if digest(ready_bytes) != READY_SHA:
        raise ValueError('pinned readiness bytes differ')
    ready = save('implementation-ready.json', ready_bytes)
    web_original = save('web-second-review-original.txt', extract(task, '网页 GPT 本次最终二审确认原文'))
    user_original = save('formal-authorization-original.txt', extract(task, '用户本轮正式授权原文'))
    web = record('web-second-review.json', dict(kind='WEB_SECOND_REVIEW', status='PASS',
        reviewer='网页 GPT', implementation_ready_sha256=READY_SHA, evidence=web_original, **binding))
    user = record('formal-authorization.json', dict(kind='USER_TASK_FORMAL_RUN', formal_run_authorized=True,
        web_review_sha256=web['sha256'], evidence=user_original, **binding, **run))
    gate = record('gate.json', dict(schema=2, experiment='LETTER-Beauty-LLaMA-ED', **binding, **run,
        implementation_ready=ready, web_second_review=web, formal_authorization=user))
    print(json.dumps(gate, indent=2))


if __name__ == '__main__':
    main()
