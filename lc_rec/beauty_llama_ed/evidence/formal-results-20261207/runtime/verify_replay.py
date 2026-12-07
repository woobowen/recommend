"""Reconstruct the frozen training plan on CPU and bind it to the formal receipt."""
import hashlib
import json
import os
from pathlib import Path

from lc_rec.beauty_llama_ed.data import Data
from lc_rec.beauty_llama_ed.train_config import config_at


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    output = Path('/data/bwwu/lc-rec/beauty-llama-ed-20261203/formal-20261204')
    effective = json.loads((output / 'training/attempt-1/effective.json').read_bytes())
    binding = effective['binding']
    assert Path.cwd() == Path(effective['cwd'])
    config = config_at(Path('lc_rec/beauty_llama_ed/config.json'))
    assert config == effective['effective_config']
    data = Data(config)
    replay = list(data.replay(config['recipe']['epochs']))
    actual_sha256 = hashlib.sha256(json.dumps(replay, separators=(',', ':')).encode()).hexdigest()
    assert actual_sha256 == binding['plan_sha']
    assert data.asset_identity == binding['assets'] and data.tokenizer_identity == binding['tokenizer']
    assert [len(epoch) for epoch in replay] == [16428] * 4
    assert dict(train=len(data.train), valid=len(data.valid), test=len(data.test)) == effective['dataset_rows']
    epochs = []
    for epoch in replay:
        assert all(len(rows) == len(templates) == 8 for rows, templates in epoch)
        trains = [row for rows, _ in epoch for row in rows]
        assert set(trains) == set(range(len(data.train)))
        epochs.append(dict(microbatches=len(epoch), presentations=len(trains), unique_rows=len(set(trains)),
                           padding_presentations=len(trains) - len(set(trains))))
    print(json.dumps(dict(plan_sha256=actual_sha256, assets_match=True, tokenizer_match=True,
                          dataset_rows=effective['dataset_rows'], epochs=epochs,
                          total_presentations=sum(epoch['presentations'] for epoch in epochs)), indent=2))


if __name__ == '__main__':
    main()
