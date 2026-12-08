"""Derive executable preflight inputs from live asset verification receipts."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
PROJECT = '/home/jcy/GRID_wmh_Qwen_TIGER_20261009'


def read(name):
    return json.loads((HERE / name).read_text(encoding='utf-8-sig'))


def main():
    sources = read('g1-g4-asset-receipt.json')
    control = read('g3-control-source-receipt.json')
    for key, item in sources.items():
        snapshot = control['snapshot'] if key == 'G3' else item['source']['root']
        config = item['control_config'] if key == 'G3' else item['effective_config']
        identities = [item['checkpoint'], item['sid'], config, *item['test_axis']['shards']]
        files = {asset['path']: asset['sha256'] for asset in identities}
        if key == 'G3':
            files.update(control['files'])
        body = {'id': key, 'project': PROJECT, 'snapshot': snapshot,
                'config': config['path'], 'checkpoint': item['checkpoint']['path'],
                'sid': item['sid']['path'], 'files': files,
                'item_count': item['item_count'], 'expected_users': item['expected_users'],
                'ordered_test_axis_sha256': item['test_axis']['ordered_user_item_sequence_sha256']}
        if key != 'G3':
            body['source_manifest'] = item['source']['manifest']
        (HERE / f'{key}.json').write_text(json.dumps(body, indent=2) + '\n',
                                               encoding='utf-8')


if __name__ == '__main__':
    main()
