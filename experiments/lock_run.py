"""Reject changed data or settings before the launcher resumes or skips a run (stdlib).

Domains are locked when first used: CA before training, CT/NY when F/B-BN or final evaluation
first needs them. A later change of any locked item stops the launcher.
"""
import argparse
import json
from pathlib import Path

from common.protocol_v3 import add_data_args, data_signature, digest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_data_args(p)
    p.add_argument('--work_dir', required=True)
    p.add_argument('--settings', required=True)
    p.add_argument('--split_json', required=True)
    p.add_argument('--domains', nargs='+', default=['CA'], choices=['CA', 'CT', 'NY'])
    args = p.parse_args(argv)
    path = Path(args.work_dir) / 'protocol_lock.json'
    lock = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    current = {'settings': args.settings, 'split_sha256': digest(args.split_json)}
    for key, value in current.items():
        if key in lock and lock[key] != value:
            raise ValueError(f'{key} changed since this run root was created; use a new RUN_ROOT')
        lock[key] = value
    lock.setdefault('data', {})
    for domain in args.domains:
        signature = data_signature(getattr(args, domain.lower() + '_root'))
        if domain in lock['data'] and lock['data'][domain] != signature:
            raise ValueError(f'{domain} data changed since it was first used in this run root')
        lock['data'][domain] = signature
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lock, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
