"""Verify the external weights and data listed in docs/assets.json."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    records = json.loads((ROOT/'docs/assets.json').read_text(encoding='utf-8'))['files']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', nargs='+', choices=sorted({r['group'] for r in records}))
    args = parser.parse_args()
    selected = [r for r in records if args.group is None or r['group'] in args.group]
    failed = []
    for record in selected:
        path = ROOT/record['path']
        if not path.is_file(): failed.append('MISSING '+record['path']); continue
        if path.stat().st_size != record['bytes']:
            failed.append('SIZE MISMATCH '+record['path']); continue
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''): digest.update(chunk)
        if digest.hexdigest() != record['sha256']: failed.append('HASH MISMATCH '+record['path'])
    for message in failed: print(message)
    print(f'{len(selected)-len(failed)}/{len(selected)} files verified')
    if failed: raise SystemExit(1)


if __name__=='__main__': main()
