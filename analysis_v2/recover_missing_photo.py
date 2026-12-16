"""Restore one V1 photo byte-for-byte when its frozen source URL fails.

Never edits the frozen manifest or model code. A recovery is accepted only if
its SHA-256 matches the original photo hash from the frozen V1 manifest.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'experiment'))
from settings import OUT, FROZEN  # noqa: E402


def find_photo(photo_id: int) -> dict:
    for name in ('manifest.json.gz', 'background_donors.json.gz'):
        with gzip.open(FROZEN / name, 'rt', encoding='utf-8-sig') as f:
            records = json.load(f)
        for row in records:
            if int(row['photo']) == photo_id:
                return row
    raise SystemExit(f'Photo {photo_id} was not found in the frozen V1 records.')


def hexdigest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safely_save(blob: bytes, dest: Path, expected: str) -> None:
    if hexdigest(blob) != expected:
        raise ValueError('SHA-256 mismatch; refusing to store an altered image.')
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='recover_', dir=str(dest.parent))
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(blob)
        os.replace(temp, dest)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo_id', type=int, help='Photo ID shown in the 404 error')
    parser.add_argument('--file', type=Path, help='Exact JPEG obtained from a teammate or alternative source')
    args = parser.parse_args()

    row = find_photo(args.photo_id)
    expected = row['sha256']
    dest = OUT / 'photos' / str(args.photo_id % 256) / str(args.photo_id)
    print(f'V1 photo: {args.photo_id}\nDestination: {dest}\nExpected SHA-256: {expected}', flush=True)
    if dest.exists() and hexdigest(dest.read_bytes()) == expected:
        print('Already cached and verified. Nothing to do.')
        return

    if args.file:
        blob = args.file.read_bytes()
        if hexdigest(blob) != expected:
            raise SystemExit('The supplied file does NOT match the frozen V1 SHA-256. Nothing was changed.')
        safely_save(blob, dest, expected)
        print('RECOVERED exact V1 photo from supplied file.')
        return

    original = row['url']
    candidates = [
        original,
        original.replace('inaturalist-open-data.s3.amazonaws.com',
                         'inaturalist-open-data.s3.us-east-1.amazonaws.com'),
        original.replace('https://inaturalist-open-data.s3.amazonaws.com',
                         'https://static.inaturalist.org'),
    ]
    seen = set()
    for url in candidates:
        if url in seen:
            continue
        seen.add(url)
        print(f'Trying: {url}', flush=True)
        try:
            response = requests.get(url, timeout=(12, 45))
            print(f'  HTTP {response.status_code}', flush=True)
            if response.status_code != 200:
                continue
            actual = hexdigest(response.content)
            if actual != expected:
                print(f'  SHA-256 differs ({actual}); rejected. Not necessarily the same image bytes.', flush=True)
                continue
            safely_save(response.content, dest, expected)
            print('RECOVERED exact V1 bytes; you can rerun reproduce.py now.')
            return
        except requests.RequestException as exc:
            print(f'  Network error: {exc}', flush=True)

    print('NOT RECOVERED: No tested location supplied the exact V1 bytes.\n'
          'You can try again later, or obtain the original photo from a teammate.\n'
          'If a teammate provides the original file, run this program again with --file PATH.\n'
          'Do not substitute a different JPEG or modify the frozen manifest.', flush=True)
    sys.exit(2)


if __name__ == '__main__':
    main()
