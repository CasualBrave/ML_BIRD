r"""Select labeled, balanced samples from already-downloaded ML_BIRD photos.

This NEVER downloads photos and NEVER alters V1's data or experiments.

From the ML_BIRD repository root (Windows PowerShell):
    .\.venv\Scripts\python.exe analysis_v2\sample_100_from_cache.py --status
    .\.venv\Scripts\python.exe analysis_v2\sample_100_from_cache.py --split test
    .\.venv\Scripts\python.exe analysis_v2\sample_100_from_cache.py --split test --species-count 10 --per-species 10

`test` is a frozen V1 held-out split, NOT an independently new dataset. Do not
use it to tune models and then claim it is an untouched final evaluation.
"""

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DATA = (
    Path('F:/data/ML_BIRD')
    if os.name == 'nt' and Path('F:/data').is_dir()
    else Path.home() / 'data' / 'ML_BIRD'
)
DATA = Path(os.environ.get('ML_BIRD_DATA', DEFAULT_DATA)).expanduser()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--status', action='store_true', help='Only report how many local photos are available in each split.')
    ap.add_argument('--split', default='test', choices=('test', 'validation', 'probe', 'train', 'any'),
                    help='Choose photos from this split (default: test). Use train only for a software smoke test.')
    ap.add_argument('--per-species', type=int, default=5, help='Select this many photos per selected species.')
    ap.add_argument('--species-count', type=int, default=None,
                    help='Select this many species with sufficient cached photos; useful while downloads are incomplete.')
    ap.add_argument('--seed', type=int, default=20261216, help='Deterministic random seed.')
    ap.add_argument('--output', type=Path, default=REPO / 'test_images', help='Destination folder.')
    ap.add_argument('--allow-partial', action='store_true', help='Create a smaller sample if any species has too few local photos.')
    ap.add_argument('--verify-sha', action='store_true', help='Check source photo SHA-256 before copying.')
    args = ap.parse_args()
    if args.per_species < 1:
        ap.error('--per-species must be >=1')
    if args.species_count is not None and not 1 <= args.species_count <= 20:
        ap.error('--species-count must be between 1 and 20')

    manifest_path = REPO / 'frozen' / 'manifest.json.gz'
    species_path = REPO / 'frozen' / 'dataset.json'
    if not manifest_path.is_file() or not species_path.is_file():
        ap.error('Run this script from a copy of the ML_BIRD repository, in analysis_v2/.')
    with gzip.open(manifest_path, 'rt', encoding='utf-8-sig') as stream:
        rows = json.load(stream)
    with species_path.open(encoding='utf-8-sig') as stream:
        species = json.load(stream)['species']
    by_split = Counter()
    available = defaultdict(list)
    for row in rows:
        photo_id = row['photo']
        # Same immutable cache layout used in experiment/inputs.py: Photos.path().
        photo_path = DATA / 'photos' / str(photo_id % 256) / str(photo_id)
        if photo_path.is_file():
            split = row['split']
            by_split[split] += 1
            if args.split == 'any' or args.split == split:
                available[row['y']].append((row, photo_path))

    print('Local photo cache:', DATA / 'photos')
    print('Available originals by split:', ', '.join(f'{k}={by_split[k]}' for k in ('train', 'probe', 'validation', 'test')))
    if args.status:
        print('Per-species available counts in selected split:', args.split)
        for i, record in enumerate(species):
            print(f'  {record["common"]:<8} {len(available[i]):>5}')
        return

    rng = random.Random(args.seed)
    if args.species_count is not None:
        eligible = [i for i in range(len(species)) if len(available[i]) >= args.per_species]
        if len(eligible) < args.species_count:
            print(f'Only {len(eligible)} species have at least {args.per_species} cached {args.split} photos; '
                  f'cannot select {args.species_count} species.')
            print('No files copied. Keep the original download running, then retry.')
            return
        chosen = sorted(rng.sample(eligible, args.species_count))
        print(f'Selecting {args.species_count} species with {args.per_species} photos each: '
              + ', '.join(species[i]['common'] for i in chosen))
    else:
        chosen = list(range(len(species)))
        shortages = [(species[i]['common'], len(available[i])) for i in chosen
                     if len(available[i]) < args.per_species]
        if shortages and not args.allow_partial:
            print(f'Cannot make {args.per_species} per species from cached split={args.split!r} yet.')
            print('Insufficient:', ', '.join(f'{name}: {n}' for name, n in shortages))
            print('No files copied. Keep the original download running; retry this script after more photos arrive.')
            print('For an immediate software-only smoke test you MAY use --split train,')
            print('but training photos must NOT be used to report generalization accuracy.')
            return

    selections = []
    for i in chosen:
        record = species[i]
        choices = available[i][:]
        rng.shuffle(choices)
        selections.extend((i, record, row, path) for row, path in choices[:args.per_species])
    if not selections:
        print('No matching photos have been downloaded yet. Nothing was copied.')
        return

    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    for i, record, row, path in selections:
        if args.verify_sha:
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != row['sha256']:
                raise ValueError(f'Original image does not match release SHA-256: {path}')
        suffix = Path(row.get('url', '')).suffix.split('?')[0].lower()
        # The download cache stores JPEG original bytes, per experiment/inputs.py.
        if suffix not in ('.jpg', '.jpeg', '.png', '.webp'):
            suffix = '.jpg'
        filename = f'{i:02d}_{record["common"]}_{row["obs"]}{suffix}'
        target = dest / filename
        if target.exists():
            # Avoid silently changing previously selected test images.
            if target.stat().st_size != path.stat().st_size:
                raise ValueError(f'Existing destination differs in size: {target}')
        else:
            shutil.copy2(path, target)
        records.append({
            'filename': filename, 'ground_truth': record['common'],
            'scientific_name': record['species'], 'split': row['split'],
            'observation': row['obs'], 'photo': row['photo'],
            'license': row.get('license', ''), 'author': row.get('author', ''),
            'observation_url': row.get('observation_url', ''),
            'source_url': row.get('url', ''),
        })
    metadata = dest / 'labels.csv'
    with metadata.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f'Copied {len(records)} images ({len(chosen)} selected species; up to {args.per_species}/species) to {dest}')
    print('Ground-truth and attribution metadata:', metadata)
    if args.split != 'test':
        print('WARNING: Selected images are not the frozen test split; do not use these as an independent benchmark.')
    else:
        print('Note: This is V1 held-out test data, not a new independent external dataset.')


if __name__ == '__main__':
    main()
