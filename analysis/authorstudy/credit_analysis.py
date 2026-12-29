"""Group 14: descriptive comparisons by photographic credit, using saved predictions only.

Example: python credit_analysis.py ../ML_BIRD ./results
Outputs contain aggregate statistics only. Requires Python 3.11 and NumPy.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import numpy as np


def read_gz(filename):
    with gzip.open(filename, 'rt', encoding='utf8') as handle:
        return json.load(handle)


def data(repo):
    v = repo / 'v2'
    rows = read_gz(v / 'frozen/manifest.json.gz')
    source = read_gz(v / 'frozen/sources.json.gz')
    assert all(row['index'] == i and source[i]['photo'] == row['photo']
               for i, row in enumerate(rows))
    authors = np.array([s['author'] for s in source[:len(rows)]])
    splits = np.array([row['split'] for row in rows])
    with np.load(v / 'results/main/predictions.npz', allow_pickle=False) as main:
        idx, labels, raw = main['index'], main['labels'], main['prediction']
        names = main['models'].tolist()
        seeds = main['seeds']
        assert main['methods'].tolist() == ['ERM', 'GroupDRO', 'DFR']
        assert main['views'][:3].tolist() == ['original', 'same', 'cross']
    with np.load(v / 'results/mixed_control/control_predictions.npz', allow_pickle=False) as fixed:
        for k, vals in zip(['index','labels','seeds','models'], [idx,labels,seeds,names]):
            assert np.array_equal(fixed[k], vals)
        assert fixed['views'].tolist() == ['original','same','cross']
        fixed_pred = fixed['prediction']
    assert np.array_equal(idx, np.flatnonzero(splits == 'test'))
    assert np.array_equal(labels, [rows[t]['y'] for t in idx])
    assert raw.shape[:3] == (2,3,3) and len(idx) == 2802
    credits = authors[idx]
    frequency = Counter(authors[splits == 'train'])
    freq = np.array([frequency[k] for k in credits])
    unseen = freq == 0
    assert np.array_equal(unseen, ~np.isin(credits, authors[splits != 'test']))
    assert unseen.sum() == 559 and len(set(credits[unseen])) == 240
    assert len(set(credits)) == 341
    methods = ('ERM', 'MixedERM', 'GroupDRO', 'DFR')
    pred = np.stack([raw[:,0,:,:3], fixed_pred, raw[:,1,:,:3], raw[:,2,:,:3]], axis=1)
    correct = pred == labels
    pair_ok = (correct[:,:,:,1] & correct[:,:,:,2])[:,:,:,None]
    flip = (pred[:,:,:,1] != pred[:,:,:,2])[:,:,:,None]
    # Average over three seeds first, so units of analysis remain test photos.
    scores = 100 * np.concatenate((correct, pair_ok, flip), axis=3).mean(axis=2)
    return labels, credits, freq, scores, names, methods

METRICS = ['original', 'same', 'cross', 'both', 'flip']


def write_csv(out, filename, records):
    with (out / filename).open('w', encoding='utf8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def run(repo, out):
    labels, credits, freq, scores, models, methods = data(repo)
    top_two = [name for name, _ in Counter(credits).most_common(2)]
    high = np.isin(credits, top_two)
    assert np.array_equal(high, freq >= 100) and high.sum() == 1147
    groups = {
        'unseen_0': freq == 0, 'seen_1_9': (freq > 0) & (freq < 10),
        'seen_10_99': (freq >= 10) & (freq < 100), 'seen_100_plus': high,
        'seen_all': freq > 0, 'seen_without_top_two': (freq > 0) & ~high,
        'all_without_top_two': ~high, 'all': freq >= 0,
    }
    assert np.all(np.stack(list(groups.values())[:4]).sum(axis=0) == 1)
    counts = {key: np.bincount(labels[mask], minlength=20) for key, mask in groups.items()}
    assert np.array_equal(np.unique(labels), np.arange(20))
    # This snapshot has all 20 species in all four bins. Refuse silent changes in support.
    assert min(x.min() for x in counts.values()) == 5
    assert list(x.sum() for x in list(counts.values())[:4]) == [559,438,658,1147]
    by_species = [dict(species_index=i, **{k: n[i] for k,n in counts.items()}) for i in range(20)]
    summary, differences, estimates = [], [], {}
    for key, mask in groups.items():
        per_species = np.stack([scores[...,mask & (labels == j)].mean(axis=-1) for j in range(20)])
        for weighting, avg in [('species', per_species.mean(axis=0)),
                               ('photo', scores[...,mask].mean(axis=-1))]:
            # Independent calculation using inverse species frequencies or equal photo weights.
            weights = (1. / counts[key][labels[mask]] if weighting == 'species'
                       else np.ones(mask.sum()))
            direct = np.average(scores[...,mask], axis=-1, weights=weights)
            np.testing.assert_allclose(avg, direct, atol=1e-10, rtol=0)
            estimates[(key,weighting)] = avg
            for i,model in enumerate(models):
                for j,method in enumerate(methods):
                    record = dict(credit_group=key, weighting=weighting,
                                  species=20, credits=len(set(credits[mask])),
                                  photos=int(mask.sum()), min_n_per_species=int(counts[key].min()),
                                  model=model, method=method)
                    record.update({k: f'{v:.6f}' for k,v in zip(METRICS,avg[i,j])})
                    summary.append(record)
    for key in ('seen_all','seen_without_top_two'):
        delta = estimates[('unseen_0','species')] - estimates[(key,'species')]
        for i, model in enumerate(models):
            for j, method in enumerate(methods):
                record = dict(difference='unseen_minus_'+key, model=model, method=method)
                record.update({k+'_pp':f'{v:.6f}' for k,v in zip(METRICS,delta[i,j])})
                differences.append(record)
    # Anchor the saved split and weighting to the headline metrics in the archived report.
    np.testing.assert_allclose(estimates[('all','photo')][:,0,:3],
                               [[85.33,77.94,63.73],[85.75,72.98,60.05]], atol=.005,rtol=0)
    np.testing.assert_allclose(estimates[('unseen_0','photo')][:,2,2]
                               - estimates[('unseen_0','photo')][:,0,2],
                               [11.99,12.64], atol=.005,rtol=0)
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out, 'credit_metrics.csv', summary)
    write_csv(out, 'credit_differences.csv', differences)
    write_csv(out, 'credit_support.csv', by_species)
    print('Verified species cells, photo and species weights, and published headline accuracies.')
    for x in summary:
        if x['weighting']=='species' and x['method']=='ERM':
            print(x['credit_group'], x['model'], x['credits'], x['photos'], x['original'],x['cross'])
    for x in differences:
        if x['method']=='ERM':
            print(x['model'], x['difference'], 'Original/Cross pp:', x['original_pp'],x['cross_pp'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check group accuracy by photographer credit.')
    parser.add_argument('repository', type=Path, help='Path to ML_BIRD repository root')
    parser.add_argument('output', type=Path, help='Directory for aggregate CSV files')
    args = parser.parse_args()
    run(args.repository, args.output)
