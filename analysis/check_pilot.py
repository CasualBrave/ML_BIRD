"""Compare the 24 newly encoded pilot views with the archived test predictions."""
from pathlib import Path
import argparse

import numpy as np


def check(root, features):
    v2 = root / 'v2'
    with np.load(features, allow_pickle=False) as source:
        pilot = dict(source)
    positions = pilot['positions']
    np.testing.assert_array_equal(positions, [0, 175, 511, 877, 1248, 1688, 2183, 2801])
    with np.load(v2 / 'frozen/heads.npz', allow_pickle=False) as source:
        h = dict(source)
    with np.load(v2 / 'results/main/predictions.npz', allow_pickle=False) as main, \
         np.load(v2 / 'results/mixed_control/control_predictions.npz', allow_pickle=False) as mixed:
        for z in (main, mixed):
            np.testing.assert_array_equal(z['index'][positions], pilot['index'])
            np.testing.assert_array_equal(z['models'], h['models'])
            np.testing.assert_array_equal(z['seeds'], h['seeds'])
            np.testing.assert_array_equal(z['views'][:3], ['original', 'same', 'cross'])
        count = 0
        for i, name in enumerate(h['models']):
            features = pilot[str(name)].astype('f')
            with np.load(v2 / 'frozen' / f'test_{name}.npz', allow_pickle=False) as test:
                baseline = test['x'][:, positions].transpose(1, 0, 2).astype('f')
                np.testing.assert_array_equal(test['index'][positions], pilot['index'])
            cosine = (features * baseline).sum(-1) / (
                np.linalg.norm(features, axis=-1) * np.linalg.norm(baseline, axis=-1))
            if not np.all(cosine > 0.9999):
                raise ValueError(f'{name}: pilot and baseline vectors differ')
            z = (features - h[name + '_mean']) / h[name + '_std']
            logits = z @ h[name + '_weight'].reshape(-1, z.shape[-1]).T + h[name + '_bias'].reshape(-1)
            # [photo, view, method, seed, class] -> [method, seed, view, photo]
            pred = logits.reshape(8, 3, 4, 3, 20).argmax(-1).transpose(2, 3, 1, 0)
            for j, method in enumerate(h['methods']):
                if method == 'MixedERM':
                    ref = mixed['prediction'][i]
                else:
                    ref = main['prediction'][i, list(main['methods']).index(method), :, :3]
                np.testing.assert_array_equal(pred[j], ref[:, :, positions])
            count += pred.size
            print(name, pred.size, 'decisions matched. Minimum cosine', float(cosine.min()))
        if count != 576:
            raise ValueError(f'Unexpected number of pilot decisions: {count}')
        print('All 576 pilot decisions agree.')


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, default=root / 'results/review/pilot_features.npz')
    check(root, parser.parse_args().features)
