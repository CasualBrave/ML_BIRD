"""Verify CSV summary and ERM comparisons on small deterministic fixtures."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_existing import summarize, deltas, METHODS, MODELS, METRICS


class TestExisting(unittest.TestCase):
    def test_three_seed_summary_and_differences(self):
        rows = []
        for model in MODELS:
            for method in METHODS:
                for k, seed in enumerate((20261201, 20261202, 20261203)):
                    values = {name: '0.4' for name in METRICS}
                    values['cross'] = str(.5 + .01 * k + (.1 if method == 'GroupDRO' else 0))
                    values['same'] = str(.65 + .01 * k)
                    values['same_minus_cross'] = str(float(values['same'])-float(values['cross']))
                    rows.append(dict(model=model, method=method, seed=str(seed), n='7557', **values))
        result = summarize(rows)
        self.assertEqual(len(result), len(MODELS) * len(METHODS))
        group = next(r for r in result if r['model']=='resnet50' and r['method']=='GroupDRO')
        self.assertEqual(group['seeds'], 3)
        self.assertAlmostEqual(group['cross_pct'], 61.)
        diff = next(r for r in deltas(result) if r['model']=='resnet50' and r['method']=='GroupDRO')
        self.assertAlmostEqual(diff['delta_cross_pp'], 10.)


if __name__ == '__main__':
    unittest.main()
