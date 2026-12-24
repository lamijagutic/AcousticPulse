import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from error_analysis import condition, decisions, error_rates, persistent_errors  # noqa: E402


def row(role, label, score, name='section_00_target_test_normal_0001_n_X.wav'):
    return dict(path=f'fan/test/{name}', machine='fan', section=0, domain='target', role=role, label=label, score=score)


class ErrorAnalysisTest(unittest.TestCase):
    def test_condition_is_read_from_the_filename(self):
        self.assertEqual(condition('bearing/test/section_00_source_test_anomaly_0001_pro_A_vel_16_loc_A.wav', 'bearing'), 'vel_16')
        self.assertEqual(condition('fan/test/section_00_target_test_normal_0001_n_X.wav', 'fan'), 'n_X')
        self.assertEqual(condition('gearbox/test/section_00_target_test_normal_0001_noAttribute.wav', 'gearbox'), 'all')
        with self.assertRaises(ValueError):
            condition('fan/test/clip.wav', 'fan')

    def test_rates_and_persistent_errors(self):
        calibration = [row('calibration', 'normal', s) for s in (0.0, 1.0)]  # threshold 0.95
        a, b, c = (f'section_00_target_test_x_000{i}_n_X.wav' for i in (1, 2, 3))
        runs = []
        for seed, score_b in ((11, 2.0), (22, 0.5)):
            scores = pd.DataFrame(calibration + [row('test', 'normal', 2.0, a), row('test', 'normal', score_b, b),
                                                 row('test', 'anomaly', 0.5, c)])
            runs.append(decisions(scores).assign(method='MFCC/IF', seed=seed, target=10))
        test = pd.concat(runs)
        rates = error_rates(test).iloc[0]
        self.assertEqual((rates['fpr'], rates['recall'], rates['n_normal']), (0.75, 0.0, 2))
        self.assertAlmostEqual(rates['auc'], 0.125)  # mean of 0 (seed 11) and 0.25 (seed 22, one tie)
        errors = persistent_errors(test, 10)
        self.assertEqual(sorted(errors['error']), ['false alarm', 'missed anomaly'])
        self.assertFalse(errors['path'].str.contains(b).any())


if __name__ == '__main__':
    unittest.main()
