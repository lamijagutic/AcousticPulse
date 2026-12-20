import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from acousticpulse.demo import identify, threshold


class DemoTest(unittest.TestCase):
    def test_identify_reads_machine_from_path_and_section_from_name(self):
        wav = Path('data/fan/test/section_00_target_test_normal_0001_n_X.wav')
        self.assertEqual(identify(wav, None, None), ('fan', '00'))
        self.assertEqual(identify(wav, 'bearing', '01'), ('bearing', '01'))

    def test_identify_rejects_unknown_filename(self):
        with self.assertRaises(ValueError):
            identify(Path('data/fan/test/clip.wav'), None, None)

    def test_threshold_matches_evaluator_quantile_on_calibration_rows_only(self):
        rows = [dict(machine='fan', section='00', role='calibration', score=s) for s in (0.1, 0.2, 0.3, 0.4)]
        rows += [dict(machine='fan', section='00', role='test', score=9.0),
                 dict(machine='gearbox', section='00', role='calibration', score=5.0)]
        with tempfile.TemporaryDirectory() as tmp:
            with (Path(tmp) / 'scores.csv').open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)
            self.assertAlmostEqual(threshold(Path(tmp), 'fan', '00'), np.quantile([0.1, 0.2, 0.3, 0.4], 0.95))
            with self.assertRaises(ValueError):
                threshold(Path(tmp), 'bearing', '00')


if __name__ == '__main__':
    unittest.main()
