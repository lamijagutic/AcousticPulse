import unittest
import hashlib
import tempfile
from pathlib import Path
from acousticpulse.protocol import manifest, partitions, verify_recordings

class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(path=f'{d}/{i}', machine='fan', section='00', domain=d, split=s, label='normal', sha256=str(i))
                     for d, s, n in [('source','train',20), ('target','train',10), ('source','test',2)] for i in range(n)]
    def test_nested_and_disjoint(self):
        results = [partitions(self.rows, 11, n) for n in (0, 1, 5, 10)]
        selected = [{r['path'] for r in x if r['role'] == 'fit' and r['domain'] == 'target'} for x in results]
        self.assertEqual([len(x) for x in selected], [0, 1, 5, 10])
        self.assertTrue(all(a <= b for a, b in zip(selected, selected[1:])))
        self.assertEqual([r['path'] for r in results[0] if r['role'] == 'calibration'], [r['path'] for r in results[-1] if r['role'] == 'calibration'])
        self.assertTrue(all(r['role'] == 'test' for r in results[-1] if r['split'] == 'test'))
    def test_insufficient_target_fails(self):
        with self.assertRaises(ValueError): partitions(self.rows[:25] + self.rows[-2:], 11, 10)

    def test_empty_machine_directory_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('fan', 'bearing', 'gearbox'):
                (root / name / 'train').mkdir(parents=True)
            (root / 'fan' / 'train' / 'section_00_source_train_normal_0001_.wav').write_bytes(b'fan')
            with self.assertRaisesRegex(ValueError, 'No WAV recordings found for bearing'):
                manifest(root)

    def test_changed_recording_fails_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'recording.wav'
            path.write_bytes(b'original')
            rows = [{'path': path.name, 'sha256': hashlib.sha256(b'original').hexdigest()}]
            verify_recordings(tmp, rows)
            path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Recording hash mismatch'):
                verify_recordings(tmp, rows)

if __name__ == '__main__': unittest.main()
