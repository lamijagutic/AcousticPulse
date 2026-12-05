import unittest
import numpy as np
from acousticpulse.evaluate import evaluate
from acousticpulse.panns_knn import knn_scores, score_partition


class KnnTest(unittest.TestCase):
    def test_clip_matching_a_fit_clip_scores_zero(self):
        fit = np.array([[1.0, 0.0], [0.0, 1.0]])
        scores = knn_scores(fit, np.array([[2.0, 0.0], [1.0, 1.0]]), k=1)
        self.assertAlmostEqual(scores[0], 0.0)
        self.assertGreater(scores[1], 0.0)

    def test_k_larger_than_fit_uses_all_fit_clips(self):
        self.assertEqual(knn_scores(np.eye(2), np.eye(2), k=5).shape, (2,))

    def test_scores_only_held_out_clips_in_evaluator_format(self):
        rng = np.random.default_rng(0)
        rows, vectors = [], {}
        for i in range(40):
            role = 'fit' if i < 20 else 'calibration' if i < 24 else 'test'
            label = 'anomaly' if role == 'test' and i % 2 else 'normal'
            domain = 'target' if role == 'test' and i % 4 > 1 else 'source'
            path = f'fan/{"test" if role == "test" else "train"}/c{i}.wav'
            rows.append(dict(path=path, machine='fan', section='00', domain=domain, label=label, role=role))
            vectors[path] = rng.normal(size=8) + (5 if label == 'anomaly' else 0)
        rows.append(dict(path='fan/train/skip.wav', machine='fan', section='00', domain='target', label='normal', role='excluded'))
        scores = score_partition(rows, vectors, k=1)
        self.assertEqual(len(scores), 20)
        self.assertEqual({m['domain'] for m in evaluate(scores)}, {'source', 'target', 'pooled'})


if __name__ == '__main__': unittest.main()