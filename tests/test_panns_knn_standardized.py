import unittest
import numpy as np
from acousticpulse.panns_knn import knn_scores
from acousticpulse.panns_knn_standardized import standardized_knn_scores


class StandardizedKnnTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.fit = np.column_stack([rng.normal(100, 50, 50), rng.normal(0, 1, 50), rng.normal(5, 2, 50)])
        self.held_out = rng.normal(0, 3, size=(4, 3))

    def test_uses_fit_mean_and_std_per_dimension(self):
        mean, std = self.fit.mean(axis=0), self.fit.std(axis=0)
        expected = knn_scores((self.fit - mean) / std, (self.held_out - mean) / std, k=1)
        np.testing.assert_allclose(standardized_knn_scores(self.fit, self.held_out, k=1), expected)

    def test_held_out_clips_do_not_change_the_scaling(self):
        alone = standardized_knn_scores(self.fit, self.held_out[:1], k=1)
        with_outlier = standardized_knn_scores(self.fit, np.vstack([self.held_out[:1], [1e6, 1e6, 1e6]]), k=1)
        self.assertAlmostEqual(alone[0], with_outlier[0])

    def test_constant_dimensions_do_not_break_scaling(self):
        fit = np.column_stack([np.arange(5.0), np.zeros(5), np.arange(5.0) ** 2])
        self.assertTrue(np.isfinite(standardized_knn_scores(fit, fit + 0.5, k=1)).all())


if __name__ == '__main__': unittest.main()