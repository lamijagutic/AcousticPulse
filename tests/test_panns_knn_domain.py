import unittest
import numpy as np
from acousticpulse.panns_knn import knn_scores
from acousticpulse.panns_knn_domain import domain_knn_scores


class DomainKnnTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.source = rng.normal(size=(20, 8)) + np.array([5, 0, 0, 0, 0, 0, 0, 0])
        self.target = rng.normal(size=(2, 8)) + np.array([0, 5, 0, 0, 0, 0, 0, 0])
        self.held_out = self.target + 0.01

    def test_k1_equals_pooled_knn(self):
        pooled = knn_scores(np.vstack([self.source, self.target]), self.held_out, k=1)
        np.testing.assert_allclose(domain_knn_scores(self.source, self.target, self.held_out, k=1), pooled)

    def test_target_clips_are_not_outvoted_when_k_is_larger(self):
        pooled = knn_scores(np.vstack([self.source, self.target]), self.held_out, k=5)
        domain = domain_knn_scores(self.source, self.target, self.held_out, k=5)
        self.assertTrue((domain < pooled).all())

    def test_no_target_clips_uses_source_only(self):
        no_target = np.empty((0, 8))
        np.testing.assert_allclose(domain_knn_scores(self.source, no_target, self.held_out, k=5),
                                   knn_scores(self.source, self.held_out, k=5))


if __name__ == '__main__': unittest.main()