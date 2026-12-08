import unittest
import numpy as np
from acousticpulse.panns_knn_frames import max_frame_scores


class FrameKnnTest(unittest.TestCase):
    def setUp(self):
        self.normal = np.array([[1.0, 0.0], [0.9, 0.1], [1.0, 0.05]])
        self.fit = [self.normal, self.normal + 0.01]

    def test_one_unusual_frame_raises_the_clip_score(self):
        usual = self.normal.copy()
        one_odd = self.normal.copy()
        one_odd[1] = [0.0, 1.0]
        scores = max_frame_scores(self.fit, [usual, one_odd])
        self.assertAlmostEqual(scores[0], 0.0, places=3)
        self.assertGreater(scores[1], 0.5)

    def test_clips_with_different_frame_counts_keep_their_own_scores(self):
        odd = np.array([[0.0, 1.0]])
        scores = max_frame_scores(self.fit, [odd, self.normal[:2], odd])
        self.assertEqual(len(scores), 3)
        self.assertAlmostEqual(scores[0], scores[2])
        self.assertLess(scores[1], scores[0])


if __name__ == '__main__': unittest.main()