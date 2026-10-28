"""Head overlays stay aligned with timestamps, overlap averaging and bag selection."""

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from posture_estimator.preview import MultiPreviewCollector


class HeadPreviewTests(unittest.TestCase):
    def test_overlap_bound_and_multiple_bags(self):
        dataset = SimpleNamespace(
            paths=[Path('/a/0.npz'), Path('/a/1.npz'), Path('/b/0.npz')],
            read_window=lambda index: {'metadata': {'source_bag': 'a' if index < 2 else 'b'}},
        )
        collector = MultiPreviewCollector(dataset, max_frames=2)
        pose = np.zeros((3, 2, 2, 3))
        heads = {'balance_probabilities': np.array([[.8, .1, .1], [.2, .6, .2], [.1, .1, .8]]),
                 'energy': np.array([20., 80., 95.])}
        collector.update([0, 1, 2], pose, pose, np.array([[10, 20], [20, 30], [10, 20]]), heads)
        first, second = collector.clips.values()
        np.testing.assert_allclose(first.head_arrays()['energy'], [20, 50])
        np.testing.assert_allclose(first.head_arrays()['balance_probabilities'], [[.8, .1, .1], [.5, .35, .15]])
        np.testing.assert_allclose(second.head_arrays()['energy'], [95, 95])
        self.assertEqual(len(first.arrays()[0]), len(first.head_arrays()['energy']))
        np.testing.assert_array_equal(heads['energy'], [20, 80, 95])


if __name__ == '__main__':
    unittest.main()
