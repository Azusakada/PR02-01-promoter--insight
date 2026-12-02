import unittest

import numpy as np

from experiments.scripts.attribution_controls import matched_windows, top_mass
from experiments.scripts.benchmark_controls import block_resamples


class RobustnessControlsTest(unittest.TestCase):
    def test_flat_scores_do_not_prefer_early_positions(self):
        np.testing.assert_allclose(top_mass(np.zeros(7), 2), np.full(7, 1/7))

    def test_tie_at_top_k_boundary_shares_only_remaining_rank(self):
        actual = top_mass(np.array([-4., 3., -3., 1.]), 2)
        np.testing.assert_allclose(actual, [.5, .25, .25, 0.])

    def test_window_matching_uses_all_best_disjoint_windows(self):
        starts, distance = matched_windows('ACTACGCA', 3, 5)
        self.assertEqual(distance, 0)
        self.assertEqual(starts.tolist(), [0, 6])

    def test_window_matching_nearest_when_composition_is_unique(self):
        starts, distance = matched_windows('AAAC', 2, 4)
        self.assertEqual(starts.tolist(), [0])
        self.assertEqual(distance, 2)

    def test_block_resampling_keeps_each_duplicate_group_together(self):
        groups = np.array(['a','a','b','c','c','c'])
        protocol = dict(bootstrap_seed=11, bootstrap_repeats=8)
        for indices in block_resamples(groups, protocol):
            counts = np.bincount(indices, minlength=len(groups))
            self.assertEqual(counts[0], counts[1])
            self.assertEqual(counts[3], counts[4])
            self.assertEqual(counts[4], counts[5])
            self.assertEqual(counts[0]+counts[2]+counts[3], 3)
