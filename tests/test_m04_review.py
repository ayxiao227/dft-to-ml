"""Independent adversarial tests for the input-only acquisition study lock."""
import unittest

import numpy as np

from src.active_learning.acquisition_study import overlap
from src.active_learning.partitioning import paired_starts


class AcquisitionStudyReview(unittest.TestCase):
    def test_topology_overlap_need_not_be_id_overlap(self):
        # Starts can have different molecules in the same chemical group.
        groups = {'a': 'ring', 'b': 'ring', 'c': 'chain', 'd': 'chain'}
        starts = {42: ['a', 'c'], 43: ['b', 'd'], 44: ['a', 'b']}
        pairs = {tuple(r['seeds']): (r['molecule_count'], r['group_count'])
                 for r in overlap(starts, groups)}
        self.assertEqual(pairs, {(42, 43): (0, 2), (42, 44): (1, 1), (43, 44): (1, 1)})

    def test_boundary_pool_and_independent_sorted_draws(self):
        # Five groups of three. Holding one group out leaves twelve candidates.
        # Two initial IDs and two batches of three leave exactly four for round 3.
        groups = {f'id{i}': f'g{i % 5}' for i in reversed(range(15))}
        budget = {'initial': 2, 'batch': 3, 'rounds': 3}
        seeds = [44, 42, 43]
        train, valid, starts = paired_starts(groups, 2001, .2, seeds, budget, 4)
        held = np.random.RandomState(2001).permutation(5)[0]
        self.assertEqual(valid, sorted(i for i, g in groups.items() if g == f'g{held}'))
        self.assertEqual(train, sorted(set(groups) - set(valid)))
        for seed, start in zip(seeds, starts, strict=True):
            expected = np.random.default_rng(seed).choice(train, 2, replace=False).tolist()
            self.assertEqual(start, expected)
        with self.assertRaises(ValueError):
            paired_starts(groups, 2001, .2, seeds, budget, 5)
