"""Independently challenge the first paired batch before any new delivery."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.active_learning import acquisition, study_pilot
from src.active_learning.features import CandidateFeatures


class DecisionIntegrity(unittest.TestCase):
    def setUp(self):
        # One-hot fingerprints tie exactly. MaxMin must take the lexical first ID.
        bits = np.eye(8, dtype=np.uint8)
        ids = tuple('abcdefgh')
        self.features = CandidateFeatures(ids, ('C',) * len(ids),
                                          tuple(f'morgan_{i}' for i in range(8)),
                                          bits.astype(np.float32), bits, 'fixture')
        self.config = {'repeat_seeds': [42], 'budgets': {'batch': 2},
                       'acquisition': {'candidate_cap': None, 'shortlist_cap': 4, 'chunk_size': 2}}
        self.scores = study_pilot.ranked(list('cdefgh'), [2.] * 6, [1.] * 6, self.config)

    def test_unchanged_tied_decisions(self):
        with TemporaryDirectory() as out:
            path = Path(out)
            result, _ = study_pilot.decisions(path, 'common', self.scores, ['a', 'b'],
                                              self.features, self.config)
            self.assertEqual(result['D'], ['c', 'd'])
            self.assertEqual(result['B'], ['c', 'd'])
            rows = study_pilot.read(path / 'decisions/record.json')['batches']['D']['picks']
            self.assertEqual([r['selection_order'] for r in rows], [0, 1])
            self.assertEqual([r['diversity_rank'] for r in rows], [1, 2])

    def test_changed_rule_despite_eligible_unique_ids(self):
        # Keep eligibility, uncertainty ranks, evidence and batch size intact.
        # Reversing the picks still violates fixed random draws or MaxMin ties.
        original = acquisition.select
        for arm in 'ACD':
            with self.subTest(arm=arm), TemporaryDirectory() as out:
                def modified(strategy, *args, **kwargs):
                    rows, evidence = original(strategy, *args, **kwargs)
                    if strategy == study_pilot.pilot.ARMS[arm]:
                        rows.reverse()
                        for n, row in enumerate(rows, 1):
                            row['selection_order'] = n - 1
                            if arm == 'D':
                                row['diversity_rank'] = n
                    return rows, evidence

                error = 'greedy' if arm == 'D' else 'seeded draw'
                with patch.object(acquisition, 'select', modified), self.assertRaisesRegex(ValueError, error):
                    study_pilot.decisions(Path(out), 'common', self.scores, ['a', 'b'],
                                          self.features, self.config)
                self.assertFalse((Path(out) / 'decisions').exists())
