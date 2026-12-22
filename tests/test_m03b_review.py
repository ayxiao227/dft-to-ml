"""Independent checks for QM9 class precedence and cross-class contamination."""
import unittest

import numpy as np

from src.active_learning.features import CandidateFeatures
from src.active_learning.selectedml_models import predict
from src.active_learning.selectedml_report import evaluate
from src.active_learning.selectedml_rules import classify


class SelectedMLReview(unittest.TestCase):
    def test_distant_charges_override_aromaticity_only_together(self):
        # The upstream exception requires both motifs anywhere in the graph.
        # It does not require the charged nitrogen to be on the alpha carbon.
        cases = {
            '[NH3+]Cc1ccc(C(=O)[O-])cc1': 1,
            '[NH3+]Cc1ccc(C(=O)O)cc1': 0,
            'NCc1ccc(C(=O)[O-])cc1': 0,
            '[NH3+]Cc1ccccc1': 0,
            'CC(=O)[O-]': 1,  # Single unsaturation, O attached to carbonyl.
            'CC(=O)NCC#N': 0,  # Nitrile disqualifies the amide exception.
        }
        for smiles, expected in cases.items():
            with self.subTest(smiles=smiles):
                self.assertEqual(classify(smiles)['class_id'], expected)

    def test_nitrogen_diagnostic_includes_triples_and_aromatics(self):
        self.assertTrue(classify('N#CC#N')['n_rich_unsaturated'])
        self.assertTrue(classify('Nc1cccnc1')['n_rich_unsaturated'])
        self.assertFalse(classify('NCCN')['n_rich_unsaturated'])
        self.assertFalse(classify('CC#N')['n_rich_unsaturated'])

    def test_specialist_ignores_other_labels_while_fallback_tracks_global(self):
        # Identical fingerprints remove the feature signal. Only the class
        # populations and training labels distinguish the fitted predictions.
        train = list('abcdefghi')
        valid = list('xyz')
        ids = tuple(reversed(train + valid))
        bits = np.ones((len(ids), 1), dtype=np.uint8)
        features = CandidateFeatures(ids, ('C',) * len(ids), ('morgan_0',),
                                     bits.astype(float), bits, 'fixture')
        classes = dict(zip(train + valid, [0]*5 + [1]*4 + [0, 1, 2], strict=True))
        tags = {i: dict(class_id=c, fluorine=False, n_rich_unsaturated=False)
                for i, c in classes.items()}
        config = {'models': {'downstream_trees': 3, 'max_depth': 2,
                             'min_samples_leaf': 2, 'max_features': 1.},
                  'resources': {'threads': 1}}
        for family in ('rf', 'krr'):
            for other_gap in (2., 11.):
                with self.subTest(family=family, other_gap=other_gap):
                    targets = {i: 5. if classes[i] == 0 else other_gap for i in train}
                    pair = predict(family, features, targets, valid, classes, config)
                    routed = pair['sml_' + family]
                    self.assertAlmostEqual(routed.predictions['x'], 5.)
                    self.assertEqual(set(routed.fallback), {'y', 'z'})
                    for i in 'yz':
                        self.assertAlmostEqual(routed.predictions[i], (25 + 4 * other_gap) / 9)
                        self.assertEqual(routed.predictions[i], pair[family].predictions[i])
                    _, _, rows = evaluate(0, train, dict.fromkeys(valid, 5.), tags, pair)
                    counts = {r['group']: (r['training_n'], r['fit_n'], r['fallback_n'])
                              for r in rows if r['method'] == 'sml_' + family}
                    self.assertEqual(counts['class_0'], (5, 5, 0))
                    self.assertEqual(counts['class_1'], (4, 9, 1))
                    self.assertEqual(counts['class_2'], (0, 9, 1))
