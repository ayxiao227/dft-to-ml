"""Offline M03b rule, leakage, reproducibility and scoring checks."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.active_learning import selectedml as sml
from src.active_learning.config import hashed
from src.active_learning.features import CandidateFeatures
from src.active_learning.selectedml_models import Result, predict, tanimoto
from src.active_learning.selectedml_report import evaluate, report
from src.active_learning.selectedml_rules import classify
from test_al_models_acquisition import small_config


class Rules(unittest.TestCase):
    def test_all_precedence_paths(self):
        cases = {
            2: ['C', 'CF', 'CO', 'NCCN', 'CSC', 'C1CC1'],
            1: ['C=C', 'C#N', 'C=CC=C', 'COC=O', 'CC(=O)N', 'CC(=O)O',
                '[NH3+]Cc1ccccc1C(=O)[O-]'],
            0: ['CC=O', 'CC(=O)C', 'NC(=O)C=C', 'COC(=O)C#N', 'O=CC=O',
                'n1ccccc1', 'OC(=O)c1ccccc1', 'NCc1ccccc1C(=O)[O-]',
                '[NH3+]Cc1ccccc1C(=O)O'],
        }
        for expected, examples in cases.items():
            for s in examples:
                with self.subTest(smiles=s):
                    self.assertEqual(classify(s)['class_id'], expected)
        self.assertEqual(classify('NC(=O)C'), classify('CC(N)=O'))
        self.assertEqual(classify('C1=CC=CC=C1'), classify('c1ccccc1'))
        for bad in ('', 'C('):
            with self.assertRaises(ValueError):
                classify(bad)

    def test_overlap_and_complements(self):
        self.assertEqual(classify('FC(=N)N'), {'class_id': 1, 'fluorine': True, 'n_rich_unsaturated': True})
        self.assertFalse(classify('NCN')['n_rich_unsaturated'])
        self.assertFalse(classify('C#N')['n_rich_unsaturated'])
        self.assertFalse(classify('C')['fluorine'])


class Models(unittest.TestCase):
    def test_tanimoto_and_centered_solution(self):
        bits = np.array([[1, 1], [0, 0], [0, 1]], dtype=np.uint8)
        np.testing.assert_equal(tanimoto(bits, bits), [[1, 0, .5], [0, 1, 0], [.5, 0, 1]])
        wide = np.ones((2, 400), dtype=np.uint8)
        wide[1, :100] = 0
        self.assertEqual(tanimoto(wide, wide)[0, 1], .75)
        bits = np.array([[1, 0], [0, 1], [1, 0], [1, 1]], dtype=np.uint8)
        ids = tuple('abxy')
        x = CandidateFeatures(ids, ids, ('morgan_0', 'morgan_1'), bits.astype(float), bits, 'fixture')
        classes = dict.fromkeys(ids, 1)
        def solve():
            return predict('krr', x, {'b': 6., 'a': 2.}, ['x', 'y'], classes, {})['krr'].predictions
        # Orthogonal training rows give two diagonal entries of 1 + ridge.
        result = solve()
        self.assertAlmostEqual(result['x'], 4. - 2. / 1.01)
        self.assertAlmostEqual(result['y'], 4.)
        bits[1] = bits[0]
        self.assertAlmostEqual(solve()['x'], 4.)

    def test_no_cross_class_influence_and_minimum_support(self):
        train = dict.fromkeys('abcdefghi', 4.)
        inputs = dict(zip('abcdefghixyz', ['C', 'CC', 'CO', 'CN', 'CF', 'CCC',
                                           'CCF', 'CCO', 'CCN', 'CCl', 'C=C', 'C#N'], strict=True))
        config = small_config()
        features = sml.graphs(inputs, config)
        classes = dict(zip(inputs, [0]*5 + [1]*4 + [0, 1, 2], strict=True))
        for family in ('rf', 'krr'):
            pair = predict(family, features, {**train, 'f': 80.}, list('zyx'), classes, config)
            selected = pair['sml_' + family]
            self.assertEqual(selected.predictions['x'], 4.)
            self.assertEqual(selected.fits[0]['training_ids'], list('abcde'))
            self.assertEqual(set(selected.fallback), {'y', 'z'})
            for i in 'yz':
                self.assertEqual(selected.predictions[i], pair[family].predictions[i])
        for bad in (['x', 'x'], ['a'], ['missing']):
            with self.assertRaises(ValueError):
                predict('krr', features, train, bad, classes, config)

    def test_molecule_weighting_p90_contributions_and_absent_class(self):
        tags = {i: classify('C' if i == 'x' else 'CC=O') for i in 'abcxyz'}
        pair = {'rf': Result({'x': 9., 'y': 0., 'z': 0.}, {}, []),
                'sml_rf': Result({'x': 3., 'y': 0., 'z': 0.}, {}, [])}
        observed = dict.fromkeys('xyz', 0.)
        _, scores, groups = evaluate(0, list('abc'), observed, tags, pair)
        self.assertEqual(scores[0]['mae_ev'], 3.)
        self.assertEqual(scores[0]['macro_mae_ev'], 4.5)
        self.assertAlmostEqual(scores[0]['p90_ev'], 7.2)
        self.assertEqual(scores[1]['delta_ev'], -2.)
        classes = {row['group']: row for row in groups if row['method'] == 'sml_rf'}
        self.assertEqual(classes['class_2']['contribution_ev'], -2.)
        self.assertIsNone(classes['class_1']['mae_ev'])
        del pair['rf'].predictions['y']
        with self.assertRaises(ValueError):
            evaluate(0, list('abc'), observed, tags, pair)


class Boundary(unittest.TestCase):
    def setUp(self):
        self.config = small_config()
        self.inputs = dict(zip('abcdefxyz', ['C', 'CC', 'CO', 'CN', 'CF', 'CCC', 'CCO', 'C=C', 'CC=O'], strict=True))
        self.ids = {'orders': [list('abcdef'), list('fedcba'), list('cafebd')], 'validation': list('xyz')}
        self.tags = {i: classify(s) for i, s in self.inputs.items()}
        self.labels = {i: float(k) for k, i in enumerate(self.inputs)}

    def test_input_order_and_validation_perturbation(self):
        def compare(inputs, labels):
            features = sml.graphs(inputs, self.config)
            with patch.object(sml, 'BUDGETS', (5, 6)):
                return sml.compare(self.ids, self.tags, features, labels, self.config)
        rows, scores, groups, fits = compare(self.inputs, self.labels)
        changed, _, _, new_fits = compare(dict(reversed(self.inputs.items())), {**self.labels, 'x': 1000.})
        self.assertEqual(fits, new_fits)
        self.assertEqual([r['prediction_ev'] for r in rows], [r['prediction_ev'] for r in changed])
        self.assertNotEqual(rows[0]['absolute_error_ev'], changed[0]['absolute_error_ev'])
        self.assertIn('Mean change', report(scores, groups, 1., 1024))
        for invalid in ({**self.labels, 'f': np.nan}, {**self.labels, 'y': -1.}, {'z': 1.}):
            with self.assertRaises(ValueError):
                compare(self.inputs, invalid)

    def test_missing_and_misaligned_features(self):
        x = sml.graphs(self.inputs, self.config)
        for invalid in (replace(x, smiles=x.smiles[::-1]), replace(x, ids=x.ids[::-1]), None):
            result = (invalid, [], [] if invalid else ['missing'])
            with patch.object(sml, 'featurize', return_value=result), self.assertRaises(ValueError):
                sml.graphs(self.inputs, self.config)
        x.x[0, 0] = np.nan
        with patch.object(sml, 'featurize', return_value=(x, [], [])), self.assertRaises(ValueError):
            sml.graphs(self.inputs, self.config)

    def test_replay_nested_orders_and_archive_restriction(self):
        pool = [f'id_{k}' for k in range(5137)]
        orders = [pool] + [np.random.default_rng(seed).permutation(sorted(pool)).tolist()
                           for seed in (1748690874, 2063802534)]
        selected = set().union(*(o[:1200] for o in orders))
        # Keep the production union size while replacing the IDs with synthetic ones.
        val = [f'val_{k}' for k in range(3657 - len(selected))]
        m03 = sml.Membership(pool, val, {}, {})
        rows = [{'source_record_id': i, 'input_smiles': i} for i in pool + val]
        union = sorted(selected.union(val))
        with self.assertRaises(ValueError):
            sml.plan(m03, rows + [rows[0]])
        with self.assertRaises(ValueError):
            sml.plan(m03, rows)
        with patch.object(sml, 'UNION_SHA256', hashed(union)):
            ids, inputs = sml.plan(m03, rows)
            self.assertEqual(inputs, {i: i for i in union})
            self.assertEqual(ids['orders'], orders)
            self.assertEqual(sml.plan(m03, rows[::-1]), (ids, inputs))
            for k, order in enumerate(orders):
                for b in (200, 600, 1200):
                    self.assertEqual(ids['prefix_sha256'][k][str(b)], hashed(order[:b]))

    def test_archive_only_after_freeze_and_no_partial_reuse(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            demo, pilot, raw, out = [root / name for name in ('demo', 'pilot', 'raw', 'output')]
            path = pilot / 'decision/partitions.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({'rows': []}))
            def interrupt(archive, inputs):
                self.assertEqual(inputs, self.inputs)
                self.assertEqual(json.loads((out / 'ids.json').read_bytes()), self.ids)
                self.assertTrue((out / 'classes.json').is_file())
                self.assertTrue((out / 'features.json').is_file())
                raise RuntimeError('interrupted')
            with (patch.object(sml, 'resolve_config', return_value=self.config),
                  patch.object(sml, 'verified_membership'),
                  patch.object(sml, 'M02_PARTITION_SHA256', sha256(path.read_bytes()).hexdigest()),
                  patch.object(sml, 'plan', return_value=(self.ids, self.inputs)),
                  patch.object(sml, 'requested_labels', side_effect=interrupt) as reader):
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    sml.run(demo, pilot, raw, out)
                self.assertFalse((out / 'manifest.json').exists())
                with self.assertRaisesRegex(ValueError, 'existing runs'):
                    sml.run(demo, pilot, raw, out)
                self.assertEqual(reader.call_count, 1)
                path.write_text('{}')
                with self.assertRaisesRegex(ValueError, 'partition changed'):
                    sml.run(demo, pilot, raw, root / 'another')
                self.assertEqual(reader.call_count, 1)
