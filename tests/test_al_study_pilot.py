"""Synthetic checks of the irreversible M04 acquisition boundaries."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.active_learning import study_pilot as sp
from src.active_learning.config import load, seed_for


class Pilot(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cfg = load(sp.study.CONFIG)
        self.cfg['models'].update(members=3, trees=3, downstream_trees=3)
        self.cfg['acquisition'].update(chunk_size=3, shortlist_cap=6)
        self.cfg['representation']['bits'] = 64
        self.cfg['budgets'].update(initial=5, batch=2)
        self.graphs = dict(zip('abcdefghijklmnop', ['C', 'CC', 'CCC', 'CCO', 'CCN', 'CCF', 'C=C', 'C#N',
                                                     'CO', 'C=O', 'CN', 'C1CC1', 'C1CCC1', 'O', 'N', 'CF']))
        self.initial = list('edfbc')

    def run_at(self, name):
        root = self.root / name
        with sp.pilot._writer(root):
            return sp.execute(root, self.cfg, self.graphs, self.initial)

    def labels(self, archive, graphs):
        self.assertEqual(graphs, {i: self.graphs[i] for i in graphs})
        return {i: float(ord(i) - 96) for i in graphs}

    def test_barrier_recovery_and_noop(self):
        original = sp.pilot._publish
        with patch.object(sp.pilot, 'requested_labels', self.labels):
            self.run_at('clean')
        for stage in ('decisions', 'delivery', 'B'):
            with self.subTest(stage=stage):
                root = self.root / stage
                reads = []

                def deliver(archive, graphs):
                    if not reads:
                        self.assertTrue((root / 'features/manifest.json').exists())
                        self.assertEqual(set(graphs), set(self.initial))
                    else:
                        self.assertTrue((root / 'decisions/manifest.json').exists())
                        batches = sp.read(root / 'decisions/record.json')['batches']
                        self.assertEqual(set(batches), set('ABCD'))
                        self.assertEqual(set(graphs), {p['source_record_id'] for b in batches.values()
                                                       for p in b['picks']})
                    reads.append(list(graphs))
                    return self.labels(archive, graphs)

                def interrupt(path, *args, **kwargs):
                    digest = original(path, *args, **kwargs)
                    if path.name == stage:
                        raise RuntimeError('simulated interruption')
                    return digest

                with (patch.object(sp.pilot, 'requested_labels', deliver),
                      patch.object(sp.models, 'fit', wraps=sp.models.fit) as fit,
                      patch.object(sp.models, 'predict', wraps=sp.models.predict) as predict,
                      patch.object(sp.acquisition, 'select', wraps=sp.acquisition.select) as select):
                    with patch.object(sp.pilot, '_publish', interrupt), self.assertRaisesRegex(RuntimeError, 'simulated'):
                        self.run_at(stage)
                    self.assertEqual(len(reads), 1 if stage == 'decisions' else 2)
                    outcome = self.run_at(stage)
                    self.assertFalse(outcome['reused'])
                    self.assertEqual((len(reads), fit.call_count, predict.call_count, select.call_count), (2, 5, 1, 4))
                with ExitStack() as stack:
                    for module, fn in ((sp.pilot, 'requested_labels'), (sp.models, 'fit'), (sp.models, 'predict'),
                                       (sp.acquisition, 'select'), (sp.features, 'featurize'), (sp.models, 'load')):
                        stack.enter_context(patch.object(module, fn, side_effect=AssertionError(fn)))
                    self.assertEqual(self.run_at(stage), dict(outcome, reused=True))
                self.assertEqual(sp.read(root/'common/record.json')['scores'],
                                 sp.read(self.root/'clean/common/record.json')['scores'])
                for arm, batch in sp.read(root/'decisions/record.json')['batches'].items():
                    record = sp.read(root/arm/'record.json')
                    expected = sorted(self.initial + [p['source_record_id'] for p in batch['picks']])
                    self.assertEqual(record['training_ids'], expected)
                    clean = sp.read(self.root/'clean'/arm/'record.json')
                    for k in ('labels_hash', 'training_features_sha256', 'bootstrap_hashes', 'member_seeds'):
                        self.assertEqual(record['model'][k], clean['model'][k])

    def test_seeded_and_tied_choices_and_tampering(self):
        # Identical fingerprints give distance zero and make lexical D ties exact.
        ids = tuple(sorted(self.graphs))
        bits = np.ones((len(ids), 1), dtype=np.uint8)
        x = sp.features.CandidateFeatures(ids, ('C',)*len(ids), ('morgan_0',), bits.astype(float), bits, 'test')
        pool = sorted(set(ids) - set(self.initial))
        scores = sp.ranked(pool, [2.]*len(pool), [0.]*len(pool), self.cfg)
        selected, _ = sp.decisions(self.root, 'parent', scores, self.initial, x, self.cfg)
        self.assertEqual(scores['shortlist'], pool[:6])
        self.assertEqual(selected['D'], pool[:2])
        self.assertEqual(selected['B'], pool[:2])
        for arm, source, purpose in [('A', pool, 'random_selection'), ('C', pool[:6], 'shortlist_random')]:
            rng = np.random.default_rng(seed_for(42, 0, 1, purpose))
            self.assertEqual(selected[arm], rng.choice(source, 2, replace=False).tolist())
        record = sp.read(self.root/'decisions/record.json')
        for arm in 'ABCD':
            altered = deepcopy(record)
            picks = altered['batches'][arm]['picks']
            picks[0] = picks[1]
            with self.assertRaises(ValueError):
                sp.verify_choices(altered, scores, self.initial, x, self.cfg)
            altered = deepcopy(record)
            picks = altered['batches'][arm]['picks']
            picks.reverse()
            for k, pick in enumerate(picks):
                pick['selection_order'] = k
            with self.assertRaises(ValueError):
                sp.verify_choices(altered, scores, self.initial, x, self.cfg)
        record['batches']['D']['picks'][0]['diversity_distance'] = 1.
        with self.assertRaisesRegex(ValueError, 'distance'):
            sp.verify_choices(record, scores, self.initial, x, self.cfg)

    def test_unauthorized_and_malformed_targets(self):
        with patch.object(sp.pilot, 'requested_labels', side_effect=AssertionError('archive access')):
            for ids in (['validation'], ['final'], ['a','a'], []):
                with self.assertRaisesRegex(ValueError, 'delivery'):
                    sp.delivery(self.root, 'initial', 'parent', ids, self.graphs, self.cfg)
        for labels in ({}, {'a': True}, {'a': float('nan')}, {'a': -1.}, {'b': 1.}):
            with patch.object(sp.pilot, 'requested_labels', return_value=labels), self.assertRaises(ValueError):
                sp.delivery(self.root, 'initial', 'parent', ['a'], self.graphs, self.cfg)
            self.assertFalse((self.root/'initial').exists())

    def test_invalid_features(self):
        original = sp.features.featurize
        def bad_features(*args, **kwargs):
            x, records, rejected = original(*args, **kwargs)
            from dataclasses import replace
            if problem == 'drop':
                return x, records, ['dropped']
            if problem == 'id':
                return replace(x, ids=x.ids[::-1]), records, rejected
            return replace(x, smiles=x.smiles[::-1]), records, rejected
        for problem in ('drop','id','graph'):
            with (patch.object(sp.features, 'featurize', bad_features),
                  patch.object(sp.pilot, 'requested_labels', side_effect=AssertionError('archive access')),
                  self.assertRaisesRegex(ValueError, 'feature matrix')):
                self.run_at(problem)

    def test_integrity_and_writer(self):
        root = self.root / 'state'
        with sp.pilot._writer(root), self.assertRaisesRegex(RuntimeError, 'active writer'):
            self.run_at('state')
        with patch.object(sp.pilot, 'requested_labels', self.labels):
            self.run_at('state')
        with patch.object(sp.pilot, 'requested_labels', side_effect=AssertionError('reread')):
            before = sp.provenance()
            with patch.object(sp, 'provenance', return_value=dict(before, git_head='documentation')):
                self.assertTrue(self.run_at('state')['reused'])
            with (patch.object(sp, 'provenance', return_value=dict(before, uv_lock_sha256='changed')),
                  self.assertRaisesRegex(ValueError, 'manifest')):
                self.run_at('state')
            model = root / 'B/model.pkl'
            model.write_bytes(b'not a model')
            with self.assertRaisesRegex(ValueError, 'changed pilot input'):
                self.run_at('state')
            model.unlink()
            with self.assertRaises(ValueError):
                self.run_at('state')
            (root / 'delivery').rename(self.root / 'lost')
            with self.assertRaisesRegex(ValueError, 'prerequisite'):
                self.run_at('state')
        with self.assertRaisesRegex(ValueError, 'separate'):
            sp.run(root, self.root, self.root, root/'nested')
