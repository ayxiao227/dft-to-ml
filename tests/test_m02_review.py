"""Adversarial checks for M02's common shortlist and pre-reveal boundary."""
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.active_learning import diversity_pilot as pilot
from src.active_learning.__main__ import main
from src.active_learning.acquisition import select
from src.active_learning.artifacts import file_hash
from src.active_learning.config import canonical, hashed, seed_for
from src.active_learning.experiment import initialize
from src.active_learning.features import CandidateFeatures
from src.active_learning.runner import run
from src.active_learning.state import Store
from src.schema import canonical_smiles
from src.splits import chemical_group
from test_al_models_acquisition import small_config
from test_al_qm9_demo import configuration, make_archive, xyz
from test_al_reporting import close_figure
from test_al_state import fixture


class ShortlistReview(unittest.TestCase):
    def test_report_cli_retains_requested_evaluator_after_plotting_all_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture(root)
            config['acquisition']['strategies'] = ['uncertainty_random']
            experiment = initialize(config, root / 'experiment')
            with Store(experiment) as store:
                run(store)
                checkpoint = store.rows('SELECT predictions FROM checkpoints ORDER BY round DESC LIMIT 1')[0]
            saved = json.loads((experiment / checkpoint['predictions']).read_bytes())
            with (patch('sys.argv', ['active_learning', 'report', str(experiment), '--evaluator', 'ridge']),
                  patch('src.active_learning.reporting._savefig', side_effect=close_figure),
                  patch('matplotlib.figure.Figure.tight_layout'),
                  redirect_stdout(StringIO()) as stream):
                main()
            output = json.loads(stream.getvalue())
            self.assertEqual(output['evaluator'], 'ridge')
            with (Path(output['report']).parent / 'worst_predictions.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual({row['evaluator'] for row in rows}, {'ridge'})
            expected = max(row['absolute_error_ev'] for row in saved if row['evaluator'] == 'ridge')
            self.assertAlmostEqual(float(rows[0]['absolute_error_ev']), expected)

    def test_ranked_draw_and_sequential_maxmin_with_fingerprint_collisions(self):
        # a and b have identical bits. Ties at both the shortlist cutoff and
        # successive MaxMin steps distinguish lexical ID from ranking order.
        bits = {'start': {0}, 'a': {2}, 'b': {2}, 'c': {1, 2},
                'd': {0, 3}, 'e': {3}, 'f': {1}, 'g': {0, 1}}
        ids = tuple(reversed(bits))
        binary = np.array([[i in bits[key] for i in range(4)] for key in ids], dtype=np.uint8)
        features = CandidateFeatures(ids, ids, (), np.empty((len(ids), 0)), binary, 'test')
        config = small_config()
        config['acquisition']['shortlist_cap'] = 6
        scores = {'a': 1., 'b': 5., 'c': 3., 'd': 2., 'e': 1., 'f': 4., 'g': 1.}
        shortlist = ['b', 'f', 'c', 'd', 'a', 'e']
        seed = seed_for(42, 0, 1, 'shortlist_random')
        for count in (3, 6):
            draw = np.random.default_rng(seed).choice(shortlist, count, replace=False).tolist()
            for chunk in (1, 4, 100):
                config['acquisition']['chunk_size'] = chunk
                for strategy in ('uncertainty_random', 'uncertainty_diversity'):
                    with self.subTest(strategy=strategy, chunk=chunk, count=count):
                        rows, info = select(strategy, reversed(scores), ['start'], features, count,
                                            config, 0, 1, lambda pool: [scores[i] for i in pool])
                        self.assertEqual(info['shortlist_hash'], hashed(shortlist))
                        self.assertEqual(info['shortlist_size'], len(shortlist))
                        picks = [r['source_record_id'] for r in rows]
                        self.assertEqual([r['uncertainty_rank'] for r in rows],
                                         [shortlist.index(i) + 1 for i in picks])
                        if strategy == 'uncertainty_random':
                            self.assertEqual(info['shortlist_random_seed'], seed)
                            self.assertEqual(picks, draw)
                            continue
                        refs = ['start']
                        for row in rows:
                            distance = {i: 1 - max(len(bits[i] & bits[j]) / len(bits[i] | bits[j])
                                                   for j in refs) for i in shortlist if i not in refs}
                            expected = min(distance, key=lambda i: (-distance[i], i))
                            self.assertEqual(row['source_record_id'], expected)
                            self.assertAlmostEqual(row['diversity_distance'], distance[expected])
                            refs.append(expected)


class RevealReview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exclusions = self.root / 'excluded.txt'
        self.exclusions.write_text('99 fixture exclusion\n')
        self.smiles = [canonical_smiles('C' * i + end) for i in range(1, 9) for end in ('', 'O', 'N')]

    def population(self, name, visible=None):
        archive = self.root / name
        records = [xyz(i, s, .2 + i / 1000) if visible is None or f'qm9_{i}' in visible else 'unavailable'
                   for i, s in enumerate(self.smiles, 1)]
        make_archive(archive, records)
        config = configuration(archive, self.exclusions)
        config['acquisition'].update(shortlist_cap=5, strategies=list(pilot.ARMS.values()))
        inputs = [[f'qm9_{i}', s] for i, s in enumerate(self.smiles, 1)]
        return pilot.prepare_population(config, inputs, {'union': {'ids': [], 'groups': []}},
                                        {'rows': []}, sample_size=len(inputs), minimum_pool=5)

    def test_unavailable_members_cannot_influence_decisions(self):
        full = self.population('complete.tar.bz2')
        start = full.ids('initial')
        blinded = self.population('blinded.tar.bz2', set(start))
        for pop, name in ((full, 'full'), (blinded, 'blind')):
            root = self.root / name
            with patch.object(pilot, 'parse_xyz', wraps=pilot.parse_xyz) as parse:
                pilot.freeze_decision(root, pop, pilot.feature_matrix(pop), pop.config)
                self.assertEqual(parse.call_count, len(start))
        self.assertEqual((self.root / 'full/scores.csv').read_bytes(),
                         (self.root / 'blind/scores.csv').read_bytes())
        original, blinded = [json.loads((self.root / name / 'decision.json').read_text())
                             for name in ('full', 'blind')]
        for key in ('ranking', 'shortlist', 'batches'):
            self.assertEqual(original[key], blinded[key])

    def test_rehashed_swaps_and_holdout_injection_fail_before_label_access(self):
        pop = self.population('source.tar.bz2')
        root = self.root / 'decision'
        features = pilot.feature_matrix(pop)
        pilot.freeze_decision(root, pop, features, pop.config)
        original = (root / 'decision.json').read_bytes()
        manifest = json.loads((root / 'manifest.json').read_text())
        for case in ('swap', 'validation', 'initial'):
            with self.subTest(case=case):
                decision = json.loads(original)
                arms = decision['batches']
                if case == 'swap':
                    arms['C'], arms['D'] = arms['D'], arms['C']
                else:
                    arms['C']['picks'][0]['source_record_id'] = pop.ids(case)[0]
                # Refresh the file digest to exercise semantic replay as well as hashing.
                (root / 'decision.json').write_text(canonical(decision))
                manifest['files']['decision.json'] = file_hash(root / 'decision.json')
                (root / 'manifest.json').write_text(canonical(manifest))
                with patch.object(pilot, 'requested_labels', side_effect=AssertionError('early reveal')):
                    with self.assertRaises(ValueError):
                        pilot.evaluate(self.root / 'evaluation', root, pop, features, pop.config)
                self.assertFalse((self.root / 'evaluation').exists())

    def test_reservation_ids_and_new_members_of_both_holdouts_are_removed(self):
        pop = self.population('source.tar.bz2')
        extra = [['future', 'C1CO1'], ['renamed', 'CC1CC1'], ['future_alias', 'CC1CO1'],
                 ['val_alias', 'CC1CCCC1'], ['final_alias', 'CC1CCCCC1'], ['m01_train', 'CC(C)C']]
        inputs = [[r.source_record_id, r.input_smiles] for r in pop.records]
        reservation = {'union': {'ids': ['future', 'renamed'], 'groups': [chemical_group('C1CO1')]}}
        m01 = {'rows': [{'origin': origin, 'group_key': chemical_group(smiles), 'source_record_id': i}
                        for origin, i, smiles in [('validation', 'v', 'C1CCCC1'), ('final', 'f', 'C1CCCCC1'),
                                                   ('initial', 'm01_train', 'CC(C)C')]]}
        filtered = pilot.prepare_population(pop.config, extra + inputs[::-1], reservation, m01,
                                            sample_size=len(inputs), minimum_pool=5)
        self.assertEqual(filtered.partitions['eligible_count'], len(inputs))
        self.assertEqual(filtered.partitions['rows'], pop.partitions['rows'])
