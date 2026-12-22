"""Offline M04 planning checks using synthetic input graphs and no QM9 archive."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.active_learning import acquisition_study as study
from src.active_learning.artifacts import atomic_write, file_hash
from src.active_learning.config import hashed
from src.active_learning.diversity_pilot import ARMS
from src.active_learning.partitioning import paired_starts


class PairedStarts(unittest.TestCase):
    def test_independent_seeds_and_last_shortlist_boundary(self):
        # Ten groups of two molecules. Two groups go to validation.
        groups = {f'i{i}': str(i // 2) for i in range(20)}
        budgets = {'initial': 4, 'batch': 2, 'rounds': 3}
        def split(mapping, starts, size=8):
            return paired_starts(mapping, 2001, .2, starts, budgets, size)

        seeds = [42, 43, 44]
        train, valid, draws = split(groups, seeds)
        self.assertEqual((train, valid, draws), split(dict(reversed(groups.items())), seeds))
        self.assertEqual((train, valid), split(groups, [12])[:2])
        self.assertEqual(len(train), 16)
        self.assertEqual(sorted(train + valid), sorted(groups))
        self.assertFalse({groups[i] for i in train} & {groups[i] for i in valid})
        self.assertEqual(len({frozenset(d) for d in draws}), 3)
        for seed, draw in zip(seeds, draws, strict=True):
            self.assertEqual(draw, np.random.default_rng(seed).choice(sorted(train), 4, replace=False).tolist())
        with self.assertRaisesRegex(ValueError, 'Insufficient pool'):
            split(groups, seeds, 9)
        with self.assertRaises(ValueError):
            split(groups, [42, 42])

    def test_pinned_design(self):
        p = study.pinned_json(study.PROTOCOL, study.PROTOCOL_SHA256)
        self.assertEqual(p['arms'], ARMS)
        self.assertEqual(p['repeat_seeds'], [42, 43, 44])
        self.assertEqual([(r['final_seed'], r['validation_seed']) for r in p['splits']],
                         [(1001, 2001), (1002, 2002), (1003, 2003)])
        self.assertEqual(p['budgets'], {'initial': 200, 'batch': 100, 'rounds': 10, 'max_labels': 1200})
        self.assertEqual(p['acquisition']['shortlist_size'], 2000)
        self.assertIsNone(p['acquisition']['candidate_cap'])
        self.assertEqual(p['evaluation']['consider_D_if_mean_at_most_ev'], -.010)
        self.assertEqual(p['evaluation']['minimum_strictly_negative_split_means'], 2)
        with TemporaryDirectory() as root:
            changed = Path(root) / 'edited.json'
            p['evaluation']['consider_D_if_mean_at_most_ev'] = 0.
            changed.write_text(json.dumps(p))
            with self.assertRaisesRegex(ValueError, 'Changed study'):
                study.pinned_json(changed, study.PROTOCOL_SHA256)


class Plan(unittest.TestCase):
    def setUp(self):
        # Generic acyclic topology groups CF with CC and CCO with CCC.
        self.accepted = [(str(i), 'C' * i) for i in range(1, 17)] + [('f', 'CF'), ('o', 'CCO')]
        groups = {i: study.chemical_group(s) for i, s in self.accepted}

        def panel(ids):
            keys = sorted({groups[i] for i in ids})
            return {'groups': keys, 'groups_sha256': hashed(keys), 'group_count': len(keys),
                    'molecule_count': len(ids)}

        held = ['1', '2', 'f']
        self.reservation = {'cohort_group_count': 16, 'cohort_molecule_count': 18,
                            'splits': [dict(panel(['1']), seed=1), dict(panel(held), seed=2)],
                            'union': dict(panel(held), ids=held, ids_sha256=hashed(held))}
        self.demo = {'rows': [dict(source_record_id='3', origin='validation', group_key=groups['3'],
                                   input_structure_key=study.molecule_key('CCC'))]}
        self.pilot = {'rows': [dict(source_record_id='4', input_smiles='CCCC', group_key=groups['4'])]}
        self.protocol = {'splits': [dict(final_seed=s, validation_seed=10+s, expected_rows=[9, 3, n])
                                   for s, n in [(1, 1), (2, 3)]],
                         'fresh_ids_sha256': hashed(sorted(str(i) for i in range(5, 17))),
                         'repeat_seeds': [42, 43, 44], 'validation_group_fraction': .2,
                         'budgets': {'initial': 2, 'rounds': 2, 'batch': 1},
                         'acquisition': {'shortlist_size': 4}}

    def test_exclusions_complements_and_overlaps(self):
        def plan(inputs):
            return study.memberships(self.protocol, *study.population(inputs, self.reservation, self.demo, self.pilot))
        p = plan(self.accepted)
        self.assertEqual(p, plan(self.accepted[::-1]))
        self.assertEqual(p['final_overlap'], [{'seeds': [1, 2], 'molecule_count': 1, 'group_count': 1}])
        for s in p['splits']:
            train = set(s['training']['ids'])
            self.assertEqual(train.union(s['validation']['ids']), {str(i) for i in range(5, 17)})
            by_seed = {}
            for start in s['starts']:
                initial = set(start['initial']['ids'])
                self.assertTrue(initial <= train)
                self.assertEqual(hashed(sorted(train - initial)), start['pool']['ids_sha256'])
                self.assertEqual(start['pool']['molecule_count'], 7)
                by_seed[start['seed']] = initial
            for row in s['start_overlap']:
                a, b = row['seeds']
                self.assertEqual(row['molecule_count'], len(by_seed[a] & by_seed[b]))

    def test_invalid_membership_rejected(self):
        for rows in (self.accepted[:-1], self.accepted + [('a', 'C')], self.accepted + [('1', 'CO')]):
            with self.assertRaises(ValueError):
                study.population(rows, self.reservation, self.demo, self.pilot)
        altered = deepcopy(self.reservation)
        altered['union']['ids'].pop()
        with self.assertRaisesRegex(ValueError, 'union'):
            study.population(self.accepted, altered, self.demo, self.pilot)
        with self.assertRaisesRegex(ValueError, 'M02'):
            study.population(self.accepted, self.reservation, self.demo, {'rows': self.pilot['rows'] * 2})
        with self.assertRaisesRegex(ValueError, 'Development IDs'):
            study.memberships(self.protocol, *study.population(self.accepted, self.reservation, self.demo, {'rows': []}))

    def test_offline_write_and_interruption(self):
        with TemporaryDirectory() as root, ExitStack() as stack:
            demo, pilot, out = [Path(root) / d for d in ['demo', 'pilot', 'out']]
            partition = pilot / 'decision/partitions.json'
            partition.parent.mkdir(parents=True)
            partition.write_text(json.dumps(self.pilot))
            lock = Path(root) / 'study.json'
            lock.write_text(json.dumps(self.protocol))
            stack.enter_context(patch.multiple(study, PROTOCOL=lock, PROTOCOL_SHA256=file_hash(lock),
                                               M02_PARTITION_SHA256=file_hash(partition)))
            stack.enter_context(patch.object(study, 'read_m01', return_value=(self.accepted, self.reservation, self.demo)))
            for target in ('oracle.EvaluationOracle', 'oracle.RetrospectiveOracle', 'diversity_pilot.requested_labels',
                           'models.fit', 'acquisition.select', 'features.featurize'):
                stack.enter_context(patch('src.active_learning.' + target, side_effect=AssertionError(target)))
            study.run(demo, pilot, out)
            manifest = json.loads((out / 'manifest.json').read_bytes())
            for name, digest in manifest['artifacts_sha256'].items():
                self.assertEqual(file_hash(out / name), digest)
            evidence = {k: json.loads((out / f'{k}.json').read_bytes()) for k in ('protocol', 'memberships')}
            self.assertEqual(manifest['scientific_sha256'], hashed(evidence))
            for path in (out, demo / 'nested', pilot / 'nested', Path(root)):
                with self.assertRaisesRegex(ValueError, 'new output'):
                    study.run(demo, pilot, path)

            def interrupt(path, data):
                if path.name == 'report.md':
                    raise RuntimeError('stop')
                return atomic_write(path, data)
            partial = Path(root) / 'partial'
            with patch.object(study, 'atomic_write', side_effect=interrupt), self.assertRaisesRegex(RuntimeError, 'stop'):
                study.run(demo, pilot, partial)
            self.assertTrue((partial / 'memberships.json').exists())
            self.assertFalse((partial / 'manifest.json').exists())
            with self.assertRaisesRegex(ValueError, 'new output'):
                study.run(demo, pilot, partial)
            partition.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Changed study'):
                study.run(demo, pilot, Path(root) / 'new')
