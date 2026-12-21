"""Exercise the diversity pilot's phase boundary, selectors and diagnostics."""
from collections import Counter
from copy import deepcopy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from rdkit import Chem

from src.active_learning import acquisition, diversity_pilot as pilot, models
from src.active_learning.artifacts import file_hash
from src.active_learning.config import DEFAULTS, canonical, hashed, seed_for
from src.active_learning.features import CandidateFeatures
from src.active_learning.pilot_diagnostics import (CARBONYL_CLASSES, chemistry_tags, error_diagnostics,
    nearest_neighbors, paired_validation, similarity_diagnostics, write_diagnostics)
from src.active_learning.smoke import molecules
from src.qm9 import HARTREE_TO_EV
from src.splits import chemical_group
from test_al_qm9_demo import configuration, make_archive, xyz


def pilot_fixture(root: Path) -> tuple[Path, dict, list[list[str]], dict, dict]:
    """Write an original-layout archive and minimal pinned M01 membership metadata."""
    archive, exclusions = root / 'archive.bz2', root / 'excluded.txt'
    graphs = [s for s in molecules(132) if 'S' not in s and Chem.MolFromSmiles(s).GetNumHeavyAtoms() <= 9]
    inputs = [[f'qm9_{i}', s] for i, s in enumerate(graphs, 1)]
    make_archive(archive, [xyz(i, s, .40 + i / 10000) for i, s in enumerate(graphs, 1)])
    exclusions.write_text('999 exclusion fixture\n')
    config = configuration(archive, exclusions)
    config['acquisition']['strategies'] = list(pilot.ARMS.values())
    hashes = {field: config['source'][field] for field in ('sha256', 'exclusions_sha256')}
    heldout_group = chemical_group(graphs[-1])
    reservation = {'cohort_sha256': hashed(inputs), 'source_hashes': hashes,
                   'union': {'ids': [inputs[-1][0]], 'groups': [heldout_group]}}
    rows = [{'source_record_id': inputs[0][0], 'group_key': chemical_group(graphs[0]), 'origin': 'initial'},
            {'source_record_id': inputs[1][0], 'group_key': chemical_group(graphs[1]), 'origin': 'validation'}]
    m01 = {'rows': rows, 'hash': hashed(rows)}
    return archive, config, inputs, reservation, m01


def fingerprints(ids: list[str], bits: list[list[int]]) -> CandidateFeatures:
    return CandidateFeatures(tuple(ids), tuple('C' for _ in ids), ('HeavyAtomCount',), np.ones((len(ids), 1)),
                             np.asarray(bits, dtype=np.uint8), 'fixture')


class Selectors(unittest.TestCase):
    def test_shortlist_draw_and_stepwise_maxmin(self):
        initial = ['start']
        ids = [f'p{number:02}' for number in range(10)]
        features = fingerprints([*initial, *ids], [[int(bit) for bit in f'{i:04b}'] for i in range(11)])
        config = deepcopy(DEFAULTS)
        acquisition_config = config['acquisition']
        self.assertNotIn('uncertainty_random', acquisition_config['strategies'])
        initial_seed = config['repeat_seeds'][0]
        draw = seed_for(initial_seed, 0, 1, 'shortlist_random')
        for raw in (dict.fromkeys(ids, 0.), dict(zip(ids, [3, 4, 3, 3, 2, 2, 2, 4, 3, 0]))):
            ranking = sorted(ids, key=lambda ident: (-raw[ident], ident))
            for cap, count in ((4, 2), (50, 2), (50, 11)):
                acquisition_config['shortlist_cap'] = cap
                feasible = min(count, len(ids))
                shortlist = ranking[:min(len(ids), max(feasible, min(20 * feasible, cap)))]
                c_expected = np.random.default_rng(draw).choice(shortlist, size=feasible, replace=False).tolist()
                points = {ident: set(np.flatnonzero(features.rows([ident], binary=True)[0]))
                          for ident in [*initial, *ids]}
                d_expected = []
                known = set(initial)
                for _ in range(feasible):
                    def nearest_distance(ident):
                        left = points[ident]
                        return min(1 - len(left & points[right]) / len(left | points[right])
                                   if left | points[right] else 0. for right in known)
                    pick = min(set(shortlist) - known, key=lambda ident: (-nearest_distance(ident), ident))
                    d_expected.append((pick, nearest_distance(pick)))
                    known.add(pick)
                for chunk in (1, 3, 100):
                    acquisition_config['chunk_size'] = chunk
                    for permutation in (ids, ids[::-1], ids[::2] + ids[1::2]):
                        c, c_meta = acquisition.select('uncertainty_random', permutation, initial, features, count,
                                                       config, 0, 1, lambda batch: [raw[i] for i in batch])
                        d, d_meta = acquisition.select('uncertainty_diversity', permutation, initial, features, count,
                                                       config, 0, 1, lambda batch: [raw[i] for i in batch])
                        self.assertEqual([row['source_record_id'] for row in c], c_expected)
                        self.assertEqual([row['source_record_id'] for row in d], [i for i, _ in d_expected])
                        np.testing.assert_allclose([row['diversity_distance'] for row in d], [x for _, x in d_expected])
                        for rows in (c, d):
                            self.assertEqual([row['selection_order'] for row in rows], list(range(feasible)))
                            self.assertEqual([row['uncertainty_rank'] for row in rows],
                                             [ranking.index(row['source_record_id']) + 1 for row in rows])
                        for meta in (c_meta, d_meta):
                            self.assertEqual(meta['shortlist_hash'], hashed(shortlist))
                            self.assertEqual(meta['shortlist_size'], len(shortlist))
                            self.assertEqual(meta['warning'] is not None, len(set(raw.values())) == 1)
                        self.assertEqual(c_meta['shortlist_random_seed'], draw)
        for scores in ([-1] * 10, [np.nan] * 10, [np.inf] * 10, [[0]] * 10, [0] * 9):
            with self.assertRaisesRegex(ValueError, 'Invalid acquisition disagreement'):
                acquisition.select('uncertainty_random', ids, initial, features, 2, config, 0, 1, lambda batch: scores)
        for candidates, labeled in ((ids + ids[:1], initial), (ids, initial + initial), (ids, ids[:1])):
            with self.assertRaisesRegex(ValueError, 'Duplicate/acquired'):
                acquisition.select('uncertainty_random', candidates, labeled, features, 2, config, 0, 1)


class Isolation(unittest.TestCase):
    def test_pinned_metadata_and_group_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, config, inputs, reservation, m01 = pilot_fixture(root)
            cohort = root / 'cohort'
            cohort.mkdir()
            artifacts = {'accepted_inputs.json': inputs, 'future_reservations.json': reservation,
                         'sample_ids.json': [row['source_record_id'] for row in m01['rows']], 'exclusions.json': []}
            for name, item in artifacts.items():
                (cohort / name).write_text(canonical(item))
            manifest = {'version': pilot.COHORT_VERSION, 'accepted_count': len(inputs),
                        'source_hashes': reservation['source_hashes'],
                        'artifacts_sha256': {name: file_hash(cohort / name) for name in artifacts}}
            (cohort / 'manifest.json').write_text(canonical(manifest))
            path = root / 'experiment/repeat_0/partitions.json'
            path.parent.mkdir(parents=True)
            path.write_text(canonical(m01))
            pins = {name: file_hash(root / name) for name in pilot.M01_HASHES}
            with patch.object(pilot, 'M01_HASHES', pins):
                self.assertEqual(pilot.read_m01(root, config['source']), (inputs, reservation, m01))
                (cohort / 'exclusions.json').write_text('changed')
                with self.assertRaisesRegex(ValueError, 'Missing or changed'):
                    pilot.read_m01(root, config['source'])
            future = set(reservation['union']['groups'])
            future_graph = inputs[-1][1]
            local_group = m01['rows'][1]['group_key']
            asserted = pilot.prepare_population(config, [*inputs, ['injected', future_graph]], reservation, m01, 60, 2)
            self.assertTrue(all(row['group_key'] not in future | {local_group} for row in asserted.partitions['rows']))
            selected = {record.source_record_id for record in asserted.records}
            self.assertNotIn('injected', selected)
            self.assertTrue(selected.isdisjoint(row['source_record_id'] for row in m01['rows']))
            original = pilot.prepare_population(config, inputs, reservation, m01, 60, 2)
            self.assertEqual(asserted.partitions['rows'], original.partitions['rows'])
            self.assertEqual(original.partitions,
                             pilot.prepare_population(config, inputs[::-1], reservation, m01, 60, 2).partitions)
            with self.assertRaisesRegex(ValueError, 'separate'):
                pilot.run_pilot(root, root, root / 'nested')

    def test_restricted_archive_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / 'original.bz2'
            make_archive(archive, [xyz(1, 'C', .5048), 'invalid unrequested XYZ'])
            self.assertEqual(pilot.requested_labels(archive, {'qm9_1': 'C'}), {'qm9_1': .5048 * HARTREE_TO_EV})
            for requested, error in [({'qm9_1': 'CO'}, 'identity differs'), ({'qm9_99': 'C'}, 'Missing requested')]:
                with self.assertRaisesRegex(ValueError, error):
                    pilot.requested_labels(archive, requested)
            make_archive(archive, [xyz(2, 'C', .5048)])
            with self.assertRaisesRegex(ValueError, 'identity differs'):
                pilot.requested_labels(archive, {'qm9_1': 'C'})

    def test_atomic_decision_reveal_resume_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive, config, inputs, reservation, m01 = pilot_fixture(root)
            population = pilot.prepare_population(config, inputs, reservation, m01, 60, 2)
            features = pilot.feature_matrix(population)
            start, pool, validation = (population.ids(role) for role in ('initial', 'pool', 'validation'))
            decisions, evaluation = root / 'decision', root / 'evaluation'
            provenance = {'fixture': True}
            events = []
            read_labels, fit, predict = pilot.requested_labels, models.fit, models.predict

            def observed(path, requested):
                if events:
                    self.assertTrue((decisions / 'manifest.json').exists())
                events.append(('read', set(requested)))
                return read_labels(path, requested)

            def fitted(features, labels, config, repeat, round_number):
                events.append(('fit', repeat, round_number, set(labels)))
                self.assertTrue(set(labels).isdisjoint(validation))
                return fit(features, labels, config, repeat, round_number)

            def predicted(bundle, features, ids, chunk_size):
                events.append(('predict', list(ids)))
                return predict(bundle, features, ids, chunk_size)

            with patch.object(pilot, 'requested_labels', observed), patch.object(models, 'fit', fitted), patch.object(models, 'predict', predicted):
                pilot.freeze_decision(decisions, population, features, provenance)
                self.assertEqual(events, [('read', set(start)), ('fit', 0, 0, set(start)), ('predict', pool)])
                # A process can exit at this point. Resume verifies the decision before any further reads.
                pilot.freeze_decision(decisions, population, features, provenance)
                decision, _, _, _ = pilot.verify_decision(decisions, population, features, provenance)
                score_bytes = (decisions / 'scores.csv').read_bytes()
                manifest = decisions / 'manifest.json'
                expected_manifest = manifest.read_bytes()
                manifest.write_text('{}')
                with self.assertRaisesRegex(ValueError, 'Broken pilot phase manifest'):
                    pilot.evaluate(evaluation, decisions, population, features, provenance)
                manifest.write_bytes(expected_manifest)
                scores_path = decisions / 'scores.csv'
                scores_path.write_bytes(score_bytes + b'\n')
                with self.assertRaisesRegex(ValueError, 'Missing or changed'):
                    pilot.evaluate(evaluation, decisions, population, features, provenance)
                scores_path.write_bytes(score_bytes)
                decision_path = decisions / 'decision.json'
                saved_decision = decision_path.read_bytes()
                modified = deepcopy(decision)
                modified['batches']['A'], modified['batches']['B'] = modified['batches']['B'], modified['batches']['A']
                decision_path.write_text(canonical(modified))
                altered_manifest = json.loads(expected_manifest)
                altered_manifest['files']['decision.json'] = file_hash(decision_path)
                manifest.write_text(canonical(altered_manifest))
                with self.assertRaisesRegex(ValueError, 'deterministic replay'):
                    pilot.evaluate(evaluation, decisions, population, features, provenance)
                manifest.write_bytes(expected_manifest)
                decision_path.write_bytes(saved_decision)
                results = pilot.evaluate(evaluation, decisions, population, features, provenance)
                picks = {arm: {row['source_record_id'] for row in batch['picks']} for arm,batch in decision['batches'].items()}
                self.assertEqual(events[3], ('read', set(validation) | set().union(*picks.values())))
                self.assertEqual([row for row in events if row[0] == 'fit'][1:],
                                 [('fit', 0, 1, set(start) | picks[arm]) for arm in pilot.ARMS])
                self.assertEqual([row for row in events if row[0] == 'predict'][1:], [('predict', validation)]*5)
                completed = len(events)
                self.assertEqual(pilot.evaluate(evaluation, decisions, population, features, provenance), results)
                self.assertEqual(len(events), completed)
            self.assertEqual(len(results['predictions']), 5 * len(validation))
            self.assertEqual(Counter(row['arm'] for row in results['predictions']), dict.fromkeys(['start', *pilot.ARMS],len(validation)))
            self.assertEqual(len({hashed(checkpoint['model']['member_seeds']) for arm, checkpoint in results['checkpoints'].items() if arm != 'start'}), 1)
            self.assertEqual(write_diagnostics(root, population, features, results), root / 'report.md')
            self.assertIn('Committee MAE', (root / 'report.md').read_text())
            with (root / 'contrasts.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 4)

            real_select = acquisition.select
            scores = dict.fromkeys(pool, 0.)
            for case in ('holdout', 'extra', 'wrong_prefix'):
                def altered(strategy, *args, **kwargs):
                    rows, metadata = real_select(strategy, *args, **kwargs)
                    if strategy == ('uncertainty' if case == 'wrong_prefix' else 'random'):
                        if case == 'extra':
                            rows.append(rows[0])
                        else:
                            rows[0] = {**rows[0], 'source_record_id': validation[0] if case == 'holdout' else pool[-1]}
                    return rows, metadata
                with self.subTest(case=case), patch.object(acquisition, 'select', altered), self.assertRaises(ValueError):
                    pilot.make_batches(population, features, scores)
            changed_archive = root / 'other-labels.bz2'
            changed_records = [xyz(i, smiles, .40 + i / 10000 + (0. if ident in start else .04))
                               for i, (ident, smiles) in enumerate(inputs, 1)]
            make_archive(changed_archive, changed_records)
            changed_config = configuration(changed_archive, Path(config['source']['exclusions_path']))
            changed_config['acquisition'] = config['acquisition']
            changed = pilot.prepare_population(changed_config, inputs, reservation, m01, 60, 2)
            self.assertEqual(changed.partitions, population.partitions)
            alternate = root / 'alternate-decision'
            pilot.freeze_decision(alternate, changed, pilot.feature_matrix(changed), provenance)
            self.assertEqual((alternate / 'scores.csv').read_bytes(), score_bytes)
            self.assertEqual(json.loads((alternate / 'decision.json').read_text())['batches'], decision['batches'])
            archive.write_bytes(archive.read_bytes() + b'changed')
            with self.assertRaisesRegex(ValueError, 'Source hash changed'):
                pilot.freeze_decision(root / 'changed', population, features, provenance)


class Diagnostics(unittest.TestCase):
    def test_neighbors_exclude_self_keep_identical_bits_and_break_ties(self):
        matrix = fingerprints(['i2','b','x','i1','a'], [[0,1], [1,1], [1,0], [0,1], [1,1]])
        self.assertEqual(nearest_neighbors(matrix, ['a'], ['b','a'], 1), {'a': ('b',1.)})
        self.assertEqual(nearest_neighbors(matrix, ['b'], ['i2','i1'], 2), {'b': ('i1',.5)})
        neighbors, coverage, after = similarity_diagnostics(matrix, ['i2','i1'], {'D':['a','b']}, ['x'], 1)
        self.assertEqual(after['D']['x'], ('a',.5))
        self.assertEqual(coverage[0]['mean_pick_to_initial'], .5)
        self.assertEqual(coverage[0]['mean_pick_to_other_picks'], 1.)
        self.assertEqual(coverage[0]['delta_mean_validation'], .5)
        self.assertEqual(len(neighbors), 6)

    def test_matched_errors_signed_quantiles_overlapping_tags_and_empty_group(self):
        inputs = dict(zip('abc', ['CC=O', 'c1ccccc1C=O', 'c1ccccc1']))
        tags = {ident: chemistry_tags(smiles) for ident, smiles in inputs.items()}
        self.assertEqual(tags['a'], ('other carbonyl',))
        self.assertEqual(tags['b'], ('conjugated carbonyl','aromatic','ring'))
        self.assertEqual(tags['c'], ('no carbonyl','aromatic','ring'))
        errors = {'start': (2.,2.,2.), 'A': (1.,2.,-3.), 'B': (3.,2.,3.), 'C': (1.,1.,-2.), 'D': (0.,-1.,1.)}
        rows = [{'arm': arm, 'source_record_id': ident, 'input_smiles': smiles, 'budget': 200 if arm=='start' else 300,
                 'evaluator': 'committee', 'observed_gap_ev': 4., 'predicted_gap_ev': 4.+residual,
                 'residual_ev': residual, 'absolute_error_ev': abs(residual), 'uncertainty_ev': .1}
                for arm, residuals in errors.items() for (ident,smiles), residual in zip(inputs.items(),residuals)]
        paired = paired_validation(list(reversed(rows)), inputs, tuple(errors))
        tables = error_diagnostics(paired, tags)
        contrasts = {(row['first'],row['second']):row for row in tables['contrasts']}
        self.assertAlmostEqual(contrasts['D','C']['delta_MAE_eV'], -2/3)
        contribution = [row for row in tables['subgroup_contributions'] if (row['first'],row['second'])==('D','C')]
        self.assertAlmostEqual(sum(row['contribution_eV'] for row in contribution), -2/3)
        self.assertEqual({row['subgroup'] for row in contribution}, set(CARBONYL_CLASSES))
        aromatic = next(row for row in tables['subgroups'] if row['arm']=='A' and row['subgroup']=='aromatic')
        self.assertEqual(aromatic['mean_signed_residual_ev'], -.5)
        self.assertAlmostEqual(aromatic['P90_AE_eV'], 2.9)
        self.assertEqual([row['n'] for row in tables['quintiles'] if row['arm']=='D'], [1,1,1,0,0])
        worst = next(row for row in tables['worst_predictions'] if row['arm']=='D' and row['scope']=='lowest_sd_fifth')
        self.assertEqual(worst['source_record_id'],'a')
        empties = error_diagnostics({arm: {'b': items['b'], 'c': items['c']} for arm, items in paired.items()},
                                   {key: tags[key] for key in ('b','c')})
        empty = next(row for row in empties['subgroup_contributions'] if row['subgroup']=='other carbonyl')
        self.assertEqual((empty['n'], empty['delta_MAE_eV'], empty['contribution_eV']), (0,None,0.))
        for invalid in (rows[1:], [*rows,rows[0]], [{**rows[0], 'observed_gap_ev':5., 'predicted_gap_ev':7.},*rows[1:]],
                        [{**rows[0], 'input_smiles':'N'}, *rows[1:]]):
            with self.assertRaises(ValueError):
                paired_validation(invalid, inputs, tuple(errors))
