"""Exercise the reproduction boundaries through original-layout QM9 fixtures."""
from collections import defaultdict
from dataclasses import replace
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from rdkit import Chem

from src.active_learning import models
from src.active_learning.artifacts import file_hash
from src.active_learning.config import canonical, hashed, load, validate
from src.active_learning.datasets import deduplicate, load_source, validate_labeled
from src.active_learning.experiment import initialize, read_features
from src.active_learning.finalization import finalize
from src.active_learning.oracle import EvaluationOracle, RetrospectiveOracle
from src.active_learning.partitioning import development_inputs, reserve_groups, sample_development_ids
from src.active_learning.qm9_demo import CONFIG, prepare_demo, resolve_config, save_trace, verify_demo
from src.active_learning.records import MolecularRecord
from src.active_learning.runner import run
from src.active_learning.smoke import molecules
from src.active_learning.state import Store
from src.feature_registry import INPUT_FEATURES
from src.qm9 import HARTREE_TO_EV, parse_xyz


def xyz(ident: int, smiles: str, gap: float, optimized: str | None = None) -> str:
    """Generate original-layout metadata with composition-correct dummy coordinates."""
    mol = Chem.AddHs(Chem.MolFromSmiles(optimized or smiles))
    header = f'gdb {ident} 1 2 3 0 1 -0.4 {gap - 0.4:.4f} {gap:.4f} 1 0.1 -40 -40 -40 -40 1'
    coords = '\n'.join(f'{atom.GetSymbol()} 0 0 0 0' for atom in mol.GetAtoms())
    return f'{mol.GetNumAtoms()}\n{header}\n{coords}\n100 200\n{smiles} {optimized or smiles}\nInChI fixture\n'


def make_archive(path: Path, records: list[str]) -> None:
    with tarfile.open(path, 'w:bz2') as archive:
        for ident, record in enumerate(records, 1):
            contents = record.encode()
            member = tarfile.TarInfo(f'dsgdb9nsd_{ident:06}.xyz')
            member.size = len(contents)
            archive.addfile(member, io.BytesIO(contents))


def configuration(archive: Path, exclusions: Path) -> dict:
    exclusions_digest = file_hash(exclusions)
    return validate({'source': {'path': str(archive), 'sha256': file_hash(archive),
        'exclusions_path': str(exclusions), 'exclusions_sha256': exclusions_digest,
        'official_exclusions_sha256': exclusions_digest, 'exclusions_kind': 'official'},
        'budgets': {'initial': 4, 'batch': 2, 'max_labels': 8, 'max_attempts': 8, 'rounds': 2},
        'repeat_seeds': [42], 'acquisition': {'strategies': ['random', 'uncertainty'], 'chunk_size': 7},
        'models': {'members': 5, 'trees': 3, 'downstream_trees': 3}})


class QM9Demo(unittest.TestCase):
    def test_printed_gap_tolerances_include_the_boundary(self):
        fixture = xyz(1, 'C', .1500)
        with self.subTest(check='orbital difference'):
            # LUMO - HOMO = 0.1502 Ha exactly at printed precision.
            row, _ = parse_xyz(fixture.replace('-0.2500', '-0.2498'))
            self.assertEqual(row['gap_ev'], .1500 * HARTREE_TO_EV)
        with self.assertRaisesRegex(ValueError, 'orbital gap'):
            parse_xyz(fixture.replace('-0.2500', '-0.2497'))
        with self.assertRaisesRegex(ValueError, 'orbital gap'):
            parse_xyz(fixture.replace('-0.2500', '-0.2497999999'))
        records = [MolecularRecord.create('qm9', name, 'C', 'a'*64, 'C') for name in ('b', 'a')]
        for gap, expected in ((.1501, ['a']), (.1501000001, []), (.1502, [])):
            with self.subTest(duplicate_gap=gap):
                labels = {name: {'gap_ev': value * HARTREE_TO_EV, 'observed_protocol_id': 'same'}
                          for name, value in [('a', .1500), ('b', gap)]}
                kept, _, _ = deduplicate(records, labels)
                self.assertEqual([r.source_record_id for r in kept], expected)

    def test_xyz_curation_ledger_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root/'archive.bz2'
            exclusions = root/'exclusions.txt'
            exclusions.write_text('2 official exclusion\n')
            fixture = xyz(1, 'C', 0.5048)
            self.assertEqual(parse_xyz(fixture)[0]['gap_ev'], 0.5048 * HARTREE_TO_EV)
            unsupported = xyz(5, 'CCC', .5, 'COC')
            malformed = xyz(4, 'CCC', .5).replace('100 200', '-11 200')
            make_archive(archive, [fixture, xyz(2, 'CO', .5), xyz(3, 'C', .5048), malformed, unsupported,
                                   xyz(6, 'CC', .51), xyz(7, 'CC', .52)])
            config = configuration(archive, exclusions)
            records, labels, ledger = load_source(config, expected_qm9_records=7, expected_exclusions=1)
            self.assertEqual([r.source_record_id for r in records], ['qm9_1'])
            self.assertEqual(labels['qm9_1']['gap_ev'], 0.5048 * HARTREE_TO_EV)
            by_id = {row['source_record_id']: row for row in ledger}
            self.assertEqual(by_id['qm9_2']['reason'], 'official uncharacterized exclusion')
            self.assertEqual(by_id['qm9_3']['representative'], 'qm9_1')
            self.assertIn('frequencies', by_id['qm9_4']['reason'])
            self.assertIn('mismatch', by_id['qm9_5']['reason'])
            self.assertEqual(by_id['qm9_6']['stage'], by_id['qm9_7']['stage'])
            self.assertIsNone(by_id['qm9_6']['representative'])
            with self.assertRaisesRegex(ValueError, 'units'):
                validate_labeled([{**labels['qm9_1'], 'units': 'Hartree'}])
            with self.assertRaisesRegex(ValueError, 'Expected 8'):
                load_source(config, expected_qm9_records=8)
            archive.write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError, 'Source hash'):
                load_source(config)
            a = MolecularRecord.create('qm9', 'a', 'CC', 'a'*64, 'CC')
            b = MolecularRecord.create('qm9', 'b', 'CO', 'a'*64, 'CO')
            with self.assertRaisesRegex(ValueError, 'optimized identity hash collision'):
                deduplicate([a, replace(b, optimized_structure_key=a.optimized_structure_key)], {})

    def test_fresh_download_and_changed_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            archive, exclusions = b'fixture tar', b'fixture exclusions'
            import hashlib
            config = load(CONFIG)
            config['source']['sha256'] = hashlib.sha256(archive).hexdigest()
            excluded = hashlib.sha256(exclusions).hexdigest()
            config['source'].update(exclusions_sha256=excluded, official_exclusions_sha256=excluded)
            with patch('src.active_learning.qm9_demo.load', return_value=config), patch(
                    'src.active_learning.qm9_demo.urlopen', side_effect=[io.BytesIO(archive), io.BytesIO(exclusions)]) as fetch:
                received = resolve_config(raw, False)
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(Path(received['source']['path']).read_bytes(), archive)
            self.assertEqual(Path(received['source']['exclusions_path']).read_bytes(), exclusions)
            name = Path(received['source']['path'])
            name.write_bytes(b'tampered')
            local_config = {**received, 'source': {**received['source']}}
            with patch('src.active_learning.qm9_demo.load', return_value=local_config), patch(
                    'src.active_learning.qm9_demo.urlopen', side_effect=AssertionError('Changed cache must not be redownloaded')):
                with self.assertRaisesRegex(ValueError, 'Source hash'):
                    resolve_config(raw, False)
                name.unlink()
            with patch('src.active_learning.qm9_demo.load', return_value=local_config), patch(
                    'src.active_learning.qm9_demo.urlopen', return_value=io.BytesIO(b'wrong download')):
                with self.assertRaisesRegex(ValueError, 'Download hash'):
                    resolve_config(raw, False)
            self.assertFalse(name.exists())
            self.assertEqual(sorted(p.name for p in raw.iterdir()), ['uncharacterized.txt'])

    def test_real_loader_grouped_recovery_trace_and_hidden_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive, exclusions = root/'archive.bz2', root/'exclusions.txt'
            smiles = [s for s in molecules(240) if 'S' not in s and Chem.MolFromSmiles(s).GetNumHeavyAtoms() <= 9]
            make_archive(archive, [xyz(i, s, .43 + i/10000) for i, s in enumerate(smiles, 1)])
            exclusions.write_text('1 fixture exclusion\n')
            config = configuration(archive, exclusions)
            output = root/'demo'
            experiment = prepare_demo(config, output, sample_size=60, expected_records=len(smiles), expected_exclusions=1)
            cohort = output/'cohort'
            inputs = json.loads((cohort/'accepted_inputs.json').read_text())
            reservations = json.loads((cohort/'future_reservations.json').read_text())
            sample = json.loads((cohort/'sample_ids.json').read_text())
            hashes = reservations['source_hashes']
            self.assertEqual(reserve_groups(reversed(inputs), hashes), reservations)
            eligible = development_inputs(inputs, reservations)
            self.assertEqual(sample_development_ids(reversed([i for i,_ in eligible]), 60), sample)
            reserved_id = reservations['union']['ids'][0]
            reserved_smiles = dict(inputs)[reserved_id]
            unseen_smiles = eligible[0][1]
            self.assertEqual(development_inputs([(reserved_id,unseen_smiles),('injected',reserved_smiles)], reservations), [])
            original_file = (cohort/'sample_ids.json').read_bytes()
            with Store(experiment) as s:
                verify_demo(s, config, cohort)
                (cohort/'sample_ids.json').write_bytes(b'[]')
                with self.assertRaisesRegex(ValueError, 'cohort artifact changed'):
                    verify_demo(s, config, cohort)
                (cohort/'sample_ids.json').write_bytes(original_file)
                self.assertEqual(tuple(s.meta('features')['names'])[:28], tuple(INPUT_FEATURES))
                self.assertEqual(tuple(s.meta('features')['names'])[28:], tuple(f'morgan_{i}' for i in range(2048)))
                self.assertFalse((experiment/'repeat_0/oracle_final.json').exists())
                partitions = s.meta('partitions')[0]['rows']
                resolved = s.meta('config')
                groups = defaultdict(set)
                for row in partitions:
                    role = 'development' if row['origin'] in ('initial','pool') else row['origin']
                    groups[row['group_key']].add(role)
                    self.assertNotIn(row['group_key'], reservations['union']['groups'])
                self.assertTrue(all(len(roles)==1 for roles in groups.values()))
                self.assertEqual(s.labels(0,'random'), s.labels(0,'uncertainty'))
                with self.assertRaisesRegex(RuntimeError, 'after_reservation'):
                    run(s, failpoint='after_reservation')
                with patch.object(EvaluationOracle, 'read', side_effect=AssertionError('No final access')):
                    with self.assertRaisesRegex(ValueError, 'validation-only'):
                        finalize(s)
                key = canonical([0,'random',1])
                oracle = RetrospectiveOracle(experiment/'repeat_0/oracle_pool.json',partitions,s.reservation_ids)
                allowed = s.reservation_ids(key)
                self.assertEqual(set(oracle.query(key,allowed)), set(allowed))
                for role in ('validation','final'):
                    holdout_id = next(r['source_record_id'] for r in partitions if r['origin']==role)
                    with self.assertRaisesRegex(ValueError, 'committed'):
                        oracle.query(key,[allowed[0],holdout_id])
                with self.assertRaisesRegex(ValueError, 'absent'):
                    oracle.query(canonical([0,'random',2]),allowed)
                with self.assertRaisesRegex(RuntimeError, 'after_label_delivery'):
                    run(s, failpoint='after_label_delivery')
                self.assertEqual(s.reservation_ids(key), allowed)
            accesses = []
            official_query = RetrospectiveOracle.query
            official_read = EvaluationOracle.read
            official_predict = models.predict
            validation_ids = {row['source_record_id'] for row in partitions if row['origin'] == 'validation'}
            scoring_ids = {row['source_record_id'] for row in partitions if row['origin'] == 'pool'}
            score_calls = []

            def query(oracle, key, ids):
                if json.loads(key) == [0,'uncertainty',1]:
                    decision = json.loads((experiment/'trace/pre_acquisition.json').read_text())
                    self.assertIn(decision['source_record_id'], ids)
                table = official_query(oracle,key,ids)
                accesses.append((json.loads(key), set(ids)))
                return table

            def read(oracle, ids):
                self.assertEqual(set(ids), validation_ids)
                return official_read(oracle, ids)

            def predict(bundle, features, ids, chunk_size):
                if set(ids) != validation_ids:
                    self.assertLessEqual(set(ids), scoring_ids)
                    score_calls.append(set(ids))
                return official_predict(bundle,features,ids,chunk_size)

            with Store(experiment) as s, patch.object(RetrospectiveOracle, 'query', query), patch.object(EvaluationOracle, 'read', read), patch.object(models, 'predict', predict):
                run(s)
                with self.assertRaisesRegex(ValueError, 'already delivered'):
                    oracle = RetrospectiveOracle(experiment/'repeat_0/oracle_pool.json',partitions,s.reservation_ids)
                    oracle.query(key, allowed)
                selected = defaultdict(set)
                for row in s.rows('SELECT * FROM selections'):
                    self.assertNotIn(row['id'], selected[row['strategy']])
                    selected[row['strategy']].add(row['id'])
                for (_,arm,round_number), queried in accesses:
                    reserved = s.rows('SELECT id FROM selections WHERE strategy=? AND round=?', (arm,round_number))
                    self.assertEqual(queried, {row['id'] for row in reserved})
                self.assertEqual(len(accesses),4)
                self.assertEqual(len(score_calls),2)
                save_trace(s, output)
                evidence = json.loads((output/'trace.json').read_text())
                decision = evidence['pre_acquisition']
                checkpoint = s.rows("SELECT * FROM checkpoints WHERE strategy='uncertainty' AND round=0")[0]
                features = read_features(s)
                bundle = models.load(experiment/checkpoint['path'],decision['checkpoint_sha256'],resolved,features.settings_hash)
                predictions = models.member_predictions(bundle,features,decision['source_record_id'])
                np.testing.assert_allclose(predictions, decision['member_predictions_ev'])
                self.assertAlmostEqual(np.mean(predictions), decision['mean_ev'])
                self.assertAlmostEqual(np.std(predictions,ddof=1), decision['sample_sd_ev'])
                candidates = sorted(score_calls[0])
                scores = official_predict(bundle,features,candidates,7)['uncertainty']
                ranked = sorted(zip(scores,candidates),key=lambda pair:(-pair[0],pair[1]))
                self.assertEqual(decision['rank'], 1)
                self.assertEqual(ranked[0][1], decision['source_record_id'])
                self.assertEqual(len(candidates),decision['candidate_count'])
                for num, label in [(0,'before'),(1,'after')]:
                    cp = s.rows("SELECT predictions FROM checkpoints WHERE strategy='uncertainty' AND round=?",(num,))[0]
                    rows = [r for r in json.loads((experiment/cp['predictions']).read_text()) if r['evaluator']=='committee']
                    observed = evidence['validation'][label]
                    self.assertEqual(set(r['source_record_id'] for r in rows),validation_ids)
                    self.assertEqual(len(rows),observed['n'])
                    self.assertAlmostEqual(np.mean([abs(r['predicted_gap_ev']-r['observed_gap_ev']) for r in rows]),observed['MAE_eV'])
                self.assertEqual(s.rows("SELECT COUNT(*) n FROM metrics WHERE partition='final'"),[{'n':0}])

            records, labels, ledger = load_source(config)
            record_by_id = {r.source_record_id:r for r in records}
            labeled = ([record_by_id[i] for i in sample], {i:labels[i] for i in sample}, [])
            initial_id = next(row['source_record_id'] for row in partitions if row['origin'] == 'initial')
            validation_id = next(row['source_record_id'] for row in partitions if row['origin'] == 'validation')
            for case, replacement in (
                ('reserved', labels[reserved_id]),
                ('validation', labels[validation_id]),
                ('units', {**labels[initial_id], 'units': 'Hartree'}),
                ('protocol', {**labels[initial_id], 'observed_protocol_id': 'unrelated'}),
                ('provenance', {**labels[initial_id], 'provenance_type': 'synthetic_fixture'}),
                ('nonfinite', {**labels[initial_id], 'gap_ev': float('nan')}),
                ('negative', {**labels[initial_id], 'gap_ev': -1.}),
                ('malformed-gap', {**labels[initial_id], 'gap_ev': '0.5'}),
                ('missing-id', {key: value for key, value in labels[initial_id].items() if key != 'source_record_id'}),
            ):
                with self.subTest(misassigned_label=case), patch(
                        'src.active_learning.experiment.featurize',
                        side_effect=AssertionError('Reject invalid label tables before building assets')):
                    modified = {**labeled[1], initial_id: replacement}
                    with self.assertRaises(ValueError):
                        initialize(resolved, root/case, curated=(labeled[0], modified, []), reservation=reservations)
            for case, replacement in (
                ('record-dataset', replace(labeled[0][0], dataset='synthetic')),
                ('record-source', replace(labeled[0][0], source_hash='b'*64)),
            ):
                with self.subTest(misassigned_record=case), patch(
                        'src.active_learning.experiment.featurize',
                        side_effect=AssertionError('Reject invalid records before building assets')):
                    records_with_replacement = [replacement, *labeled[0][1:]]
                    with self.assertRaisesRegex(ValueError, 'record dataset or source'):
                        initialize(resolved, root/case, curated=(records_with_replacement, labeled[1], []),
                                   reservation=reservations)
            with patch('src.active_learning.experiment.featurize',
                       side_effect=AssertionError('Reject invalid source before building assets')):
                alternate_source = {**reservations, 'source_hashes': {**hashes, 'sha256': 'b'*64}}
                alternate_config = {**resolved, 'development': {
                    **resolved['development'], 'reservation_sha256': hashed(alternate_source)}}
                with self.assertRaisesRegex(ValueError, 'reserved source differs'):
                    initialize(alternate_config, root/'alternate-reservation', curated=labeled,
                               reservation=alternate_source)
                exclusions.write_text('2 replaced exclusion\n')
                with self.assertRaisesRegex(ValueError, 'Exclusions hash changed'):
                    initialize(resolved, root/'changed-exclusions', curated=labeled, reservation=reservations)
                exclusions.write_text('1 fixture exclusion\n')
            for injected, graph in [(reserved_id, unseen_smiles), ('injected', reserved_smiles)]:
                record = MolecularRecord.create('qm9',injected,graph,hashes['sha256'])
                injected_labels = {**labeled[1], injected:labels[sample[0]]}
                with self.assertRaisesRegex(ValueError, 'Reserved'):
                    initialize(resolved, root/'injected', curated=([*labeled[0],record],injected_labels,[]), reservation=reservations)
            by_origin = {row['source_record_id']:row['origin'] for row in partitions}
            changed_labels = {ident: {**record, 'gap_ev':record['gap_ev'] + 4.} if by_origin[ident] in ('validation','final') else record
                              for ident,record in labeled[1].items()}
            alternate = initialize(resolved, root/'changed', curated=(list(labeled[0]),changed_labels,[]), reservation=reservations)
            with Store(alternate) as a, Store(experiment) as b:
                self.assertEqual(verify_demo(a,config,cohort), verify_demo(b,config,cohort))
                run(a)
                sql = 'SELECT detail FROM selections ORDER BY strategy,round,id'
                self.assertEqual(a.rows(sql),b.rows(sql))
