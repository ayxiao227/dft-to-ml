"""M03 membership, deterministic engine evidence and fair matched regressions."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from rdkit import Chem

from src.active_learning import predictor_comparison, predictor_report, xtb
from src.active_learning.artifacts import file_hash
from src.active_learning.config import hashed, seed_for
from src.active_learning.features import CandidateFeatures
from src.active_learning.predictor_comparison import Membership, freeze_membership, measure_trial
from src.active_learning.predictor_features import GraphFeatures, build_features, charge_features, largest_conjugated_component
from src.active_learning.predictor_models import METHODS, compare
from src.active_learning.predictor_report import cold_cost, evaluate_forecasts
from src.active_learning.xtb import EngineContractError, embed, geometry_identity, load_record, measure, parse_gap, resolve_engine
from src.descriptors import FeatureError
from src.qm9 import HARTREE_TO_EV
from src.schema import canonical_smiles
from src.splits import chemical_group
from test_al_models_acquisition import small_config
from test_al_qm9_demo import configuration, make_archive, xyz


def fixture_engine(root: Path, gap_key: str = 'HOMO-LUMO gap / eV', exit_code: int = 0) -> Path:
    """Provide a local stand-in for the engine without requiring xTB."""
    executable = root / 'bin' / 'xtb'
    executable.parent.mkdir(parents=True)
    executable.write_text(f'''#!/usr/bin/env python3
import json, pathlib, sys
if '--version' in sys.argv:
    print('xtb version 6.7.1')
else:
    assert sys.argv[1:] == ['input.xyz', '--gfn', '2', '--sp', '--chrg', '0', '--uhf', '0', '--json']
    assert not pathlib.Path('xtbout.json').exists()
    if {exit_code}:
        sys.exit({exit_code})
    pathlib.Path('xtbout.json').write_text(json.dumps({{{gap_key!r}: 4.0}}))
    print('*** convergence criteria satisfied after 2 iterations ***')
    print('HOMO-LUMO gap 4.0000 eV')
    print('normal termination of xtb')
''')
    executable.chmod(0o755)
    parameters = root / 'share' / 'xtb'
    parameters.mkdir(parents=True)
    (parameters / 'param_gfn2-xtb.txt').write_text('fixture parameters')
    return executable


class MembershipTests(unittest.TestCase):
    def test_nested_start_order_and_holdout_protection(self):
        train = dict(zip('abcd', ('CC','CO','CCO','CCC')))
        val = dict(zip('vw', ('C1CC1','C1CO1')))
        start = np.random.default_rng(seed_for(42,0,0,'initial')).choice(sorted(train),2,replace=False).tolist()
        rows = [{'source_record_id': ident,'input_smiles': smiles,'group_key': chemical_group(smiles),
                 'role': 'initial' if ident in start else 'pool' if ident in train else 'validation'}
                for ident,smiles in (train | val).items()]
        accepted = list(map(list,(train | val).items()))
        empty = {'union': {'ids': [], 'groups': []}}
        m01 = {'rows': []}
        freeze = lambda rows, reserves=empty, m01=m01: freeze_membership({'rows': rows, 'sha256': hashed(rows)},
                                                                         accepted, reserves, m01, (2,3))
        membership = freeze(rows)
        self.assertEqual(membership.order[:2],start)
        np.testing.assert_equal(membership.order[2:],np.random.default_rng(seed_for(42,0,1,'m03_random_order')).permutation(
            sorted(set(train) - set(start))).tolist())
        self.assertEqual(membership.validation,['v','w'])
        self.assertEqual(len(membership.inputs),5)
        self.assertEqual(membership.evidence()['hashes']['2'],hashed(start))
        with self.assertRaisesRegex(ValueError, 'reserved ID or chemical group'):
            freeze(rows, {'union': {'ids': [],'groups': [rows[0]['group_key']]}})
        with self.assertRaisesRegex(ValueError, 'reserved ID or chemical group'):
            freeze(rows, m01={'rows': [{**rows[0],'origin':'validation','source_record_id':'other-id'}]})
        with self.assertRaisesRegex(ValueError, 'source ID'):
            freeze([*rows,rows[0]])
        with self.assertRaisesRegex(ValueError, 'identity or group'):
            freeze([{**rows[0], 'group_key': 'wrong'}, *rows[1:]])


class FeatureAndEngineTests(unittest.TestCase):
    def test_missing_baseline_feature_row_invalidates_the_run(self):
        rejected = [{'source_record_id': 'a', 'reason': 'fixture feature failure'}]
        with patch('src.active_learning.predictor_features.featurize', return_value=(None, [], rejected)):
            with self.assertRaisesRegex(FeatureError, 'Missing M03 baseline feature rows'):
                build_features({'a': 'CO'}, small_config())

    def test_additions_and_conjugation_components(self):
        self.assertEqual(largest_conjugated_component(Chem.MolFromSmiles('CCC')), 0)
        self.assertEqual(largest_conjugated_component(Chem.MolFromSmiles('C=CC=C.C=CC=CC=C')), 6)
        mol = Chem.AddHs(Chem.MolFromSmiles('FCF'))
        fluorine, lowest, highest = charge_features(mol)
        self.assertEqual(fluorine,2/3)
        heavy = [atom.GetDoubleProp('_GasteigerCharge') for atom in mol.GetAtoms() if atom.GetAtomicNum()>1]
        self.assertEqual((lowest, highest), (min(heavy),max(heavy)))
        with patch('rdkit.Chem.rdPartialCharges.ComputeGasteigerCharges'):
            mol.GetAtomWithIdx(0).SetDoubleProp('_GasteigerCharge',float('nan'))
            with self.assertRaisesRegex(FeatureError,'Nonfinite'):
                charge_features(mol)

    def test_gap_units_rounded_frontier_and_conflicts(self):
        printed = '  4  2.0000  -0.25 -4.1234 (HOMO)\n  5  0.09  0.8766 (LUMO)\n HOMO-LUMO GAP  5.00001 eV\n'
        document = json.dumps({'total energy': -8.,'HOMO-LUMO gap / eV': 5.00001})
        self.assertEqual(parse_gap(printed,document),5.00001)
        actual = .2 * HARTREE_TO_EV
        self.assertAlmostEqual(parse_gap(f'HOMO-LUMO gap {actual:.8f} eV', '{"HOMO-LUMO gap / Eh":0.2}'), actual)
        self.assertEqual(parse_gap('HOMO-LUMO gap 0.2 eV', '{"HOMO-LUMO gap / eV":0.2}'), .2)
        for log, payload in ((printed+'HOMO-LUMO GAP 5 kcal/mol\n',document),
                             (printed.replace('0.8766','0.8700'),document),
                             (printed, '{"HOMO-LUMO gap / eV":5,"HOMO-LUMO gap / eV":5}'),
                             (printed, '{"HOMO-LUMO gap / eV":5,"xtb version":""}'),
                             (printed, '{"HOMO-LUMO gap / Hartree":1e308}'),
                             (printed, '{"HOMO-LUMO gap / eV":5,"HOMO-LUMO gap / Eh":0.2}')):
            with self.assertRaises(EngineContractError):
                parse_gap(log,payload)

    def test_embedding_is_reproducible_preserves_explicit_h_and_checks_charge(self):
        identity = geometry_identity('known','CO')
        first, second = embed(identity),embed(identity)
        self.assertEqual(first['status'],'ok')
        self.assertEqual(first['xyz'],second['xyz'])
        self.assertEqual(first['atoms'],['C','O','H','H','H','H'])
        self.assertEqual([line.split()[0] for line in first['xyz'].splitlines()[2:]], first['atoms'])
        self.assertNotEqual(geometry_identity('other','CO')['seed'],identity['seed'])
        self.assertEqual(embed(geometry_identity('charged','[NH4+]'))['status'],'invalid_charge_or_spin')
        self.assertEqual(embed(geometry_identity('radical','[CH3]'))['status'],'invalid_charge_or_spin')

    def test_cache_invalidates_on_settings_and_identity_refuses_corruption_and_never_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine_path = fixture_engine(root)
            engine = resolve_engine(engine_path)
            cache = root/'cache'
            with patch('src.active_learning.xtb.embed', wraps=embed) as embedding:
                original = measure(cache,engine,'a','CO')
                reused = measure(cache,engine,'a','CO')
                self.assertEqual(embedding.call_count,1)
            self.assertEqual(original['gap_ev'],4.)
            self.assertEqual(original['xtb_seconds'],reused['xtb_seconds'])
            self.assertTrue(reused['xtb_cache_hit'])
            different = measure(cache,resolve_engine(engine_path,timeout_seconds=3.),'a','CO')
            self.assertEqual(different['embedding_key'],original['embedding_key'])
            self.assertNotEqual(different['xtb_key'],original['xtb_key'])
            self.assertNotEqual(measure(cache,engine,'a','CC')['embedding_key'],original['embedding_key'])
            geometry = embed(geometry_identity('a', 'CO'))
            xyz_lines = geometry['xyz'].splitlines()
            symbol, x, y, z = xyz_lines[2].split()
            xyz_lines[2] = f'{symbol} {float(x) + .125:.12f} {y} {z}'
            coords = '\n'.join(xyz_lines) + '\n'
            moved_geometry = {**geometry, 'xyz': coords, 'xyz_sha256': sha256(coords.encode()).hexdigest()}
            with patch('src.active_learning.xtb.embed', return_value=moved_geometry):
                displaced = measure(root/'displaced-cache',engine,'a','CO')
            self.assertEqual(displaced['embedding_key'],original['embedding_key'])
            self.assertNotEqual(displaced['xtb_key'],original['xtb_key'])
            with patch('src.active_learning.xtb.embed',return_value={'status':'embedding_failed','seconds':.1}) as fail:
                failed = measure(cache,engine,'bad','CC')
                saved = measure(cache,engine,'bad','CC')
                self.assertEqual(fail.call_count,1)
            self.assertEqual(failed['xtb_status'],'skipped_embedding_failed')
            self.assertTrue(saved['embedding_cache_hit'])
            self.assertIsNone(saved['xtb_key'])
            result, rows = measure_trial(root/'trial.json',cache,engine,{'a':'CO','bad':'CC'},['a','bad'],'fixture')
            self.assertEqual((result['successful'],result['attempted'],result['xtb_attempted']),(1,2,1))
            self.assertEqual(measure_trial(root/'trial.json',cache,engine,{'a':'CO','bad':'CC'},['a','bad'],'fixture')[0],result)
            self.assertEqual(load_record(root/'trial.json'),result)
            corrupted = cache/'singlepoints'/f"{original['xtb_key']}.json"
            corrupted.write_text('{}')
            with self.assertRaisesRegex(ValueError,'Corrupt sealed'):
                measure(cache,engine,'a','CO')


def fixture() -> tuple[GraphFeatures, dict, dict]:
    ids = tuple('abcdvw')
    smiles = ('CC','CO','CN','CCO','COC','CNC')
    features = CandidateFeatures(ids,smiles,('HeavyAtomCount',),np.arange(6,dtype=np.float32).reshape(-1,1),
                                 np.ones((6,1),dtype=np.uint8),'fixture')
    graph = {ident: {'conjugation': 3, 'additions': [.1,-.1,.1], 'conjugation_failure': None,'additions_failure': None,
                     'carbonyl_class':'no carbonyl','fluorine': ident == 'w','conjugated': ident == 'w',
                     'baseline_seconds':1.,'conjugation_seconds':2.,'additions_seconds':3.} for ident in ids}
    graph['b']['additions'] = graph['w']['additions'] = None
    graph['b']['additions_failure'] = graph['w']['additions_failure'] = 'fixture charge failure'
    points = {ident: {'source_record_id':ident,'input_smiles':smi,'xtb_status':'ok','gap_ev':4.,
                      'embedding_seconds':2.,'xtb_seconds':3.,'xtb_key':'fixture'} for ident,smi in zip(ids,smiles,strict=True)}
    points['c'].update(xtb_status='nonconvergence',gap_ev=None)
    points['w'].update(xtb_status='skipped_embedding_failed',gap_ev=None,xtb_key=None,xtb_seconds=0.)
    return GraphFeatures(features,graph), points, {'a':5.,'b':3.,'c':6.,'d':7.}


class ComparisonTests(unittest.TestCase):
    def test_matched_refits_fallbacks_signed_correction_and_costs(self):
        features, points, training = fixture()
        membership = Membership(list('abcd'),list('vw'),dict(zip(features.baseline.ids,features.baseline.smiles)),{},(4,))
        forecasts = compare(training, membership.order, membership.validation, features, points, small_config(), (4,),1948476221)
        rows, summary, subgroups = evaluate_forecasts(forecasts,{'v':5.,'w':6.},membership,features.details,points)
        self.assertEqual(forecasts['matched']['4']['training_ids'],list('ad'))
        self.assertEqual(forecasts['matched']['4']['validation_ids'],['v'])
        by_key = {(row['analysis'],row['method'],row['source_record_id']):row for row in rows}
        baseline = by_key['full','rf','w']['prediction_ev']
        for method in ('rf_all','xtb','xtb_offset','xtb_delta_rf'):
            self.assertEqual(by_key['full',method,'w']['status'],'fallback')
            self.assertEqual(by_key['full',method,'w']['prediction_ev'],baseline)
        self.assertEqual(by_key['full','xtb_offset','v']['offset_ev'],1.)
        self.assertEqual(by_key['full','xtb_offset','v']['prediction_ev'],5.)
        self.assertEqual(by_key['matched','xtb_offset','v']['offset_ev'],2.)
        self.assertEqual(by_key['matched','xtb_offset','v']['prediction_ev'],6.)
        self.assertEqual(len(summary),2*len(METHODS))
        results = {(row['analysis'],row['method']):row for row in summary}
        self.assertEqual(results['full','xtb']['available_training_pair_n'],None)
        self.assertEqual(results['full','xtb_offset']['available_training_pair_n'],3)
        self.assertEqual(results['matched','rf']['actual_fit_n'],2)
        self.assertNotEqual(results['matched','rf']['training_ids_sha256'],results['full','rf']['training_ids_sha256'])
        self.assertEqual(results['full','xtb']['xtb_attempted_n'],1)
        self.assertEqual(results['full','xtb']['embedding_attempted_n'],2)
        self.assertEqual(results['full','xtb']['graph_seconds'],5.)
        self.assertEqual(results['full','xtb']['embedding_seconds'],4.)
        self.assertEqual(results['full','xtb']['xtb_seconds'],3.)
        self.assertGreater(results['full','xtb']['fallback_fit_seconds'],0.)
        self.assertEqual(results['full','xtb']['native_coverage'],.5)
        expected = sum(by_key['full','xtb_offset',i]['absolute_error_ev']-by_key['full','rf',i]['absolute_error_ev'] for i in 'vw')/2
        self.assertEqual(results['full','xtb_offset']['paired_mae_vs_rf_ev'],expected)
        self.assertEqual(next(row for row in subgroups if row['analysis']=='matched' and row['subgroup']=='fluorine')['n'],0)
        alt, _, _ = evaluate_forecasts(forecasts,{'v':8.,'w':.5},membership,features.details,points)
        self.assertEqual([r['prediction_ev'] for r in alt],[r['prediction_ev'] for r in rows])
        self.assertEqual([r['status'] for r in alt],[r['status'] for r in rows])
        malformed = deepcopy(forecasts)
        malformed['forecasts'].pop()
        with self.assertRaisesRegex(ValueError,'Missing paired'):
            evaluate_forecasts(malformed,{'v':5.,'w':6.},membership,features.details,points)

    def test_zero_pairs_negative_offset_and_wrong_point_identity_or_status(self):
        features, points, training = fixture()
        order, val = list('abcd'),list('vw')
        args = (small_config(),(4,),1948476221)
        for invalid in ({**points,'a':points['v']},{**points,'a':{**points['a'],'xtb_status':'contract_error','gap_ev':None}}):
            with self.assertRaises(ValueError):
                compare(training,order,val,features,invalid,*args)
        changed = {ident: {**row,'xtb_status':'timeout','gap_ev':None} if ident in order else row for ident,row in points.items()}
        empty = compare(training,order,val,features,changed,*args)
        fitted = next(row for row in empty['evidence'] if row['analysis']=='full' and row['method']=='xtb_offset')
        self.assertEqual((fitted['actual_fit_n'], fitted['fallback_n'], fitted['fit_available']),(0,2,False))
        self.assertFalse(any(row['analysis']=='matched' for row in empty['forecasts']))
        negative = compare(dict.fromkeys(training,3.),order,val,features,points,*args)
        row = next(row for row in negative['forecasts'] if row['method']=='xtb_offset' and row['analysis']=='full' and row['source_record_id']=='v')
        self.assertEqual((row['offset_ev'],row['prediction_ev']),(-1.,3.))


class CLITests(unittest.TestCase):
    def _inputs(self, root: Path, engine: Path) -> tuple[list[str], dict, Membership]:
        raw = root / 'raw'
        raw.mkdir()
        archive = raw / 'archive.bz2'
        exclusions = raw / 'excluded.txt'
        smiles = [canonical_smiles(s) for s in ('CC', 'CO', 'CCO', 'CCC', 'C1CC1', 'C1CO1')]
        make_archive(archive, [xyz(i, s, .35 + .01 * i) for i, s in enumerate(smiles, 1)])
        exclusions.write_text('999 fixture exclusion\n')
        config = configuration(archive, exclusions)
        inputs = {f'qm9_{i}': s for i, s in enumerate(smiles, 1)}
        membership = Membership(list(inputs)[:4], list(inputs)[4:], inputs, {'development': 2, 'validation': 2}, (2, 4))
        args = ['predictor_comparison', '--demo-dir', str(root / 'demo'), '--pilot-dir', str(root / 'pilot'),
                '--raw-dir', str(raw), '--xtb', str(engine), '--output', str(root / 'output')]
        return args, config, membership

    def _run_cli(self, args: list[str], expected_error: str | None = None) -> dict:
        output, error = StringIO(), StringIO()
        with patch('sys.argv', args), redirect_stdout(output), redirect_stderr(error):
            if expected_error:
                with self.assertRaises(SystemExit) as stopped:
                    predictor_comparison.main()
                self.assertEqual(stopped.exception.code, 2)
                self.assertIn(expected_error, error.getvalue())
                return {}
            predictor_comparison.main()
        return json.loads(output.getvalue())

    def test_interrupted_trial_continues_and_completed_manifest_guards_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args, config, membership = self._inputs(root, fixture_engine(root / 'engine'))
            output, cache = root / 'output', root / 'output-cache'
            actual = xtb.run_single_point
            attempted = []

            def interrupted(engine, coordinates):
                attempted.append(coordinates.splitlines()[1].split()[0])
                if len(attempted) == 2:
                    raise RuntimeError('fixture interruption')
                return actual(engine, coordinates)

            with (patch.object(predictor_comparison, 'resolve_config', return_value=config),
                  patch.object(predictor_comparison, 'verified_membership', return_value=membership),
                  patch.object(predictor_comparison, 'TRIAL_COUNT', 2)):
                with (patch.object(xtb, 'run_single_point', interrupted),
                      patch.object(predictor_report, 'requested_labels', side_effect=AssertionError('Trial read QM9 labels'))):
                    self._run_cli([*args, '--trial-only'], 'fixture interruption')
                self.assertEqual(attempted, membership.order[:2])
                self.assertFalse((output / 'trial.json').exists())
                first, = (cache / 'singlepoints').glob('*.json')
                first_checksum = file_hash(first)

                with (patch.object(xtb, 'run_single_point', wraps=actual) as work,
                      patch.object(predictor_report, 'requested_labels', side_effect=AssertionError('Trial read QM9 labels'))):
                    response = self._run_cli([*args, '--trial-only'])
                self.assertEqual(response['successes'], 2)
                self.assertEqual(work.call_count, 1)
                self.assertEqual(file_hash(first), first_checksum)
                trial = load_record(output / 'trial.json')
                self.assertEqual(trial['cache_hits_at_trial'], {'embedding': 2, 'xtb': 1})
                self.assertEqual(trial['union_count'], 6)
                self.assertFalse((output / 'manifest.json').exists())

                with (patch.object(xtb, 'run_single_point', wraps=actual) as work,
                      patch.object(predictor_report, 'requested_labels', wraps=predictor_report.requested_labels) as labels):
                    completed = self._run_cli(args)
                self.assertEqual(work.call_count, 4)
                labels.assert_called_once_with(Path(config['source']['path']), membership.inputs)
                self.assertEqual(completed['metric_rows'], 24)
                self.assertEqual(completed['prediction_rows'], 48)
                self.assertEqual(load_record(output / 'trial.json'), trial)
                manifest = load_record(output / 'manifest.json')
                self.assertEqual({name: file_hash(output / name) for name in manifest['files']}, manifest['files'])
                self.assertTrue((output / 'mae_by_budget.png').read_bytes().startswith(b'\x89PNG'))
                self.assertTrue((output / 'mae_by_compute.png').read_bytes().startswith(b'\x89PNG'))
                self.assertIn('Paired validation errors', (output / 'report.md').read_text())

                with (patch.object(xtb, 'run_single_point', side_effect=AssertionError('Completed run recalculated xTB')),
                      patch.object(predictor_report, 'requested_labels', side_effect=AssertionError('Completed run parsed labels')),
                      patch.object(predictor_report, 'compare', side_effect=AssertionError('Completed run refitted'))):
                    self.assertTrue(self._run_cli(args)['reused'])
                    predictions = output / 'predictions.csv'
                    contents = predictions.read_bytes()
                    predictions.write_bytes(contents + b'\n')
                    self._run_cli(args, 'Missing or changed M03 output artifact: predictions.csv')
                    predictions.write_bytes(contents)
                    points = json.loads((output / 'xtb_records.json').read_text())
                    key = points[membership.validation[0]]['xtb_key']
                    (cache / 'singlepoints' / f'{key}.json').unlink()
                    self._run_cli(args, 'Missing M03 single-point cache evidence')

    def test_trial_rejects_unsupported_units_and_stops_on_no_success(self):
        for case, key, exit_code, message, attempts in (
            ('units', 'HOMO-LUMO gap / kcal/mol', 0, 'unsupported or ambiguous xTB gap units', 1),
            ('nonzero', 'HOMO-LUMO gap / eV', 7, 'had no successful xTB single points', 2),
        ):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                args, config, membership = self._inputs(root, fixture_engine(root / 'engine', key, exit_code))
                trial = root / 'output' / 'trial.json'
                with (patch.object(predictor_comparison, 'resolve_config', return_value=config),
                      patch.object(predictor_comparison, 'verified_membership', return_value=membership),
                      patch.object(predictor_comparison, 'TRIAL_COUNT', 2),
                      patch.object(predictor_report, 'requested_labels', side_effect=AssertionError('Failed trial scaled'))):
                    self._run_cli(args, message)
                    report = load_record(trial)
                    self.assertEqual(report['attempted'], attempts)
                    self.assertEqual(report['successful'], 0)
                    with patch.object(xtb, 'run_single_point', side_effect=AssertionError('Failed trial retried')):
                        self._run_cli(args, message)
                    self.assertEqual(load_record(trial), report)
                self.assertFalse((root / 'output' / 'manifest.json').exists())
                self.assertEqual(report['rows'][0]['xtb_exit_code'], exit_code)
