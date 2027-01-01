"""Independent M03 checks for engine evidence, units and cache separation."""
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from src.active_learning import predictor_models, xtb
from src.active_learning.predictor_comparison import Membership
from src.active_learning.predictor_features import build_features
from src.active_learning.predictor_report import evaluate_forecasts
from src.qm9 import HARTREE_TO_EV
from src.schema import canonical_smiles
from test_al_models_acquisition import small_config


# Selected lines from a converged xTB 6.7.1 water single point. The summary,
# JSON gap and individual orbital energies have different printed precision.
WATER_LOG = '''   *** convergence criteria satisfied after 8 iterations ***
         4        2.0000           -0.4475006             -12.1771 (HOMO)
         5                          0.0907083               2.4683 (LUMO)
         :: HOMO-LUMO gap             14.645410422642 eV    ::
         4        2.0000           -0.4475006             -12.1771 (HOMO)
         5                          0.0907083               2.4683 (LUMO)
          | HOMO-LUMO GAP              14.645410422642 eV   |
normal termination of xtb
'''
WATER_RESULT = {'method': 'GFN2-xTB', 'xtb version': '6.7.1 (edcfbbe)',
                'total energy': -5.07037088, 'HOMO-LUMO gap / eV': 14.64541042}


class EngineReview(unittest.TestCase):
    def setUp(self):
        self.engine = xtb.Engine(Path('/fixture/xtb'), Path('/fixture/parameters'), 10.,
                                 {'version': '6.7.1', 'parameters_sha256': 'a'*64})

    def single_point(self, log, output=WATER_RESULT):
        def invoke(args, *, cwd, **kwargs):
            self.assertFalse((cwd / 'xtbout.json').exists())
            self.assertEqual(kwargs['env']['HOME'], str(cwd))
            self.assertEqual(kwargs['env']['OMP_NUM_THREADS'], '1')
            (cwd / 'xtbout.json').write_text(json.dumps(output))
            return subprocess.CompletedProcess(args, 0, log)

        with patch.object(xtb.subprocess, 'run', invoke):
            return xtb.run_single_point(self.engine, '3\nwater\nO 0 0 0\nH 0 0 1\nH 0 1 0\n')

    def test_repeated_consistent_summaries_and_conflicting_markers(self):
        self.assertEqual(self.single_point(WATER_LOG)['gap_ev'], 14.64541042)
        for original, altered in (
            ('normal termination of xtb', 'abnormal termination of xtb'),
            ('convergence criteria satisfied', 'no convergence criteria satisfied'),
            ('normal termination of xtb', 'SCC not converged\nnormal termination of xtb'),
            ('HOMO-LUMO GAP              14.645410422642 eV', 'HOMO-LUMO GAP 0.2 kcal/mol'),
            ('HOMO-LUMO GAP              14.645410422642 eV', 'HOMO-LUMO GAP 14.645410422642'),
            ('-12.1771 (HOMO)', '-11.1771 (HOMO)'),
        ):
            with self.subTest(altered=altered):
                changed = WATER_LOG.replace(original, altered, 1)
                self.assertNotEqual(changed, WATER_LOG)
                outcome = self.single_point(changed)
                self.assertNotEqual(outcome['status'], 'ok')
                self.assertIsNone(outcome.get('gap_ev'))

    def test_empty_result_version_is_a_contract_error(self):
        result = self.single_point(WATER_LOG, {**WATER_RESULT, 'xtb version': ''})
        self.assertEqual(result['status'], 'contract_error')

    def test_hartree_conversion_requires_finite_ev(self):
        for value in (.2, 1e308):
            log = f'*** convergence criteria satisfied after 8 iterations ***\nHOMO-LUMO gap {value} Eh\nnormal termination of xtb\n'
            payload = {'HOMO-LUMO gap / Eh': value, 'method': 'GFN2-xTB', 'xtb version': '6.7.1'}
            with self.subTest(hartree=value):
                result = self.single_point(log, payload)
                if math.isfinite(value * HARTREE_TO_EV):
                    self.assertEqual(result['gap_ev'], value * HARTREE_TO_EV)
                else:
                    self.assertEqual(result['status'], 'contract_error')

    def test_cached_timeout_is_not_retried_and_parameter_change_reuses_geometry(self):
        other = replace(self.engine, identity={**self.engine.identity, 'parameters_sha256': 'b'*64})
        with tempfile.TemporaryDirectory() as tmp, patch.object(xtb, 'embed', wraps=xtb.embed) as embed:
            cache = Path(tmp)
            with patch.object(xtb.subprocess, 'run', side_effect=subprocess.TimeoutExpired(
                    ['xtb'], 10., output=b'partial log')) as invoked:
                first = xtb.measure(cache, self.engine, 'qm9_1', 'C')
                second = xtb.measure(cache, self.engine, 'qm9_1', 'C')
                self.assertEqual(invoked.call_count, 1)
                self.assertEqual(first['xtb_status'], 'timeout')
                self.assertTrue(second['xtb_cache_hit'])
                self.assertEqual(first['xtb_seconds'], second['xtb_seconds'])
                changed = xtb.measure(cache, other, 'qm9_1', 'C')
                self.assertEqual(invoked.call_count, 2)
            self.assertEqual(embed.call_count, 1)
            self.assertTrue(changed['embedding_cache_hit'])
            self.assertFalse(changed['xtb_cache_hit'])
            self.assertNotEqual(changed['xtb_key'], first['xtb_key'])
            self.assertEqual(changed['embedding_key'], first['embedding_key'])


class ComparisonReview(unittest.TestCase):
    """Separate losses of xTB, conjugation and charge inputs across both roles."""

    def setUp(self):
        self.config = small_config()
        self.training = dict(zip('abcdef', [7., 8., 6., 3., 1., 7.]))
        self.validation = list('wxyz')
        inputs = dict(zip('abcdefwxyz', ['C', 'CC', 'CCC', 'CCF', 'C=CC=C', 'CO',
                                         'COC', 'CCO', 'FC=O', 'C=CC=O']))
        inputs = {ident: canonical_smiles(smiles) for ident, smiles in inputs.items()}
        self.membership = Membership(list(self.training), self.validation, inputs, {}, (2, 4, 6))
        self.features = build_features(inputs, self.config)
        for row in self.features.details.values():
            row.update(baseline_seconds=3., conjugation_seconds=5., additions_seconds=7.)
        for ident in 'dy':
            self.features.details[ident].update(additions=None, additions_failure='charge failure')
        for ident in 'ez':
            self.features.details[ident].update(conjugation=None, conjugation_failure='conjugation failure')
        self.points = {i: {'source_record_id': i, 'input_smiles': s, 'embedding_status': 'ok',
                           'xtb_key': i, 'embedding_cache_hit': True, 'xtb_cache_hit': True,
                           'xtb_status': 'ok', 'gap_ev': 4., 'embedding_seconds': 1., 'xtb_seconds': 2.}
                       for i, s in inputs.items()}
        for ident in 'abfx':
            self.points[ident].update(xtb_status='timeout', gap_ev=None)
        self.points['x'].update(embedding_status='embedding_failed', xtb_status='skipped_embedding_failed',
                                xtb_key=None, xtb_seconds=0., xtb_cache_hit=False)

    def compare(self, points=None, training=None):
        return predictor_models.compare(self.training if training is None else training,
                                        list(self.training), self.validation, self.features,
                                        self.points if points is None else points, self.config, (2, 4, 6), 42)

    def test_reject_swapped_id_graph_or_engine_contract_failure_before_fit(self):
        for case, changed in (
            ('wrong_id', {'source_record_id': 'w'}),
            ('wrong_smiles', {'input_smiles': 'COC'}),
            ('systemic_error', {'xtb_status': 'contract_error', 'gap_ev': None}),
        ):
            points = {**self.points, 'c': {**self.points['c'], **changed}}
            with (self.subTest(case=case), self.assertRaises(ValueError),
                  patch.object(predictor_models, 'forest', side_effect=AssertionError('invalid inputs reached fit'))):
                self.compare(points)
        with self.assertRaises(ValueError):
            self.compare(training={**self.training, 'w': 1.})

    def test_zero_pairs_partial_fallback_and_matched_refits(self):
        result = self.compare()
        fits = {(r['analysis'], r['budget'], r['method']): r for r in result['evidence']}
        rows = {(r['analysis'], r['budget'], r['method'], r['source_record_id']): r for r in result['forecasts']}
        self.assertEqual(len(fits), 36)
        for method in ('xtb_offset', 'xtb_delta_rf'):
            first = fits['full', 2, method]
            self.assertEqual((first['fit_available'], first['actual_fit_n'], first['fallback_n']), (False, 0, 4))
            for ident in self.validation:
                self.assertEqual(rows['full', 2, method, ident]['prediction_ev'],
                                 rows['full', 2, 'rf', ident]['prediction_ev'])
            self.assertEqual(fits['full', 6, method]['training_ids'], list('cde'))
        self.assertEqual(fits['full', 6, 'rf_all']['training_ids'], list('abcf'))
        self.assertEqual(fits['full', 6, 'rf_conjugation']['training_ids'], list('abcdf'))
        for method, missing in [('rf_all', 'yz'), ('rf_conjugation', 'z'), ('xtb', 'x'),
                                ('xtb_offset', 'x'), ('xtb_delta_rf', 'x')]:
            for ident in self.validation:
                row = rows['full', 6, method, ident]
                self.assertEqual(row['status'], 'fallback' if ident in missing else 'native')
                if ident in missing:
                    self.assertEqual(row['prediction_ev'], rows['full', 6, 'rf', ident]['prediction_ev'])
        # Available training residuals at four and six labels are [2,-1] and [2,-1,-3].
        self.assertEqual(rows['full', 4, 'xtb_offset', 'w']['offset_ev'], .5)
        self.assertAlmostEqual(rows['full', 6, 'xtb_offset', 'w']['offset_ev'], -2 / 3)
        self.assertEqual(result['matched']['2']['training_ids'], [])
        for method in predictor_models.METHODS:
            self.assertFalse(fits['matched', 2, method]['fit_available'])
            for budget in (4, 6):
                evidence = fits['matched', budget, method]
                self.assertEqual(evidence['training_ids'], [] if method == 'xtb' else ['c'])
                self.assertEqual(evidence['native_validation_ids'], ['w'])
                self.assertEqual(evidence['fallback_n'], 0)
                self.assertEqual(rows['matched', budget, method, 'w']['prediction_ev'],
                                 4. if method == 'xtb' else 6.)

    def test_cold_costs_charge_skips_timeouts_and_shared_fallback_once(self):
        result = self.compare()
        for row in result['evidence']:
            if row['fit']:
                row['fit']['fit_seconds'] = 11.
            row['inference_seconds'] = 2. * row['native_validation_n']
        _, summary, _ = evaluate_forecasts(result, dict.fromkeys(self.validation, 6.),
                                            self.membership, self.features.details, self.points)
        costs = {(r['analysis'], r['method']): r for r in summary if r['budget'] == 6}
        # Per ID the baseline/conjugation/addition stages cost 3/5/7 seconds.
        # All embeddings cost 1 second. Engine attempts cost 2, including timeouts.
        # Validation x fails before the engine. Two IDs lack conjugation features.
        for method, graph, embeddings, attempts, fit, fallback, val_graph in (
            ('rf', 30, 0, 0, 11, 0, 12),
            ('rf_conjugation', 80, 0, 0, 11, 11, 32),
            ('rf_all', 136, 0, 0, 11, 11, 53),
            ('xtb', 21, 4, 3, 0, 11, 3),
            ('xtb_offset', 21, 10, 9, 11, 11, 3),
            ('xtb_delta_rf', 30, 10, 9, 11, 11, 12),
        ):
            with self.subTest(method=method):
                row = costs['full', method]
                self.assertEqual(row['embedding_attempted_n'], embeddings)
                self.assertEqual(row['xtb_attempted_n'], attempts)
                # Native and prorated fallback inference together cost 2 seconds per validation ID.
                self.assertEqual(row['cold_total_seconds'], graph + embeddings + attempts * 2 + fit + fallback + 8)
                validation_cost = val_graph + (4 + 3 * 2 if embeddings else 0) + 8
                self.assertEqual(row['uncached_seconds_per_new_molecule'], validation_cost / 4)
        self.assertEqual(costs['matched', 'xtb']['cold_total_seconds'], 1 + 2 + 2)
        self.assertEqual(costs['matched', 'xtb_delta_rf']['cold_total_seconds'], 6 + 2 + 4 + 11 + 2)

    def test_evaluation_changes_only_observed_errors_and_rejects_unpaired_forecasts(self):
        frozen = self.compare()
        def score(results, gap):
            return evaluate_forecasts(results, dict.fromkeys(self.validation, gap), self.membership,
                                      self.features.details, self.points)

        with patch.object(predictor_models, 'forest', side_effect=AssertionError('refit during evaluation')):
            before, original, _ = score(frozen, 2.)
            after, changed, _ = score(frozen, 22.)
        for first, second in zip(before, after, strict=True):
            self.assertNotEqual(first['absolute_error_ev'], second['absolute_error_ev'])
            for name in ('prediction_ev', 'status', 'offset_ev', 'learned_residual_ev'):
                self.assertEqual(first[name], second[name])
        for first, second in zip(original, changed, strict=True):
            for name in ('training_ids_sha256', 'validation_ids_sha256', 'native_coverage', 'cold_total_seconds'):
                self.assertEqual(first[name], second[name])
        forecasts = frozen['forecasts']
        for bad in (forecasts[1:], forecasts + forecasts[:1]):
            with self.assertRaises(ValueError):
                score({**frozen, 'forecasts': bad}, 2.)
