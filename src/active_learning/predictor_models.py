"""Fit the six M03 methods without access to observed validation gaps."""
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from statistics import mean
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .config import hashed
from .models import forest
from .predictor_features import GraphFeatures

METHODS = ('rf', 'rf_conjugation', 'rf_all', 'xtb', 'xtb_offset', 'xtb_delta_rf')
GRAPH_KINDS = {'rf': 'baseline', 'rf_conjugation': 'conjugation', 'rf_all': 'additions', 'xtb_delta_rf': 'baseline'}
XTB_METHODS = ('xtb', 'xtb_offset', 'xtb_delta_rf')
MOLECULAR_STATUSES = ('ok', 'skipped_embedding_failed', 'timeout', 'nonconvergence', 'nonzero_exit')


@dataclass(frozen=True)
class Fitted:
    model: object
    evidence: dict


def _check_inputs(training: dict[str, float], order: list[str], validation: list[str],
                  features: GraphFeatures, points: dict[str, dict], budgets: tuple[int, ...]) -> None:
    if not budgets or tuple(sorted(set(budgets))) != budgets or not 0 < budgets[0] <= budgets[-1] <= len(order):
        raise ValueError('Invalid nested predictor budgets')
    train_ids = set(order[:budgets[-1]])
    val_ids = set(validation)
    if (len(set(order)) != len(order) or not val_ids or len(val_ids) != len(validation) or train_ids & val_ids or
            set(training) != train_ids or set(features.baseline.ids) != train_ids | val_ids or
            set(features.details) != train_ids | val_ids or set(points) != train_ids | val_ids):
        raise ValueError('Predictor inputs, roles or training label membership disagree')
    if any(not isfinite(value) or value < 0. for value in training.values()):
        raise ValueError('Invalid QM9 training gap')
    for ident, smiles in zip(features.baseline.ids, features.baseline.smiles, strict=True):
        point = points[ident]
        if point.get('source_record_id') != ident or point.get('input_smiles') != smiles:
            raise ValueError(f'xTB source identity differs for {ident}')
        if point.get('xtb_status') not in MOLECULAR_STATUSES:
            raise ValueError(f'Invalid or systemic xTB outcome for {ident}')
        gap = point.get('gap_ev')
        if ((point['xtb_status'] == 'ok') != (gap is not None) or
                (gap is not None and (type(gap) not in (int, float) or not isfinite(gap) or gap < 0.))):
            raise ValueError(f'Invalid xTB success membership or gap for {ident}')


def _required_reason(method: str, ident: str, features: GraphFeatures, points: dict[str, dict]) -> str | None:
    if method in XTB_METHODS and points[ident]['gap_ev'] is None:
        return points[ident]['xtb_status']
    if method in GRAPH_KINDS and not features.available(ident, GRAPH_KINDS[method]):
        return 'conjugation_unavailable' if not features.available(ident, 'conjugation') else 'charge_features_unavailable'
    return None


def _fit(method: str, ids: list[str], training: dict[str, float], features: GraphFeatures,
         points: dict[str, dict], config: dict, seed: int, cache: dict[str, Fitted]) -> tuple[Fitted | None, bool]:
    if method == 'xtb' or not ids:
        return None, False
    kind = GRAPH_KINDS.get(method)
    labels = [training[ident] - points[ident]['gap_ev'] if method in XTB_METHODS else training[ident] for ident in ids]
    x = features.rows(ids, kind) if kind else None
    x_hash = sha256(x.tobytes()).hexdigest() if x is not None else None
    evidence = {'model': 'rf' if kind else 'constant_mean_offset', 'target': 'y_minus_x' if method in XTB_METHODS else 'y',
                'training_ids_sha256': hashed(ids), 'training_targets_sha256': hashed(labels),
                'training_features_sha256': x_hash, 'representation': kind, 'fit_n': len(ids), 'seed': seed if kind else None}
    key = hashed(evidence)
    if key in cache:
        return cache[key], True
    started = perf_counter()
    if kind:
        model = forest(config, seed, acquisition=False)
        model.fit(x, np.asarray(labels))
    else:
        model = mean(labels)
    fit = Fitted(model, {**evidence, 'fit_sha256': key, 'fit_seconds': perf_counter() - started})
    cache[key] = fit
    return fit, False


def _predict(method: str, fit: Fitted | None, ids: list[str], features: GraphFeatures,
             points: dict[str, dict], cache: dict) -> tuple[dict[str, tuple], float, bool]:
    if not ids:
        return {}, 0., False
    fit_key = fit.evidence['fit_sha256'] if fit else None
    key = (method, fit_key, tuple(ids))
    if key in cache:
        rows, elapsed = cache[key]
        return rows, elapsed, True
    start = perf_counter()
    kind = GRAPH_KINDS.get(method)
    predicted = fit.model.predict(features.rows(ids, kind)).tolist() if kind else [None] * len(ids)
    rows = {}
    for ident, estimate in zip(ids, predicted, strict=True):
        raw = points[ident]['gap_ev'] if method in XTB_METHODS else None
        offset = fit.model if method == 'xtb_offset' else None
        residual = estimate if method == 'xtb_delta_rf' else None
        value = raw + (offset or 0.) + (residual or 0.) if method in XTB_METHODS else estimate
        if not isfinite(value):
            raise ValueError(f'Nonfinite {method} forecast for {ident}')
        rows[ident] = value, raw, offset, residual
    elapsed = perf_counter() - start
    cache[key] = (rows, elapsed)
    return rows, elapsed, False


def _scenario(method: str, train: list[str], validation: list[str], training: dict[str, float],
              features: GraphFeatures, points: dict[str, dict], config: dict, seed: int,
              fits: dict, inferred: dict, baseline: dict | None, fallback: bool) -> tuple[dict, list[dict]]:
    available = [ident for ident in train if _required_reason(method, ident, features, points) is None] if method != 'xtb' else []
    fit, fit_reused = _fit(method, available, training, features, points, config, seed, fits)
    fit_available = method == 'xtb' or fit is not None
    reasons = {ident: _required_reason(method, ident, features, points) for ident in validation}
    if not fit_available:
        reasons = {ident: 'no_training_pairs' if method in XTB_METHODS else 'no_training_features' for ident in validation}
    native_ids = [ident for ident in validation if reasons[ident] is None]
    predicted, infer_seconds, inference_reused = _predict(method, fit, native_ids, features, points, inferred)
    if not fallback and len(native_ids) != len(validation):
        raise ValueError('Matched predictor has unavailable validation inputs')
    rows = []
    for ident in validation:
        if ident in predicted:
            value, raw, offset, residual = predicted[ident]
            status = 'native'
        else:
            if baseline is None or ident not in baseline:
                raise ValueError('Missing same-budget full RF fallback')
            value, raw, offset, residual = baseline[ident], points[ident]['gap_ev'] if method in XTB_METHODS else None, None, None
            status = 'fallback'
        rows.append({'source_record_id': ident, 'status': status, 'fallback_reason': reasons[ident],
                     'prediction_ev': value, 'raw_xtb_gap_ev': raw, 'offset_ev': offset, 'learned_residual_ev': residual})
    evidence = {'method': method, 'planned_training_n': len(train), 'planned_validation_n': len(validation),
                'available_training_n': len(available) if method != 'xtb' else None,
                'available_training_pair_n': len(available) if method in ('xtb_offset','xtb_delta_rf') else None,
                'actual_fit_n': len(available), 'training_ids': available, 'native_validation_n': len(native_ids),
                'native_validation_ids': native_ids, 'fallback_n': len(validation) - len(native_ids),
                'fit_available': fit_available, 'fit': fit.evidence if fit else None,
                'fit_reused': fit_reused, 'inference_seconds': infer_seconds, 'inference_reused': inference_reused}
    return evidence, rows


def compare(training: dict[str, float], order: list[str], validation: list[str], features: GraphFeatures,
            points: dict[str, dict], config: dict, budgets: tuple[int, ...], seed: int) -> dict:
    """Fit full and matched predictors, returning forecasts with no validation observations."""
    _check_inputs(training, order, validation, features, points, budgets)
    available = {ident for ident in features.baseline.ids if features.available(ident, 'additions') and points[ident]['gap_ev'] is not None}
    matched_validation = sorted(available & set(validation))
    evidence, forecasts, matched = [], [], {}
    cached_fits, cached_predictions = {}, {}
    with threadpool_limits(limits=1):
        for budget in budgets:
            train = sorted(order[:budget])
            matched_train = sorted(set(train) & available)
            matched[str(budget)] = {'training_ids': matched_train, 'training_ids_sha256': hashed(matched_train),
                                    'validation_ids': matched_validation, 'validation_ids_sha256': hashed(matched_validation)}
            for analysis, training_ids, validation_ids in (('full', train, sorted(validation)),
                                                            ('matched', matched_train, matched_validation)):
                if analysis == 'matched' and (not training_ids or not validation_ids):
                    for method in METHODS:
                        evidence.append({'analysis': analysis, 'budget': budget, 'method': method,
                                         'planned_training_n': len(training_ids), 'planned_validation_n': len(validation_ids),
                                         'available_training_n': len(training_ids) if method != 'xtb' else None,
                                         'available_training_pair_n': len(training_ids) if method in ('xtb_offset','xtb_delta_rf') else None,
                                         'actual_fit_n': 0, 'training_ids': [], 'native_validation_n': 0,
                                         'native_validation_ids': [], 'fallback_n': 0, 'fit_available': False, 'fit': None,
                                         'fit_reused': False, 'inference_seconds': 0., 'inference_reused': False})
                    continue
                baseline = None
                for method in METHODS:
                    detail, rows = _scenario(method, training_ids, validation_ids, training, features, points, config,
                                             seed, cached_fits, cached_predictions, baseline, fallback=analysis == 'full')
                    if method == 'rf':
                        baseline = {row['source_record_id']: row['prediction_ev'] for row in rows}
                    keys = {'analysis': analysis, 'budget': budget, 'method': method}
                    evidence.append({**keys, **detail})
                    forecasts.extend({**keys, **row} for row in rows)
    return {'evidence': evidence, 'forecasts': forecasts, 'matched': matched}
