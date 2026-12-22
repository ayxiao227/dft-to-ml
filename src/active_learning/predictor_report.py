"""Scale M03 after the timing trial and report paired predictions and cold costs."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import resource
from statistics import mean
import sys
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.qm9 import PROTOCOL
from .artifacts import atomic_write, file_hash
from .config import canonical, hashed
from .diversity_pilot import csv_bytes, requested_labels
from .evaluation import metrics
from .predictor_comparison import FOREST_SEED, PROJECT, Membership
from .predictor_features import GraphFeatures
from .predictor_models import METHODS, XTB_METHODS, compare
from .xtb import Engine, load_record, measure, save_record

NAMES = {'rf': 'RF', 'rf_conjugation': 'RF + conjugation', 'rf_all': 'RF + all additions',
         'xtb': 'Raw xTB', 'xtb_offset': 'xTB + offset', 'xtb_delta_rf': 'xTB + ΔRF'}
TAGS = ('conjugated carbonyl', 'other carbonyl', 'no carbonyl', 'fluorine', 'conjugated')
ARTIFACTS = ('config.json','ids.json','trial.json','qm9_labels.json','feature_records.json','forecasts.json',
             'matched_ids.json','xtb_records.json','predictions.csv','metrics.csv','subgroups.csv','failures.csv',
             'failure_summary.csv','examples.csv','mae_by_budget.png','mae_by_compute.png','resources.json','report.md')


def _python_rss() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (1 if sys.platform == 'darwin' else 1024)


def _csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    atomic_write(path, csv_bytes(rows, fields if fields is not None else list(rows[0])))


def _members(membership: Membership, detail: dict) -> tuple[list[str], list[str]]:
    budget = detail['budget']
    if detail['analysis'] == 'full':
        return membership.order[:budget], membership.validation
    return detail['matched']['training_ids'], detail['matched']['validation_ids']


def cold_cost(detail: dict, train: list[str], validation: list[str], graph: dict, points: dict,
              validation_rows: list[dict], baseline: dict) -> dict:
    """Charge original per-stage timings once per required ID in this standalone scenario."""
    method = detail['method']
    planned = set(train) | set(validation)
    fallback = {row['source_record_id'] for row in validation_rows if row['status'] == 'fallback'}
    native = set(detail['native_validation_ids'])
    base_ids = set()
    if method.startswith('rf'):
        base_ids.update(planned)
    if method == 'xtb_delta_rf':
        base_ids.update(set(detail['training_ids']) | native)
    if fallback:
        base_ids.update(set(train) | fallback)
    conjugation_ids = planned if method in ('rf_conjugation','rf_all') else set()
    added_ids = {ident for ident in planned if graph[ident]['conjugation'] is not None} if method == 'rf_all' else set()
    xtb_ids = (set(validation) if method == 'xtb' else planned) if method in XTB_METHODS else set()

    def processing(ids: set[str]) -> tuple[float, float, float]:
        graph_time = sum(graph[ident]['baseline_seconds'] for ident in sorted(base_ids & ids))
        graph_time += sum(graph[ident]['conjugation_seconds'] for ident in sorted(conjugation_ids & ids))
        graph_time += sum(graph[ident]['additions_seconds'] for ident in sorted(added_ids & ids))
        return (graph_time, sum(points[ident]['embedding_seconds'] for ident in sorted(xtb_ids & ids)),
                sum(points[ident]['xtb_seconds'] for ident in sorted(xtb_ids & ids)))

    graph_seconds, embed_seconds, engine_seconds = processing(planned)
    training = detail['fit']['fit_seconds'] if detail['fit'] else 0.
    inference = detail['inference_seconds']
    fallback_fit = baseline['fit']['fit_seconds'] if fallback else 0.
    # The benchmark computes all baseline validation forecasts in one batch.
    fallback_inference = baseline['inference_seconds'] * len(fallback) / len(validation) if fallback else 0.
    validation_compute = sum(processing(set(validation))) + inference + fallback_inference
    return {'graph_seconds': graph_seconds, 'embedding_seconds': embed_seconds, 'xtb_seconds': engine_seconds,
            'fit_seconds': training, 'inference_seconds': inference, 'fallback_fit_seconds': fallback_fit,
            'fallback_inference_seconds': fallback_inference,
            'cold_total_seconds': graph_seconds + embed_seconds + engine_seconds + training + inference + fallback_fit + fallback_inference,
            'uncached_seconds_per_new_molecule': validation_compute / len(validation) if validation else None,
            'xtb_attempted_n': sum(points[ident]['xtb_key'] is not None for ident in xtb_ids),
            'embedding_attempted_n': len(xtb_ids)}


def _sealed_labels(output: Path, config: dict, membership: Membership) -> dict:
    path = output / 'qm9_labels.json'
    identity = {'source_sha256': config['source']['sha256'], 'input_sha256': hashed(membership.inputs),
                'units': 'eV', 'provenance': 'publisher_qm9', 'protocol': PROTOCOL}
    if path.exists():
        result = load_record(path)
        if result['identity'] != identity:
            raise ValueError('Cached QM9 labels differ from the pinned source or inputs')
    else:
        values = requested_labels(Path(config['source']['path']), membership.inputs)
        result = {'identity': identity, 'training': {ident: values[ident] for ident in membership.order[:membership.budgets[-1]]},
                  'validation': {ident: values[ident] for ident in membership.validation}}
        save_record(path, result)
    if (set(result['training']) != set(membership.order[:membership.budgets[-1]]) or set(result['validation']) != set(membership.validation) or
            any(not math.isfinite(value) or value < 0. for role in ('training','validation') for value in result[role].values())):
        raise ValueError('Cached QM9 training or validation gap membership differs')
    return result


def _graph_evidence(output: Path, features: GraphFeatures) -> dict:
    path = output / 'feature_records.json'
    fingerprint = sha256(features.baseline.x.tobytes()).hexdigest()
    identity = {'matrix_sha256': fingerprint, 'ids_sha256': hashed(features.baseline.ids),
                'settings_sha256': features.baseline.settings_hash}
    if not path.exists():
        save_record(path, {'identity': identity, 'records': features.details})
    saved = load_record(path)
    def untimed(rows: dict) -> dict:
        return {ident: {k: v for k, v in row.items() if not k.endswith('_seconds')} for ident,row in rows.items()}
    if saved['identity'] != identity or untimed(saved['records']) != untimed(features.details):
        raise ValueError('Saved graph feature evidence differs')
    return saved['records']


def evaluate_forecasts(results: dict, observed: dict[str, float], membership: Membership, graph: dict,
                       points: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """Open validation observations only after fitting and compare by unique held-out ID."""
    evidence = {(row['analysis'], row['budget'], row['method']): row for row in results['evidence']}
    expected = {(analysis, budget, method) for analysis in ('full','matched') for budget in membership.budgets for method in METHODS}
    if len(evidence) != len(results['evidence']) or set(evidence) != expected or observed.keys() != set(membership.validation):
        raise ValueError('Saved predictor evidence or validation membership differs')
    index = {key: {} for key in evidence}
    rows = []
    for forecast in results['forecasts']:
        key = forecast['analysis'], forecast['budget'], forecast['method']
        ident = forecast['source_record_id']
        if key not in index or ident in index[key] or ident not in observed:
            raise ValueError('Duplicate or unexpected held-out forecast')
        residual = forecast['prediction_ev'] - observed[ident]
        row = {**forecast, 'split': 'm02_grouped_validation', 'seed': 42, 'input_smiles': membership.inputs[ident],
               'observed_gap_ev': observed[ident], 'signed_residual_ev': residual, 'absolute_error_ev': abs(residual)}
        rows.append(row)
        index[key][ident] = row
    metrics_rows, subgroups = [], []
    for key, detail in evidence.items():
        analysis, budget, method = key
        control = index[analysis,budget,'rf']
        offset = index[analysis,budget,'xtb_offset']
        predictions = index[key]
        matched = results['matched'][str(budget)]
        train, validation = _members(membership, {**detail, 'matched': matched})
        expected_ids = set(validation) if train and validation else set()
        if predictions.keys() != expected_ids or predictions.keys() != control.keys() or predictions.keys() != offset.keys():
            raise ValueError('Missing paired validation predictions')
        if (any(predictions[ident]['observed_gap_ev'] != control[ident]['observed_gap_ev'] or
                predictions[ident]['observed_gap_ev'] != offset[ident]['observed_gap_ev'] for ident in predictions) or
                any(row['status'] not in ('native','fallback') for row in predictions.values()) or
                {ident for ident, row in predictions.items() if row['status']=='native'} != set(detail['native_validation_ids'])):
            raise ValueError('Paired observations or prediction coverage changed')
        ids = sorted(predictions)
        summary = (metrics([observed[i] for i in ids], [predictions[i]['prediction_ev'] for i in ids]) if ids else
                   dict.fromkeys(['MAE_eV','RMSE_eV','R2','R2_reason','median_AE_eV','P90_AE_eV']))
        differences = _paired_difference(predictions, control, ids)
        delta_offset = _paired_difference(predictions, offset, ids) if method == 'xtb_delta_rf' else None
        numbers = {key: val for key, val in detail.items() if not isinstance(val, (list, dict)) and key != 'fit'}
        cost = cold_cost(detail, train if ids else [], validation if ids else [], graph, points,
                         list(predictions.values()), evidence[analysis,budget,'rf'])
        metrics_rows.append({**numbers, 'split': 'm02_grouped_validation', 'seed': 42, 'n': len(ids), **summary,
                             'paired_mae_vs_rf_ev': differences, 'paired_mae_vs_offset_ev': delta_offset,
                             'native_coverage': detail['native_validation_n']/len(validation) if validation else None,
                             'training_ids_sha256': hashed(detail['training_ids']), 'validation_ids_sha256': hashed(ids),
                             **cost})
        for tag in TAGS:
            subset = [ident for ident in ids if _has_tag(graph[ident], tag)]
            planned_n = sum(_has_tag(graph[ident], tag) for ident in membership.validation)
            errors = [predictions[ident]['absolute_error_ev'] for ident in subset]
            native_n = sum(predictions[ident]['status']=='native' for ident in subset)
            subgroups.append({'analysis': analysis, 'budget': budget, 'method': method, 'subgroup': tag,
                              'planned_validation_n': planned_n, 'n': len(subset), 'native_n': native_n,
                              'native_coverage': native_n/len(subset) if subset else None,
                              'MAE_eV': mean(errors) if errors else None,
                              'paired_mae_vs_rf_ev': _paired_difference(predictions, control, subset),
                              'paired_mae_vs_rf_conjugation_ev': _paired_difference(predictions, index[analysis,budget,'rf_conjugation'], subset)
                              if method == 'rf_all' else None})
        if method == 'rf_all':
            metrics_rows[-1]['paired_mae_vs_rf_conjugation_ev'] = _paired_difference(predictions, index[analysis,budget,'rf_conjugation'], ids)
        else:
            metrics_rows[-1]['paired_mae_vs_rf_conjugation_ev'] = None
    return rows, metrics_rows, subgroups


def _paired_difference(first: dict, reference: dict, ids: list[str]) -> float | None:
    return mean(first[ident]['absolute_error_ev'] - reference[ident]['absolute_error_ev'] for ident in ids) if ids else None


def _has_tag(row: dict, tag: str) -> bool:
    return bool(row[tag]) if tag in ('fluorine','conjugated') else row['carbonyl_class'] == tag


def _failure_tables(membership: Membership, graph: dict, points: dict) -> tuple[list[dict], list[dict]]:
    rows = []
    for ident in sorted(membership.inputs):
        graph_row, point = graph[ident], points[ident]
        stages = [('conjugation', graph_row['conjugation_failure']), ('charges', graph_row['additions_failure']),
                  ('embedding', point['embedding_status'] if point['embedding_status'] != 'ok' else None),
                  ('xtb', (point['failure_reason'] or point['xtb_status']) if point['xtb_status'] != 'ok' else None)]
        for stage, failure in stages:
            if failure is not None:
                rows.append({'source_record_id': ident, 'role': 'validation' if ident in membership.validation else 'training',
                             'stage': stage, 'cause': failure, **{key: graph_row[key] for key in
                             ('carbonyl_class','fluorine','conjugated')}})
    counts = Counter((row['role'], row['stage'], row['cause'], tag) for row in rows for tag in TAGS if _has_tag(row, tag))
    summary = [{'role': role, 'stage': stage, 'cause': cause, 'subgroup': tag, 'count': count}
               for (role, stage, cause, tag), count in sorted(counts.items())]
    return rows, summary


def _examples(rows: list[dict], graph: dict, maximum: int) -> list[dict]:
    selected = {(row['method'],row['source_record_id']): row for row in rows if row['analysis']=='full' and row['budget']==maximum}
    potential = []
    for (method, ident), row in selected.items():
        if method != 'xtb_delta_rf' or row['status'] != 'native':
            continue
        baseline = selected['rf',ident]
        offset = selected['xtb_offset',ident]
        potential.append({'source_record_id': ident, 'input_smiles': row['input_smiles'],
                          **{tag: graph[ident][tag] for tag in ('carbonyl_class','fluorine','conjugated')},
                          'observed_gap_ev': row['observed_gap_ev'], 'raw_xtb_gap_ev': row['raw_xtb_gap_ev'],
                          'offset_prediction_ev': offset['prediction_ev'] if offset['status']=='native' else None,
                          'rf_prediction_ev': baseline['prediction_ev'], 'corrected_prediction_ev': row['prediction_ev'],
                          'signed_change_absolute_error_ev': row['absolute_error_ev'] - baseline['absolute_error_ev']})
    candidates = []
    for name, direction in [('largest improvement', 1), ('largest worsening', -1)]:
        cases = [row for row in potential if direction * row['signed_change_absolute_error_ev'] < 0]
        if cases:
            choice = min(cases, key=lambda row: (direction * row['signed_change_absolute_error_ev'],row['source_record_id']))
            candidates.append({'example': name, **choice})
    return candidates


def _plot(output: Path, rows: list[dict], name: str, x: str, xlabel: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11,4), layout='constrained', sharey=True)
    for axis, analysis in zip(axes, ('full','matched'), strict=True):
        for method in METHODS:
            selected = sorted((row for row in rows if row['analysis']==analysis and row['method']==method and row['n']),
                              key=lambda row: row['budget'])
            if selected:
                axis.plot([row[x] for row in selected], [row['MAE_eV'] for row in selected], 'o-', label=NAMES[method])
        axis.set(xlabel=xlabel, ylabel='Validation MAE (eV)', title='Full cohort' if analysis=='full' else 'Matched successes')
        if axis.lines:
            axis.legend(fontsize=8)
    staged = BytesIO()
    fig.savefig(staged, dpi=150, format='png')
    plt.close(fig)
    atomic_write(output / name, staged.getvalue())


def _signed(value: float | None) -> str:
    return f'{value:+.6f}' if value is not None else 'Unavailable'


def _report(output: Path, membership: Membership, summaries: list[dict], failures: list[dict],
            examples: list[dict], graph: dict, resources: dict, trial: dict) -> Path:
    lines = ['# QM9 predictor comparison', '',
             'Six methods predict the gas-phase B3LYP/6-31G(2df,p) orbital gap on the same previously examined '
             'M02 validation split. The full analysis includes failed input attempts and uses the same-budget '
             'direct RF as fallback. The matched analysis refits every learned predictor on the same successful '
             'training IDs and compares the same successful validation IDs.', '',
             f"The timing trial yielded {trial['successful']} successful xTB gaps from {trial['attempted']} molecules "
             f"at {trial['mean_seconds_per_molecule']:.6f} seconds per input. Its initial projection for the whole union was "
             f"{trial['projected_union_seconds']:.3f} seconds. [Timing trial](trial.json)", '',
             '## Paired validation errors', '',
             '| Analysis | Budget | Method | n | MAE (eV) | ΔMAE vs RF (eV) | ΔMAE vs offset (eV) | Cold seconds |',
             '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |']
    for row in summaries:
        mae = f"{row['MAE_eV']:.6f}" if row['n'] else 'Unavailable'
        lines.append(f"| {row['analysis']} | {row['budget']} | {NAMES[row['method']]} | {row['n']} | {mae} | "
                     f"{_signed(row['paired_mae_vs_rf_ev'])} | {_signed(row['paired_mae_vs_offset_ev'])} | "
                     f"{row['cold_total_seconds']:.3f} |")
    lines.extend(['', 'Negative paired differences favor the first predictor. The following conclusions use the exact paired differences.', ''])
    for budget in membership.budgets:
        delta = {row['analysis']: row for row in summaries if row['budget']==budget and row['method']=='xtb_delta_rf'}
        outcomes = []
        for analysis in ('full','matched'):
            row = delta[analysis]
            d_rf, d_offset = row['paired_mae_vs_rf_ev'], row['paired_mae_vs_offset_ev']
            label = 'Full' if analysis == 'full' else 'Matched'
            if not row['fit_available'] or d_rf is None or d_offset is None:
                outcomes.append(f'{label} comparison unavailable')
            else:
                outcomes.append(f"{label} ΔRF {'beats' if d_rf < 0 and d_offset < 0 else 'does not beat'} both controls "
                                f"({_signed(d_rf)} eV vs RF, {_signed(d_offset)} eV vs offset)")
        lines.append(f"- {budget:,} labels. {outcomes[0]}. {outcomes[1]}.")
    f_ids = [ident for ident in membership.validation if graph[ident]['fluorine']]
    conj = sum(graph[ident]['conjugated'] for ident in membership.validation)
    overlap = sum(graph[ident]['conjugated'] for ident in f_ids)
    lines.extend(['', f'There are {len(f_ids)} validation molecules with fluorine and {conj} with conjugated bonds. '
                  f'The subsets share {overlap} molecules. Small counts and overlap limit isolation of the fluorine effect. '
                  'The subgroup table also reports the incremental difference between the two augmented RFs. '
                  '[Subgroup metrics and coverage](subgroups.csv)', '', '## Compute and coverage', '',
                  f"This invocation took {resources['wall_seconds']:.3f} seconds and reused "
                  f"{resources['xtb_cache_hits']} cached xTB attempts. The ledger retains {len(failures)} stage outcomes for failures and skips. "
                  '[Failure ledger](failures.csv) · [Failure summaries](failure_summary.csv) · [Resources](resources.json)', '',
                  'Standalone cold costs use original per-ID graph, embedding and engine times, plus training and '
                  'inference. Each required molecule is charged once, including failures and any trial entries it uses. '
                  'Raw xTB requires prediction-side gaps only. Cached work reduces this invocation’s elapsed time. '
                  'Matched costs condition on the frozen success membership. The full analysis and attempt ledger '
                  'record the screening work required to establish that membership.', '',
                  'Fallback includes the full RF fit and its shared batch inference time prorated by the number '
                  'of fallback IDs. Uncached seconds per new molecule use prediction-side processing and inference '
                  'per attempted validation input. They exclude fitting, input verification, archive parsing, plotting '
                  'and cache I/O. Retrospective QM9 labels have no measured DFT cost here. Python and child RSS maxima '
                  'are separate process measurements and may occur at different times.', '',
                  'When small differences offer little benefit for the measured cost, the simpler method has the '
                  'operational advantage of fewer inputs or fits. The tables give the exact trade-offs on this split.', '',
                  '![Validation MAE versus training labels](mae_by_budget.png)', '',
                  '![Validation MAE versus standalone cold seconds](mae_by_compute.png)', '',
                  '## Corrected examples at the largest training budget', ''])
    for direction in ('largest improvement','largest worsening'):
        row = next((candidate for candidate in examples if candidate['example']==direction), None)
        if not row:
            lines.append(f'- No case for {direction} among native ΔRF predictions.')
        else:
            offset = row['offset_prediction_ev']
            offset_text = f'{offset:.6f}' if offset is not None else 'unavailable'
            lines.append(f"- {direction.capitalize()}. {row['source_record_id']} `{row['input_smiles']}`, {row['carbonyl_class']}, "
                         f"fluorine {'present' if row['fluorine'] else 'absent'}, conjugation {'present' if row['conjugated'] else 'absent'}. "
                         f"Observed {row['observed_gap_ev']:.6f} eV, raw xTB {row['raw_xtb_gap_ev']:.6f} eV, offset {offset_text} eV, "
                         f"RF {row['rf_prediction_ev']:.6f} eV and ΔRF {row['corrected_prediction_ev']:.6f} eV. "
                         f"Absolute error changed by {_signed(row['signed_change_absolute_error_ev'])} eV.")
    lines.extend(['', 'This single examined split gives descriptive comparisons. It cannot isolate geometric or '
                  'chemical causes, establish DFT savings or validate generalization beyond QM9. The optional graph '
                  'neural network did not run.', '',
                  '[Predictions](predictions.csv) · [Metrics](metrics.csv) · [Examples](examples.csv) · '
                  '[Feature evidence](feature_records.json) · [xTB evidence](xtb_records.json) · '
                  '[Matched IDs](matched_ids.json) · [Inputs and settings](config.json) · '
                  '[Frozen memberships](ids.json) · [Artifact hashes](manifest.json)', ''])
    path = output / 'report.md'
    atomic_write(path, '\n'.join(lines).encode())
    return path


def scale_and_report(output: Path, cache: Path, config: dict, metadata: dict, membership: Membership,
                     features: GraphFeatures, engine: Engine, trial_rows: list[dict], started: float) -> dict:
    """Verify or finish remaining single points and persist forecasts before reading evaluation labels."""
    manifest_path = output / 'manifest.json'
    completed = load_record(manifest_path) if manifest_path.exists() else None
    if completed:
        if completed.get('version') != metadata['version'] or set(completed.get('files', {})) != set(ARTIFACTS):
            raise ValueError('Broken M03 output manifest')
        for name, digest in completed['files'].items():
            if not (output / name).is_file() or file_hash(output / name) != digest:
                raise ValueError(f'Missing or changed M03 output artifact: {name}')
    point_rows = {row['source_record_id']: row for row in trial_rows}
    remaining = [ident for ident in [*membership.order[:membership.budgets[-1]], *membership.validation] if ident not in point_rows]
    previous_points = None
    if completed:
        previous_points = json.loads((output/'xtb_records.json').read_text())
    for ident in remaining:
        if previous_points:
            expected = previous_points[ident]
            if not (cache/'embedding'/f"{expected['embedding_key']}.json").is_file() or (
                    expected['xtb_key'] and not (cache/'singlepoints'/f"{expected['xtb_key']}.json").is_file()):
                raise ValueError(f'Missing M03 single-point cache evidence for {ident}')
        row = measure(cache, engine, ident, membership.inputs[ident])
        if row['xtb_status'] == 'contract_error':
            raise ValueError(f"M03 xTB result rejected for {ident}: {row['failure_reason']}")
        point_rows[ident] = row
    if completed:
        stable = lambda rows: {ident: {key: val for key,val in row.items() if not key.endswith('_cache_hit')}
                               for ident,row in rows.items()}
        if stable(previous_points) != stable(point_rows):
            raise ValueError('Completed M03 outputs do not match the verified single-point cache')
        return {**completed['result'], 'report': str(output/'report.md'), 'manifest': str(manifest_path),
                'trial': str(output/'trial.json'), 'cache': str(cache), 'reused': True}
    graph = _graph_evidence(output, features)
    labels = _sealed_labels(output, config, membership)
    identity = {'config_sha256': hashed(metadata), 'features_sha256': file_hash(output/'feature_records.json'),
                'training_labels_sha256': hashed(labels['training']),
                'points_sha256': hashed({ident: (row['embedding_sha256'], row['xtb_sha256']) for ident,row in point_rows.items()}),
                'model_code_sha256': file_hash(Path(compare.__code__.co_filename))}
    forecast_path = output/'forecasts.json'
    if not forecast_path.exists():
        result = compare(labels['training'], membership.order, membership.validation, features, point_rows,
                         config, membership.budgets, FOREST_SEED)
        save_record(forecast_path, {'identity': identity, 'results': result, 'python_peak_rss_bytes': _python_rss()})
    saved = load_record(forecast_path)
    if saved['identity'] != identity:
        raise ValueError('Saved forecasts do not match the verified training and compute inputs')
    predictions, summary, subgroups = evaluate_forecasts(saved['results'], labels['validation'], membership, graph, point_rows)
    failures, failure_summary = _failure_tables(membership, graph, point_rows)
    examples = _examples(predictions, graph, membership.budgets[-1])
    _plot(output, summary, 'mae_by_budget.png', 'budget', 'Planned training labels')
    _plot(output, summary, 'mae_by_compute.png', 'cold_total_seconds', 'Standalone cold seconds')
    atomic_write(output/'matched_ids.json', canonical(saved['results']['matched']).encode())
    atomic_write(output/'xtb_records.json', canonical(point_rows).encode())
    _csv(output/'predictions.csv', predictions)
    _csv(output/'subgroups.csv', subgroups)
    _csv(output/'failures.csv', failures, ['source_record_id','role','stage','cause','carbonyl_class','fluorine','conjugated'])
    _csv(output/'failure_summary.csv', failure_summary, ['role','stage','cause','subgroup','count'])
    _csv(output/'examples.csv', examples, ['example','source_record_id','input_smiles','carbonyl_class','fluorine','conjugated',
         'observed_gap_ev','raw_xtb_gap_ev','offset_prediction_ev','rf_prediction_ev','corrected_prediction_ev','signed_change_absolute_error_ev'])
    resources = {'wall_seconds': perf_counter() - started, 'python_peak_rss_bytes': max(_python_rss(), saved['python_peak_rss_bytes']),
                 'engine_child_peak_rss_bytes': max(row['child_peak_rss_bytes'] for row in point_rows.values()),
                 'xtb_cache_hits': sum(row['xtb_cache_hit'] for row in point_rows.values()),
                 'embedding_cache_hits': sum(row['embedding_cache_hit'] for row in point_rows.values()),
                 'geometry_original_seconds': sum(row['embedding_seconds'] for row in point_rows.values()),
                 'xtb_original_seconds': sum(row['xtb_seconds'] for row in point_rows.values()),
                 'rss_scope': 'Python peak across saved fit and this invocation; max original child RSS among cached and new xTB attempts. Peaks are not summed.',
                 'time_scope': 'Invocation through CSV and figure production, excluding final report and manifest publication.'}
    for row in summary:
        row.update(wall_seconds=resources['wall_seconds'], python_peak_rss_bytes=resources['python_peak_rss_bytes'],
                   engine_child_peak_rss_bytes=resources['engine_child_peak_rss_bytes'])
    _csv(output/'metrics.csv', summary)
    atomic_write(output/'resources.json', canonical(resources).encode())
    report = _report(output, membership, summary, failures, examples, graph, resources, load_record(output/'trial.json'))
    source_files = ('predictor_comparison.py','predictor_features.py','predictor_models.py','predictor_report.py','xtb.py','features.py','models.py')
    result = {'metric_rows': len(summary), 'prediction_rows': len(predictions)}
    save_record(manifest_path, {'version': metadata['version'], 'uv_lock_sha256': metadata['uv_lock_sha256'],
                'code_sha256': {name: file_hash(PROJECT/'src/active_learning'/name) for name in source_files},
                'files': {name: file_hash(output/name) for name in ARTIFACTS}, 'result': result})
    return {**result, 'report': str(report), 'manifest': str(manifest_path), 'trial': str(output/'trial.json'),
            'cache': str(cache), 'reused': False}
