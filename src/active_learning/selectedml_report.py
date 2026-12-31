"""M03b paired diagnostics. Evaluation joins held-out observations by ID."""
from math import isfinite
from statistics import mean
import resource
import sys

import numpy as np

from .selectedml_models import CLASSES, Result


def peak_rss() -> int:
    """Cumulative process high-water mark in bytes on Linux and macOS."""
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (1 if sys.platform == 'darwin' else 1024)


def memberships(tags: dict) -> tuple[str, ...]:
    """Three disjoint classes, plus two independent diagnostic partitions."""
    return (f"class_{tags['class_id']}",
            'fluorine' if tags['fluorine'] else 'no_fluorine',
            'n_rich_unsaturated' if tags['n_rich_unsaturated'] else 'no_n_rich_unsaturated')


def evaluate(start: int, train: list[str], observed: dict[str, float], tags: dict,
             pair: dict[str, Result]) -> tuple[list[dict], list[dict], list[dict]]:
    """Compute molecule-weighted contrasts and each class's contribution."""
    validation = sorted(observed)
    if not validation or any(not isfinite(y) or y < 0 for y in observed.values()):
        raise ValueError('Invalid validation gaps')
    family, routed = pair
    if routed != 'sml_' + family:
        raise ValueError('Unpaired methods')
    strata = [f'class_{c}' for c in CLASSES] + ['fluorine', 'no_fluorine', 'n_rich_unsaturated', 'no_n_rich_unsaturated']
    groups = {i: memberships(tags[i]) for i in train + validation}
    predictions, metrics, subgroups = [], [], []
    for method, result in pair.items():
        if result.predictions.keys() != observed.keys():
            raise ValueError('Validation membership mismatch')
        key = {'start': start, 'budget': len(train), 'method': method}
        errors = {}
        for i in validation:
            value = result.predictions[i]
            if not isfinite(value):
                raise ValueError('Invalid forecast')
            errors[i] = abs(value - observed[i])
            predictions.append({**key, 'source_record_id': i, 'class_id': tags[i]['class_id'],
                                'observed_gap_ev': observed[i], 'prediction_ev': value,
                                'absolute_error_ev': errors[i], 'fallback_reason': result.fallback.get(i, '')})
        if method == family:
            global_errors = errors
        changes = {i: errors[i] - global_errors[i] for i in validation}
        class_maes = []
        for name in strata:
            ids = [i for i in validation if name in groups[i]]
            support = sum(name in groups[i] for i in train)
            mae = mean(errors[i] for i in ids) if ids else None
            fallback = sum(i in result.fallback for i in ids)
            fit_n = None
            if name.startswith('class_'):
                if ids:
                    class_maes.append(mae)
                fit_n = (len(train) if method == family or fallback else support) if ids else 0
            subgroups.append({**key, 'group': name, 'n': len(ids), 'training_n': support, 'fit_n': fit_n,
                              'fallback_n': fallback, 'mae_ev': mae,
                              'delta_ev': mean(changes[i] for i in ids) if ids else None,
                              'contribution_ev': sum(changes[i] for i in ids) / len(validation) if ids else None})
        metrics.append({**key, 'n': len(validation), 'mae_ev': mean(errors.values()),
                        'p90_ev': float(np.percentile(list(errors.values()), 90, method='linear')),
                        'macro_mae_ev': mean(class_maes), 'delta_ev': mean(changes.values()),
                        'fallback_n': len(result.fallback), 'fit_seconds': result.fit_seconds,
                        'predict_seconds': result.predict_seconds, 'peak_rss_bytes': peak_rss()})
    return predictions, metrics, subgroups


def report(metrics: list[dict], groups: list[dict], elapsed: float, peak: int) -> str:
    """Describe routing changes over starts without inferring independent test evidence."""
    lines = [
        '# QM9 · Does chemical routing improve gap prediction?',
        '',
        'Each comparison uses the same fixed DFT budget and 863 validation molecules. '
        'Start 0 repeats M03. Two additional random training orders reuse that examined '
        'validation set. These are overlapping development samples. No final labels were used.',
        '',
        '## Paired changes in validation MAE',
        '',
        'Errors are in eV, weighted equally by molecule. Negative changes favor SelectedML (SML). '
        'Each change is SML minus global. Means and ranges summarize the three starts.',
        '',
        '| Model | Labels | Global mean | SML mean | Start 0 | Start 1 | Start 2 | Mean change | Range | Lower MAE |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    budgets = sorted({r['budget'] for r in metrics})
    by_method = {(r['method'], r['budget'], r['start']): r for r in metrics}
    strata = {(r['method'], r['budget'], r['start'], r['group']): r for r in groups}
    methods = ('krr', 'rf')
    contributions = []
    diagnostics = []
    summary = []
    for family in methods:
        sml = 'sml_' + family
        directions = []
        for b in budgets:
            global_rows = [by_method[family, b, s] for s in range(3)]
            local_rows = [by_method[sml, b, s] for s in range(3)]
            deltas = [r['delta_ev'] for r in local_rows]
            lower = sum(d < 0 for d in deltas)
            directions.append(f'{b:,} labels ({lower}/3 lower)')
            cells = ' | '.join(f'{d:+.5f}' for d in deltas)
            lines.append(f"| {family.upper()} | {b} | {mean(r['mae_ev'] for r in global_rows):.5f} | "
                         f"{mean(r['mae_ev'] for r in local_rows):.5f} | {cells} | {mean(deltas):+.5f} | "
                         f"{min(deltas):+.5f} to {max(deltas):+.5f} | {lower}/3 |")
            parts = []
            for c in CLASSES:
                rows = [strata[sml, b, s, f'class_{c}'] for s in range(3)]
                counts = '/'.join(str(r['training_n']) for r in rows)
                effect = f"{mean(r['contribution_ev'] for r in rows):+.5f}" if rows[0]['n'] else 'NA'
                parts.append(f'{effect} ({counts})')
            contributions.append(f"| {family.upper()} | {b} | " + ' | '.join(parts) + ' |')
        summary.append(f"{family.upper()} at " + ', '.join(directions) + '.')
        for method in (family, sml):
            entries = []
            for tag in ('fluorine', 'no_fluorine', 'n_rich_unsaturated', 'no_n_rich_unsaturated'):
                rows = [strata[method, max(budgets), s, tag] for s in range(3)]
                entries.append(f"{mean(r['mae_ev'] for r in rows):.4f} ({rows[0]['n']})" if rows[0]['n'] else 'NA (0)')
            diagnostics.append(f"| {method.upper()} | " + ' | '.join(entries) + ' |')

    counts = [strata['rf', budgets[0], 0, f'class_{c}']['n'] for c in CLASSES]
    smallest = min(r['training_n'] for r in groups if r['group'].startswith('class_'))
    fallback = sum(r['fallback_n'] for r in metrics)
    lines += [
        '', *summary, '',
        '## Sources of the change', '',
        'Each cell shows the mean class MAE change times its validation fraction, then '
        'the class training counts for starts 0/1/2. Contributions sum to the overall change before rounding. '
        f'Validation counts for classes 0/1/2 are {counts[0]}/{counts[1]}/{counts[2]}.',
        '',
        '| Model | Labels | 0 · aromatic or carbonyl with exceptions | 1 · remaining unsaturated and exceptions | 2 · saturated |',
        '|---|---:|---:|---:|---:|', *contributions, '',
        f'The smallest class had {smallest} training labels. With fewer than five, SML uses the same-budget '
        f'global prediction. Across both families, budgets and starts, {fallback} predictions used fallback.',
        '',
        '## Difficult subsets at 1,200 labels', '',
        'Mean MAE over starts (validation count). Compare each tagged group with its complement. '
        'N-rich unsaturated means at least two nitrogen atoms and a double, triple or aromatic bond. '
        'Groups can overlap. Small samples, especially fluorinated molecules, cannot isolate chemical effects.',
        '',
        '| Model | F present | No F | N-rich unsaturated | Remaining |',
        '|---|---:|---:|---:|---:|', *diagnostics, '',
        '## Decision and costs', '',
        'Keep the global RF default. Even a consistent within-family gain here needs independent '
        'confirmation before maintaining three specialist models. KRR uses binary Morgan Tanimoto '
        'with a training-only mean and fixed ridge 0.01. RF also uses 28 descriptors. These '
        'input-SMILES rules transfer the [SelectedML idea](https://doi.org/10.1039/D2MA00742H) '
        'to this protocol. They are distinct from M02 carbonyl tags. No acquisition rule was tested.',
        '',
        f'Elapsed time through table generation was {elapsed:.2f} s. Process peak RSS through that point '
        f'was {peak / 2**20:.1f} MiB. Row peaks are cumulative high-water marks. Fit and prediction times '
        'exclude common input preparation. Fallback charges the global fit once and prorates batch inference.',
        '',
        '| Model | Mean fit seconds at 1,200 | Mean prediction seconds at 1,200 |',
        '|---|---:|---:|',
    ]
    for method in ('rf', 'sml_rf', 'krr', 'sml_krr'):
        rows = [by_method[method, max(budgets), s] for s in range(3)]
        lines.append(f"| {method.upper()} | {mean(r['fit_seconds'] for r in rows):.4f} | "
                     f"{mean(r['predict_seconds'] for r in rows):.4f} |")
    lines += ['', '[Metrics, P90 and macro MAE](metrics.csv) · [Class and diagnostic tables](groups.csv) · '
              '[Predictions](predictions.csv) · [Provenance](manifest.json)', '']
    return '\n'.join(lines)
