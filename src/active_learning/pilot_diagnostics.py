"""Analyse the completed diversity pilot without reading labels or fitting models."""
from collections.abc import Mapping, Sequence
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import mean

import numpy as np

from src.descriptors import input_features
from .acquisition import distances
from .artifacts import atomic_write
from .diversity_pilot import ARMS, Population, csv_bytes
from .features import CandidateFeatures

CARBONYL_CLASSES = ('conjugated carbonyl', 'other carbonyl', 'no carbonyl')
TAGS = (*CARBONYL_CLASSES, 'aromatic', 'ring')
CONTRASTS = (('D', 'C'), ('C', 'B'), ('D', 'A'), ('D', 'B'))


def chemistry_tags(smiles: str) -> tuple[str, ...]:
    """Classify carbonyls exclusively and record overlapping aromatic and ring tags."""
    descriptors, mol = input_features(smiles)
    if descriptors['n_conj_carbonyl_v2'] > 0:
        carbonyl = CARBONYL_CLASSES[0]
    elif descriptors['n_carbonyl'] > 0:
        carbonyl = CARBONYL_CLASSES[1]
    else:
        carbonyl = CARBONYL_CLASSES[2]
    tags = [carbonyl]
    if any(atom.GetIsAromatic() for atom in mol.GetAtoms()):
        tags.append('aromatic')
    if mol.GetRingInfo().NumRings():
        tags.append('ring')
    return tuple(tags)


def paired_validation(rows: Sequence[dict], inputs: Mapping[str, str], arms: Sequence[str]) -> dict[str, dict[str, dict]]:
    """Join rows on fixed input identities and require the same observation in each arm."""
    if not inputs or not arms:
        raise ValueError('Empty pilot validation membership')
    paired = {arm: {} for arm in arms}
    for row in rows:
        arm, ident = row['arm'], row['source_record_id']
        if arm not in paired or ident in paired[arm] or ident not in inputs or inputs[ident] != row['input_smiles']:
            raise ValueError('Duplicate or mismatched pilot validation row')
        observed, predicted, residual, error, sd = (row[key] for key in (
            'observed_gap_ev', 'predicted_gap_ev', 'residual_ev', 'absolute_error_ev', 'uncertainty_ev'))
        if (row['evaluator'] != 'committee' or not all(isfinite(v) for v in (observed, predicted, residual, error, sd))
                or observed < 0 or sd < 0 or residual != predicted - observed or error != abs(residual)):
            raise ValueError('Invalid saved pilot validation prediction')
        paired[arm][ident] = row
    for arm in arms:
        if paired[arm].keys() != inputs.keys():
            raise ValueError('Missing pilot validation rows')
        if any(paired[arm][ident]['observed_gap_ev'] != paired[arms[0]][ident]['observed_gap_ev'] for ident in inputs):
            raise ValueError('Mismatched observed pilot validation labels')
    return paired


def _summary(rows: Sequence[dict]) -> dict:
    errors = [row['absolute_error_ev'] for row in rows]
    return {'n': len(rows), 'MAE_eV': mean(errors) if errors else None,
            'mean_signed_residual_ev': mean(row['residual_ev'] for row in rows) if rows else None,
            'P90_AE_eV': float(np.quantile(errors, .9, method='linear')) if errors else None}


def _contrast(paired: dict[str, dict[str, dict]], first: str, second: str, ids: Sequence[str]) -> dict:
    left = [paired[first][ident]['absolute_error_ev'] for ident in ids]
    right = [paired[second][ident]['absolute_error_ev'] for ident in ids]
    return {'first': first, 'second': second, 'n': len(ids), 'first_MAE_eV': mean(left) if left else None,
            'second_MAE_eV': mean(right) if right else None,
            'delta_MAE_eV': mean(a - b for a, b in zip(left, right)) if left else None}


def error_diagnostics(paired: dict[str, dict[str, dict]], tags: Mapping[str, tuple[str, ...]]) -> dict[str, list[dict]]:
    """Summarize exact matched errors, subgroup contributions and uncertainty bins."""
    ids = sorted(tags)
    if any(sum(tag in tags[ident] for tag in CARBONYL_CLASSES) != 1 for ident in ids):
        raise ValueError('Validation carbonyl classes must be exhaustive and exclusive')
    by_tag = {tag: [ident for ident in ids if tag in tags[ident]] for tag in TAGS}
    subgroups, contributions, quintiles, worst = [], [], [], []
    for arm, by_id in paired.items():
        budget = by_id[ids[0]]['budget']
        info = {'arm': arm, 'budget': budget, 'evaluator': 'committee'}
        for tag, members in by_tag.items():
            subgroups.append({**info, 'subgroup': tag, **_summary([by_id[ident] for ident in members])})
        ranked = sorted(by_id.values(), key=lambda row: (row['uncertainty_ev'], row['source_record_id']))
        quota, extra = divmod(len(ranked), 5)
        start = 0
        for bin_number in range(1, 6):
            stop = start + quota + (bin_number <= extra)
            rows = ranked[start:stop]
            quintiles.append({**info, 'quintile': bin_number,
                              'mean_uncertainty_ev': mean(row['uncertainty_ev'] for row in rows) if rows else None,
                              **_summary(rows)})
            start = stop
        lowest = ranked[:quota + (extra > 0)]
        for scope, rows in [('all', ranked), ('lowest_sd_fifth', lowest)]:
            largest = sorted(rows, key=lambda row: (-row['absolute_error_ev'], row['source_record_id']))[:10]
            worst.extend({'scope': scope, 'error_rank': rank, 'carbonyl_class': tags[row['source_record_id']][0], **row}
                         for rank, row in enumerate(largest, 1))
    for first, second in (*CONTRASTS, *((arm, 'start') for arm in ARMS)):
        overall = _contrast(paired, first, second, ids)
        weighted = []
        for tag in CARBONYL_CLASSES:
            result = _contrast(paired, first, second, by_tag[tag])
            fraction = result['n'] / len(ids)
            contribution = (result['delta_MAE_eV'] or 0.) * fraction
            contributions.append({**result, 'subgroup': tag, 'validation_fraction': fraction,
                                  'contribution_eV': contribution, 'overall_delta_MAE_eV': overall['delta_MAE_eV']})
            weighted.append(contribution)
        if not isclose(sum(weighted), overall['delta_MAE_eV'], rel_tol=0., abs_tol=1e-12):
            raise ValueError('Carbonyl contributions do not sum to the paired difference')
    return {'contrasts': [_contrast(paired, first, second, ids) for first, second in CONTRASTS],
            'subgroups': subgroups, 'subgroup_contributions': contributions, 'quintiles': quintiles,
            'worst_predictions': worst}


def nearest_neighbors(features: CandidateFeatures, query_ids: Sequence[str], reference_ids: Sequence[str],
                      chunk_size: int) -> dict[str, tuple[str, float]]:
    """Find the exact nearest binary Tanimoto match, excluding only the same ID."""
    references = sorted(reference_ids)
    if not query_ids or not references or len(references) != len(set(references)) or len(query_ids) != len(set(query_ids)):
        raise ValueError('Neighbor analysis requires nonempty, unique ID sets')
    points = features.fingerprints(references)
    ordering = {ident: index for index, ident in enumerate(references)}
    output = {}
    for ident in query_ids:
        distance = distances(points, features.rows([ident], binary=True)[0], chunk_size)
        if ident in ordering:
            distance[ordering[ident]] = np.inf
        index = int(distance.argmin())
        if not isfinite(distance[index]):
            raise ValueError('Neighbor analysis requires at least one distinct reference')
        output[ident] = references[index], 1. - float(distance[index])
    return output


def similarity_diagnostics(features: CandidateFeatures, initial: list[str], batches: dict[str, list[str]],
                           validation: list[str], chunk_size: int) -> tuple[list[dict], list[dict], dict]:
    """Separate intra-batch similarity, novelty to the start and validation coverage."""
    before = nearest_neighbors(features, validation, initial, chunk_size)
    before_mean = mean(similarity for _, similarity in before.values())
    coverage, neighbors, after_by_arm = [], [], {}

    def record(arm: str, scope: str, matches: dict[str, tuple[str, float]]) -> None:
        neighbors.extend({'arm': arm, 'scope': scope, 'source_record_id': ident, 'nearest_id': nearest,
                          'tanimoto_similarity': similarity} for ident, (nearest, similarity) in matches.items())

    record('start', 'validation_before', before)
    for arm, picks in batches.items():
        prior = nearest_neighbors(features, picks, initial, chunk_size)
        within = nearest_neighbors(features, picks, picks, chunk_size)
        batch_coverage = nearest_neighbors(features, validation, picks, chunk_size)
        # On equal similarity keep the lexically first training ID, even if it is a new pick.
        after = {ident: min((before[ident], batch_coverage[ident]), key=lambda match: (-match[1], match[0]))
                 for ident in validation}
        after_mean = mean(similarity for _, similarity in after.values())
        if after_mean < before_mean:
            raise ValueError('Validation coverage decreased after adding labels')
        record(arm, 'pick_to_initial', prior)
        record(arm, 'pick_to_other_picks', within)
        record(arm, 'validation_after', after)
        coverage.append({'arm': arm, 'picked_n': len(picks), 'validation_n': len(validation),
                         'mean_pick_to_initial': mean(similarity for _, similarity in prior.values()),
                         'mean_pick_to_other_picks': mean(similarity for _, similarity in within.values()),
                         'mean_validation_before': before_mean, 'mean_validation_after': after_mean,
                         'delta_mean_validation': after_mean - before_mean})
        after_by_arm[arm] = after
    return neighbors, coverage, after_by_arm


def _examples(paired: dict, tags: dict, nearest: dict, inputs: dict, labels: dict) -> list[dict]:
    rows = paired['D']
    similar = sorted(rows, key=lambda ident: (-nearest[ident][1], ident))[:ceil(len(rows) / 10)]
    best = min(similar, key=lambda ident: (rows[ident]['absolute_error_ev'], ident))
    worst = min(similar, key=lambda ident: (-rows[ident]['absolute_error_ev'], ident))
    return [{'example': key, **rows[ident], 'carbonyl_class': tags[ident][0], 'training_neighbor_id': nearest[ident][0],
             'training_neighbor_smiles': inputs[nearest[ident][0]], 'training_neighbor_gap_ev': labels[nearest[ident][0]],
             'training_neighbor_similarity': nearest[ident][1], 'high_similarity_tenth_n': len(similar)}
            for key, ident in [('smallest_error', best), ('largest_error', worst)]]


def _report(population: Population, tables: dict[str, list[dict]]) -> str:
    counts = population.partitions['row_counts']
    groups = population.partitions['group_counts']
    lines = ['# QM9 diversity pilot', '',
             f"One grouped split left {population.partitions['eligible_count']:,} eligible molecules after M01 exclusions. "
             f"The pilot sampled {sum(counts.values()):,}, including {counts['initial']:,} initial labels, "
             f"{counts['pool']:,} candidates and {counts['validation']:,} validation molecules.", '',
             'The fixed forest committee predicts the gas-phase B3LYP/6-31G(2df,p) HOMO–LUMO gap. '
             'Each arm used the same start, one batch and the same separate validation set. '
             f"There are {population.partitions['sample_group_count']:,} sampled groups and {groups['validation']:,} "
             f"validation groups. The initial and pool roles span {groups['initial']:,} and {groups['pool']:,} "
             'groups, respectively, with possible overlap between those two roles. '
             '[Population and split](decision/partitions.json)', '', '## Validation error', '',
             '| Arm | Training labels | Validation n | Committee MAE (eV) |', '| --- | ---: | ---: | ---: |']
    for row in tables['metrics']:
        arm = row['arm']
        name = f'{arm} ({ARMS[arm]})' if arm in ARMS else 'Shared start'
        lines.append(f"| {name} | {row['budget']} | {row['n']} | {row['MAE_eV']:.6f} |")
    lines.extend(['', '| Paired comparison | First MAE (eV) | Second MAE (eV) | Difference (eV) |',
                  '| --- | ---: | ---: | ---: |'])
    effects = {}
    for row in tables['contrasts']:
        key = row['first'], row['second']
        effects[key] = row['delta_MAE_eV']
        lines.append(f"| {key[0]} − {key[1]} | {row['first_MAE_eV']:.6f} | {row['second_MAE_eV']:.6f} | {row['delta_MAE_eV']:+.6f} |")
    maxmin, relaxed, context = effects['D', 'C'], effects['C', 'B'], effects['D', 'B']
    lines.extend(['', 'Negative differences favor the first arm. D − C measures MaxMin against a uniform draw from '
                  'the same shortlist. C − B measures relaxation of the top-100 cutoff. D − A compares MaxMin with '
                  'the full-pool random baseline. Full-pool random remains the default acquisition rule.', ''])
    if relaxed < 0 and context < 0 and abs(maxmin) < min(abs(relaxed), abs(context)):
        lines.append('C and D both improve over B, and their separation is smaller than either improvement. '
                     'That pattern weakens the explanation that MaxMin accounts for the improvement over B.')
    elif maxmin < 0:
        lines.append('D has lower error than C in this draw. The matched shortlist isolates the selection rule for this comparison.')
    else:
        lines.append('MaxMin shows no MAE improvement over the matched shortlist draw in this pilot.')
    lines.extend(['', '## Similarity and chemistry', '',
                  '| Arm | Mean pick similarity to start | Mean similarity to other picks | Validation similarity before | After | Change |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |'])
    for row in tables['coverage']:
        lines.append(f"| {row['arm']} | {row['mean_pick_to_initial']:.6f} | {row['mean_pick_to_other_picks']:.6f} | "
                     f"{row['mean_validation_before']:.6f} | {row['mean_validation_after']:.6f} | {row['delta_mean_validation']:+.6f} |")
    coverage = {row['arm']: row for row in tables['coverage']}
    prior = coverage['D']['mean_pick_to_initial'] - coverage['C']['mean_pick_to_initial']
    within = coverage['D']['mean_pick_to_other_picks'] - coverage['C']['mean_pick_to_other_picks']
    lines.extend(['', f'D − C changes similarity to the start by {prior:+.6f} and within-batch similarity by {within:+.6f}. '
                  'Lower values in the first measure indicate picks less similar to previously labeled molecules. '
                  'Lower values in the second indicate fewer close analogues within the same batch. '
                  'These diagnostics cannot separate their contributions to validation error.', ''])
    conjugated = {row['population']: row for row in tables['composition'] if row['subgroup'] == CARBONYL_CLASSES[0]}
    composition = ', '.join(f"{name} {conjugated[name]['n']}/{conjugated[name]['total_n']}"
                            for name in ('initial', 'pool', 'C', 'D'))
    lines.extend([f'Conjugated carbonyl counts are {composition}. The composition table covers all five tags.', '',
                  'The three carbonyl classes partition the validation set. Their weighted contributions sum to '
                  'each paired MAE difference. Aromatic and ring tags overlap and are summarized separately. '
                  '[Subgroup errors](subgroups.csv) · [Weighted contributions](subgroup_contributions.csv) · '
                  '[Batch and population composition](composition.csv)', '',
                  '## Two MaxMin examples at 300 labels', '',
                  'These cases bracket the error within the validation tenth closest to its training set under '
                  'binary Morgan Tanimoto similarity. The table reports the actual similarity of each analogue.', '',
                  '| Case | Validation input | Class | Observed (eV) | Predicted (eV) | Residual (eV) | SD (eV) | Nearest training input | Training gap (eV) | Similarity |',
                  '| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |'])
    for row in tables['examples']:
        lines.append(f"| {row['example'].replace('_', ' ')} | {row['source_record_id']} `{row['input_smiles']}` | {row['carbonyl_class']} | "
                     f"{row['observed_gap_ev']:.6f} | {row['predicted_gap_ev']:.6f} | {row['residual_ev']:+.6f} | "
                     f"{row['uncertainty_ev']:.6f} | {row['training_neighbor_id']} `{row['training_neighbor_smiles']}` | "
                     f"{row['training_neighbor_gap_ev']:.6f} | {row['training_neighbor_similarity']:.6f} |")
    extremes = {row['scope']: row for row in tables['worst_predictions']
                if row['arm'] == 'D' and row['error_rank'] == 1}
    lines.extend(['', f"D's largest absolute error is {extremes['all']['absolute_error_ev']:.6f} eV overall and "
                  f"{extremes['lowest_sd_fifth']['absolute_error_ev']:.6f} eV in the lowest disagreement fifth. "
                  'Committee members can share the same bias. This single pilot cannot establish a general selection advantage, calibrated '
                  'confidence, or DFT savings.', '', '## Saved evidence', '',
                  '[Configuration](decision/config.json) · [Decisions](decision/decision.json) · '
                  '[Frozen scores](decision/scores.csv) · [Decision SHA-256 manifest](decision/manifest.json) · '
                  '[Evaluation SHA-256 manifest](evaluation/manifest.json) · [Resources](resources.json)', '',
                  ' · '.join(f'[{name.replace("_", " ").title()}]({name}.csv)' for name in tables), ''])
    return '\n'.join(lines)


def write_diagnostics(output: Path, population: Population, features: CandidateFeatures, results: dict) -> Path:
    """Write student-facing tables and report from the sealed decision and validation results."""
    validation, initial, pool = (population.ids(role) for role in ('validation', 'initial', 'pool'))
    inputs = population.inputs([*validation, *initial, *pool])
    paired = paired_validation(results['predictions'], {ident: inputs[ident] for ident in validation}, ('start', *ARMS))
    tags = {ident: chemistry_tags(smiles) for ident, smiles in inputs.items()}
    initial_members = set(initial)
    labels = {arm: checkpoint['training_labels'] for arm, checkpoint in results['checkpoints'].items()}
    batches = {arm: sorted(set(labels[arm]) - initial_members) for arm in ARMS}
    neighbors, coverage, after = similarity_diagnostics(features, initial, batches, validation,
                                                       population.config['acquisition']['chunk_size'])
    composition = [{'population': role, 'subgroup': tag, 'n': sum(tag in tags[ident] for ident in members),
                    'total_n': len(members), 'fraction': sum(tag in tags[ident] for ident in members) / len(members)}
                   for role, members in {'initial': initial, 'pool': pool, **batches}.items() for tag in TAGS]
    tables = {'predictions': results['predictions'], 'metrics': results['metrics'],
              **error_diagnostics(paired, tags={ident: tags[ident] for ident in validation}),
              'neighbors': neighbors, 'coverage': coverage, 'composition': composition,
              'examples': _examples(paired, tags, after['D'], inputs, labels['D'])}
    for name, rows in tables.items():
        atomic_write(output / f'{name}.csv', csv_bytes(rows, sorted(rows[0])))
    path = output / 'report.md'
    atomic_write(path, _report(population, tables).encode())
    return path
