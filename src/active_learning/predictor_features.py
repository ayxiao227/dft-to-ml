"""M03-only graph additions and measured input-feature extraction."""
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdPartialCharges

from src.descriptors import FeatureError
from .features import CandidateFeatures, featurize
from .records import MolecularRecord

CONJUGATION = ('max_conj_component_atoms',)
ADDITIONS = ('frac_F', 'min_heavy_gasteiger_charge', 'max_heavy_gasteiger_charge')


def largest_conjugated_component(mol: Chem.Mol) -> int:
    """Count the largest atom component linked only by flagged conjugated bonds."""
    adjacency = {}
    for bond in mol.GetBonds():
        if bond.GetIsConjugated():
            left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            adjacency.setdefault(left, []).append(right)
            adjacency.setdefault(right, []).append(left)
    largest = 0
    while adjacency:
        stack = [next(iter(adjacency))]
        size = 0
        while stack:
            atom = stack.pop()
            if atom in adjacency:
                size += 1
                stack.extend(adjacency.pop(atom))
        largest = max(largest, size)
    return largest


def charge_features(mol: Chem.Mol) -> tuple[float, float, float]:
    """Return fluorine fraction and finite heavy-atom charge extrema."""
    heavy = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]
    if not heavy:
        raise FeatureError('Gasteiger features require heavy atoms')
    try:
        rdPartialCharges.ComputeGasteigerCharges(mol, nIter=12, throwOnParamFailure=True)
    except (ValueError, RuntimeError) as exc:
        raise FeatureError(f'Gasteiger charge calculation failed: {exc}') from exc
    charges = [atom.GetDoubleProp('_GasteigerCharge') for atom in heavy]
    if not all(isfinite(value) for value in charges):
        raise FeatureError('Nonfinite heavy-atom Gasteiger charge')
    return sum(atom.GetAtomicNum() == 9 for atom in heavy) / len(heavy), min(charges), max(charges)


@dataclass(frozen=True)
class GraphFeatures:
    """A shared baseline matrix and per-ID additions, availability and timing."""
    baseline: CandidateFeatures
    details: dict[str, dict]

    def available(self, ident: str, kind: str) -> bool:
        row = self.details[ident]
        return kind == 'baseline' or (row['conjugation'] is not None and
                                      (kind == 'conjugation' or row['additions'] is not None))

    def rows(self, ids: list[str], kind: str) -> np.ndarray:
        base = self.baseline.rows(ids)
        if kind == 'baseline':
            return base
        if kind not in ('conjugation', 'additions') or any(not self.available(ident, kind) for ident in ids):
            raise ValueError('M03 model input is unavailable')
        extras = [[self.details[ident]['conjugation']] for ident in ids]
        if kind == 'additions':
            extras = [row + self.details[ident]['additions'] for ident, row in zip(ids, extras, strict=True)]
        return np.column_stack((base, np.asarray(extras, dtype=base.dtype)))


def build_features(inputs: dict[str, str], config: dict) -> GraphFeatures:
    """Build frozen v2 features and collect molecular failures only for optional additions."""
    records = [MolecularRecord.create('qm9', ident, smiles, config['source']['sha256']) for ident, smiles in inputs.items()]
    timing = {}
    baseline, _, rejected = featurize(records, config['representation'], row_seconds=timing)
    if rejected or tuple(sorted(inputs)) != baseline.ids:
        raise FeatureError(f'Missing M03 baseline feature rows: {rejected}')
    columns = {name: baseline.names.index(name) for name in ('NumF', 'n_conj_bonds', 'n_carbonyl', 'n_conj_carbonyl_v2')}
    details = {}
    for ident, values in zip(baseline.ids, baseline.x, strict=True):
        start = perf_counter()
        mol = Chem.MolFromSmiles(inputs[ident])
        if mol is None:
            raise FeatureError(f'Invalid baseline graph after feature extraction: {ident}')
        component = largest_conjugated_component(mol)
        conjugation_seconds = perf_counter() - start
        start = perf_counter()
        try:
            added = list(charge_features(mol))
            failure = None
        except FeatureError as exc:
            added = None
            failure = str(exc)
        carbonyl = ('conjugated carbonyl' if values[columns['n_conj_carbonyl_v2']] > 0 else
                    'other carbonyl' if values[columns['n_carbonyl']] > 0 else 'no carbonyl')
        details[ident] = {'baseline_seconds': timing[ident], 'conjugation_seconds': conjugation_seconds,
                          'additions_seconds': perf_counter() - start, 'conjugation': component,
                          'additions': added, 'conjugation_failure': None, 'additions_failure': failure,
                          'carbonyl_class': carbonyl, 'fluorine': bool(values[columns['NumF']] > 0),
                          'conjugated': bool(values[columns['n_conj_bonds']] > 0)}
    return GraphFeatures(baseline, details)
