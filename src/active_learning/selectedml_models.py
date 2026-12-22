"""Paired global and class-routed predictors. Only training labels enter here."""
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import numpy as np

from .config import hashed
from .features import CandidateFeatures
from .models import forest
from .predictor_comparison import FOREST_SEED

ALPHA = 0.01
MIN_CLASS = 5
CLASSES = (0, 1, 2)


def tanimoto(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Binary intersection/union. Float64 avoids wrapping uint8 intersections."""
    a, b = left.astype(np.float64), right.astype(np.float64)
    overlap = a @ b.T
    union = a.sum(axis=1)[:, None] + b.sum(axis=1) - overlap
    return np.divide(overlap, union, out=np.ones_like(overlap), where=union != 0)


@dataclass
class Result:
    predictions: dict[str, float]
    fallback: dict[str, str]
    fits: list[dict]
    fit_seconds: float = 0.
    predict_seconds: float = 0.


def _fit_predict(family: str, features: CandidateFeatures, train: list[str], targets: dict[str, float],
                 query: list[str], config: dict, class_id: int | None) -> Result:
    """Center the KRR targets within this fit to set a training-only prior."""
    start = perf_counter()
    x = features.rows(train, binary=family == 'krr')
    y = np.array([targets[i] for i in train], dtype=np.float64)
    if family == 'rf':
        model = forest(config, FOREST_SEED, acquisition=False)
        model.fit(x, y)
        settings = model.get_params()
    else:
        center = float(y.mean())
        kernel = tanimoto(x, x)
        kernel.flat[::len(train) + 1] += ALPHA
        weights = np.linalg.solve(kernel, y - center)
        settings = {'kernel': 'binary_tanimoto', 'alpha': ALPHA, 'center_ev': center}
    fitted = perf_counter()
    test = features.rows(query, binary=family == 'krr')
    values = model.predict(test) if family == 'rf' else center + tanimoto(test, x) @ weights
    elapsed = perf_counter() - fitted
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite SelectedML forecast')
    fit = {'class_id': class_id, 'training_ids': train, 'training_sha256': hashed(train),
           'targets_sha256': hashed(y.tolist()), 'settings': settings}
    return Result(dict(zip(query, values.tolist(), strict=True)), {}, [fit], fitted - start, elapsed)


def predict(family: str, features: CandidateFeatures, training: dict[str, float],
            validation: list[str], classes: dict[str, int], config: dict) -> dict[str, Result]:
    """Pair a global model and its specialists at one fixed, shared label budget."""
    train, query = sorted(training), sorted(validation)
    if family not in ('rf', 'krr') or not train or not query:
        raise ValueError('Unknown family or empty comparison')
    if len(set(query)) != len(query) or set(train).intersection(query):
        raise ValueError('Duplicate or overlapping validation IDs')
    if any(not isfinite(y) or y < 0 for y in training.values()):
        raise ValueError('Invalid training gap')
    if not set(train + query).issubset(features.ids) or any(classes.get(i) not in CLASSES for i in train + query):
        raise ValueError('Missing feature or invalid class')
    baseline = _fit_predict(family, features, train, training, query, config, None)
    selected = Result({}, {}, [])
    for c in CLASSES:
        peers = [i for i in train if classes[i] == c]
        members = [i for i in query if classes[i] == c]
        if not members:
            continue
        if len(peers) < MIN_CLASS:
            for i in members:
                selected.predictions[i] = baseline.predictions[i]
                selected.fallback[i] = f'training_n_below_{MIN_CLASS}'
            continue
        local = _fit_predict(family, features, peers, training, members, config, c)
        selected.predictions.update(local.predictions)
        selected.fits.extend(local.fits)
        selected.fit_seconds += local.fit_seconds
        selected.predict_seconds += local.predict_seconds
    if selected.fallback:
        # Charge the shared global fit once, and its fraction of batch inference.
        selected.fits.append(baseline.fits[0])
        selected.fit_seconds += baseline.fit_seconds
        selected.predict_seconds += baseline.predict_seconds * len(selected.fallback) / len(query)
    if selected.predictions.keys() != baseline.predictions.keys():
        raise ValueError('Incomplete specialist predictions')
    return {family: baseline, 'sml_' + family: selected}
