"""M03b fixed-budget SelectedML comparison on the M03 development split."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .artifacts import atomic_write, file_hash
from .config import canonical, hashed, seed_for
from .diversity_pilot import csv_bytes, requested_labels
from .features import CandidateFeatures, featurize
from .predictor_comparison import BUDGETS, M02_PARTITION_SHA256, Membership, verified_membership
from .qm9_demo import CONFIG, PROJECT, resolve_config
from .records import MolecularRecord
from .selectedml_models import ALPHA, MIN_CLASS, predict
from .selectedml_report import evaluate, peak_rss, report
from .selectedml_rules import UPSTREAM, classify

VERSION = 'qm9-selectedml-v1'
UNION_SHA256 = '0ec8f914bbb3a22ff455f51873391479e5f8dfbf5601ea82869cb23dec17079e'


def plan(m03: Membership, rows: list[dict]) -> tuple[dict, dict[str, str]]:
    """Freeze three orders, retaining the exact M03 start and validation set."""
    lookup = {r['source_record_id']: r['input_smiles'] for r in rows}
    if len(rows) != len(lookup) or set(lookup) != set(m03.order + m03.validation):
        raise ValueError('M02 row identity drift')
    seeds = [seed_for(42, r, 0, 'm03b_order') for r in (1, 2)]
    orders = [m03.order] + [np.random.default_rng(s).permutation(sorted(m03.order)).tolist() for s in seeds]
    union = sorted(set(m03.validation).union(*(order[:max(BUDGETS)] for order in orders)))
    if len(union) != 3657 or hashed(union) != UNION_SHA256:
        raise ValueError('M03b union changed')
    ids = {'version': VERSION, 'orders': orders, 'order_sha256': list(map(hashed, orders)),
           'validation': m03.validation, 'validation_sha256': hashed(m03.validation),
           'order_seeds': [m03.evidence()['seeds'], *seeds], 'union_sha256': UNION_SHA256,
           'prefix_sha256': [{str(b): hashed(order[:b]) for b in BUDGETS} for order in orders]}
    return ids, {i: lookup[i] for i in union}


def graphs(inputs: dict[str, str], config: dict) -> CandidateFeatures:
    records = [MolecularRecord.create('qm9', i, inputs[i], config['source']['sha256']) for i in sorted(inputs)]
    features, _, rejected = featurize(records, config['representation'])
    if (rejected or features.ids != tuple(sorted(inputs)) or
            features.smiles != tuple(inputs[i] for i in features.ids) or
            not np.isfinite(features.x).all() or not np.array_equal(features.x[:, 28:], features.binary)):
        raise ValueError('Missing, nonfinite or misaligned M03b features')
    return features


def _matrix(x: np.ndarray) -> dict:
    return {'dtype': x.dtype.str, 'shape': x.shape, 'sha256': sha256(x.tobytes()).hexdigest()}


def provenance() -> dict:
    def git(*args: str) -> str:
        return subprocess.check_output(['git', *args], cwd=PROJECT, text=True).strip()

    return {'git_head': git('rev-parse', 'HEAD'), 'dirty': bool(git('status', '--porcelain')),
            'os': platform.platform(), 'architecture': platform.machine(), 'python': platform.python_version(),
            'packages': {p: version(p) for p in ('numpy', 'scipy', 'rdkit', 'scikit-learn')},
            'uv_lock_sha256': file_hash(PROJECT / 'uv.lock'),
            'source_sha256': {str(p.relative_to(PROJECT)): file_hash(p)
                              for p in sorted((PROJECT / 'src').rglob('*.py'))}}


def compare(ids: dict, tags: dict, features: CandidateFeatures, labels: dict[str, float],
            config: dict) -> tuple[list, list, list, list]:
    """Only a single training prefix reaches predict. Validation is for evaluation."""
    if labels.keys() != tags.keys() or any(not isfinite(y) or y < 0 for y in labels.values()):
        raise ValueError('Missing or invalid QM9 observations')
    validation = ids['validation']
    observed = {i: labels[i] for i in validation}
    classes = {i: row['class_id'] for i, row in tags.items()}
    predictions, metrics, groups, fits = [], [], [], []
    for start, order in enumerate(ids['orders']):
        for b in BUDGETS:
            train = order[:b]
            training = {i: labels[i] for i in train}
            if len(training) != b:
                raise ValueError('Duplicate or missing training IDs')
            for family in ('rf', 'krr'):
                pair = predict(family, features, training, validation, classes, config)
                for method, result in pair.items():
                    fits.append({'start': start, 'budget': b, 'method': method,
                                 'fits': result.fits, 'fits_sha256': hashed(result.fits),
                                 'predictions_sha256': hashed(result.predictions)})
                rows, scores, strata = evaluate(start, train, observed, tags, pair)
                predictions.extend(rows)
                metrics.extend(scores)
                groups.extend(strata)
    return predictions, metrics, groups, fits


def run(demo_dir: Path, pilot_dir: Path, raw_dir: Path, output: Path) -> Path:
    """Write only to a fresh output directory. Publish the completion manifest last."""
    started = perf_counter()
    output = output.resolve()
    if any(output.is_relative_to(p.resolve()) or p.resolve().is_relative_to(output)
           for p in (demo_dir, pilot_dir, raw_dir)):
        raise ValueError('M03b output must be separate from all inputs')
    if output.exists():
        raise ValueError('Choose a new M03b output path, existing runs cannot be reused')
    if file_hash(CONFIG) != '69c80f3e3c5f0d7aad2f6dcafb183368245c213b6ad21bbcdd3c0641d657fd9d':
        raise ValueError('M03b requires the pinned QM9 model settings')
    config = resolve_config(raw_dir, offline=True)
    membership = verified_membership(demo_dir, pilot_dir, config)
    partitions = (pilot_dir / 'decision/partitions.json').read_bytes()
    if sha256(partitions).hexdigest() != M02_PARTITION_SHA256:
        raise ValueError('M02 partition changed after verification')
    ids, inputs = plan(membership, json.loads(partitions)['rows'])
    run_info = provenance()
    output.mkdir(parents=True, exist_ok=False)
    hashes = {}

    def save(name: str, data: bytes) -> None:
        hashes[name] = atomic_write(output / name, data)

    save('ids.json', canonical(ids).encode())
    tags = {i: {'input_smiles': smiles, **classify(smiles)} for i, smiles in inputs.items()}
    classes = {i: row['class_id'] for i, row in tags.items()}
    save('classes.json', canonical({'version': VERSION, 'upstream': UPSTREAM,
                                    'class_sha256': hashed(classes), 'rows': tags}).encode())
    features = graphs(inputs, config)
    evidence = {'ids_sha256': hashed(features.ids), 'names': features.names, 'settings': config['representation'],
                'x': _matrix(features.x), 'binary': _matrix(features.binary)}
    save('features.json', canonical(evidence).encode())
    labels = requested_labels(Path(config['source']['path']), inputs)
    with threadpool_limits(limits=1):
        predictions, metrics, groups, fits = compare(ids, tags, features, labels, config)
    if len(predictions) != 31068 or len(metrics) != 36:
        raise ValueError('Incomplete M03b comparison')
    save('fits.json', canonical(fits).encode())
    for name, rows in [('predictions', predictions), ('metrics', metrics), ('groups', groups)]:
        save(name + '.csv', csv_bytes(rows))
    elapsed = perf_counter() - started
    peak = peak_rss()
    save('report.md', report(metrics, groups, elapsed, peak).encode())
    manifest = {**run_info, 'version': VERSION, 'upstream': UPSTREAM, 'partition_sha256': M02_PARTITION_SHA256,
                'qm9_sha256': config['source']['sha256'], 'config_sha256': file_hash(CONFIG),
                'min_class': MIN_CLASS, 'krr_alpha': ALPHA, 'threads': 1, 'artifacts_sha256': hashes,
                'elapsed_through_tables_seconds': elapsed, 'peak_rss_bytes': peak}
    atomic_write(output / 'manifest.json', canonical(manifest).encode())
    return output / 'report.md'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('demo-dir', 'pilot-dir', 'raw-dir', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    try:
        print(run(**vars(parser.parse_args())))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f'error: {exc}\n')


if __name__ == '__main__':
    main()
