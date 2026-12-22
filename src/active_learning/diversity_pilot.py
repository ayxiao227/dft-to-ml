"""Run the validation-only, matched-shortlist diversity pilot on verified QM9 inputs."""
import argparse
from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
import csv
from dataclasses import dataclass
import fcntl
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
import json
import math
import os
from pathlib import Path
import platform
import resource
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from src.descriptors import FeatureError
from src.qm9 import PROTOCOL, parse_xyz
from src.schema import canonical_smiles
from src.splits import chemical_group
from . import acquisition, models
from .artifacts import atomic_write, file_hash
from .config import canonical, hashed, seed_for, validate
from .datasets import MAX_XYZ_BYTES, QM9_MEMBER, verify_sources
from .evaluation import metrics
from .features import CandidateFeatures, featurize
from .partitioning import development_inputs
from .qm9_demo import COHORT_VERSION, PROJECT, resolve_config
from .records import MolecularRecord
from .state import crash

PILOT_VERSION = 'qm9-diversity-m02-v1'
M01_HASHES = {
    'cohort/manifest.json': '88c439e9ec89d2cfdb359f91b3de7cef560c280c2f4c8ef136718678ccb01231',
    'cohort/accepted_inputs.json': 'bc55df82fa8011bc7dcf589726accd1393769613065cedf8ab273e376b6560ec',
    'cohort/future_reservations.json': '447ffe4c97dc2f75e1de250e22d3b39e24de183d0fdf8619c3815592ce96157d',
    'experiment/repeat_0/partitions.json': 'ea80d2fed9cf7f67e6d23b44fccc5b7d23ecd8b8a16f1c1985f3920bb92114e1',
}
ARMS = {'A': 'random', 'B': 'uncertainty', 'C': 'uncertainty_random', 'D': 'uncertainty_diversity'}
DECISION_FILES = {'config.json', 'partitions.json', 'scores.csv', 'decision.json', 'initial_labels.json', 'start.pkl'}
EVALUATION_FILES = {'results.json'}


@dataclass(frozen=True)
class Population:
    """Input-only pilot membership and the locked fit configuration."""
    config: dict
    partitions: dict
    records: list[MolecularRecord]

    def ids(self, role: str) -> list[str]:
        return [row['source_record_id'] for row in self.partitions['rows'] if row['role'] == role]

    def inputs(self, ids: list[str]) -> dict[str, str]:
        by_id = {record.source_record_id: record.input_smiles for record in self.records}
        return {ident: by_id[ident] for ident in ids}


def _verify_file(path: Path, expected: str) -> None:
    if not path.is_file() or file_hash(path) != expected:
        raise ValueError(f'Missing or changed pilot input: {path}')


def read_m01(demo: Path, source: dict) -> tuple[list[list[str]], dict, dict]:
    """Open only the pinned M01 input and membership artifacts."""
    for relative, digest in M01_HASHES.items():
        _verify_file(demo / relative, digest)
    manifest = json.loads((demo / 'cohort/manifest.json').read_text())
    for name, digest in manifest['artifacts_sha256'].items():
        if Path(name).name != name:
            raise ValueError('Unsafe M01 artifact reference')
        _verify_file(demo / 'cohort' / name, digest)
    inputs = json.loads((demo / 'cohort/accepted_inputs.json').read_text())
    reservation = json.loads((demo / 'cohort/future_reservations.json').read_text())
    partitions = json.loads((demo / 'experiment/repeat_0/partitions.json').read_text())
    hashes = {key: source[key] for key in ('sha256', 'exclusions_sha256')}
    if (manifest['version'] != COHORT_VERSION or len(inputs) != manifest['accepted_count'] or
            hashes != manifest['source_hashes'] or hashes != reservation['source_hashes'] or
            reservation['cohort_sha256'] != hashed(inputs) or partitions['hash'] != hashed(partitions['rows'])):
        raise ValueError('M01 cohort, partition or source manifest differs')
    m01_ids = sorted(row['source_record_id'] for row in partitions['rows'])
    if m01_ids != sorted(json.loads((demo / 'cohort/sample_ids.json').read_text())):
        raise ValueError('M01 partition and sample membership differ')
    return inputs, reservation, partitions


def prepare_population(config: dict, inputs: list[list[str]], reservation: dict, m01: dict,
                       sample_size: int = 6000, minimum_pool: int = 2000) -> Population:
    """Freeze a single grouped validation split from ID-only sampling."""
    by_id = dict(inputs)
    if len(by_id) != len(inputs):
        raise ValueError('Duplicate accepted source record IDs')
    m01_ids = {row['source_record_id'] for row in m01['rows']}
    m01_groups = {row['group_key'] for row in m01['rows'] if row['origin'] in ('validation', 'final')}
    future_ids = set(reservation['union']['ids'])
    future_groups = set(reservation['union']['groups'])
    exclusions = {'union': {'ids': future_ids | m01_ids, 'groups': future_groups | m01_groups}}
    eligible = development_inputs(inputs, exclusions)
    if len(eligible) < sample_size:
        raise ValueError(f'Only {len(eligible)} eligible pilot inputs for {sample_size} requested')
    ordered = sorted(eligible, key=lambda row: (sha256(f'm02-v1|{row[0]}'.encode()).hexdigest(), row[0]))
    sample = sorted(ordered[:sample_size])
    ids = [ident for ident, _ in sample]
    groups = [chemical_group(smiles) for _, smiles in sample]
    if len(set(groups)) < 2:
        raise ValueError('Pilot requires at least two chemical groups')
    train, validation = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(ids, groups=groups))
    train_ids = sorted(ids[i] for i in train)
    validation_ids = {ids[i] for i in validation}
    start_size = config['budgets']['initial']
    if not validation_ids or len(train_ids) - start_size <= minimum_pool or len(train_ids) - start_size < config['budgets']['batch']:
        raise ValueError('Pilot requires nonempty validation and sufficient pool membership')
    if {groups[i] for i in train} & {groups[i] for i in validation}:
        raise ValueError('Pilot validation groups overlap development groups')
    initial_seed = seed_for(42, 0, 0, 'initial')
    initial = set(np.random.default_rng(initial_seed).choice(train_ids, start_size, replace=False).tolist())
    rows = [{'source_record_id': ident, 'input_smiles': smiles, 'group_key': group,
             'role': 'validation' if ident in validation_ids else 'initial' if ident in initial else 'pool'}
            for (ident, smiles), group in zip(sample, groups)]
    records = [MolecularRecord.create('qm9', ident, smiles, config['source']['sha256']) for ident, smiles in sample]
    if len({record.input_structure_key for record in records}) != len(records):
        raise ValueError('Duplicate pilot input structures')
    partitions = {
        'rows': rows, 'sha256': hashed(rows), 'sample_order': [ident for ident, _ in ordered[:sample_size]],
        'seeds': {'validation': 42, 'initial': initial_seed}, 'validation_group_fraction': .2,
        'row_counts': dict(Counter(row['role'] for row in rows)),
        'group_counts': {role: len({row['group_key'] for row in rows if row['role'] == role})
                         for role in ('initial', 'pool', 'validation')},
        'sample_group_count': len(set(groups)), 'eligible_count': len(eligible), 'accepted_count': len(inputs),
        'restrictions': {'m01_ids': sorted(m01_ids), 'm01_local_holdout_groups': sorted(m01_groups),
                         'future_reserved_ids_sha256': hashed(sorted(future_ids)),
                         'future_reserved_groups_sha256': hashed(sorted(future_groups))},
    }
    return Population(config, partitions, records)


def requested_labels(archive: Path, inputs: Mapping[str, str]) -> dict[str, float]:
    """Stream original members, decoding only the exact requested source IDs."""
    labels = {}
    with tarfile.open(archive, 'r|*') as members:
        for member in members:
            match = QM9_MEMBER.fullmatch(member.name)
            if match is None:
                continue
            ident = f'qm9_{int(match[1])}'
            if ident not in inputs:
                continue
            if ident in labels or not member.isfile() or member.size > MAX_XYZ_BYTES:
                raise ValueError(f'Duplicate or invalid requested archive member: {ident}')
            with members.extractfile(member) as stream:
                row, _ = parse_xyz(stream.read().decode())
            if row['molecule_id'] != ident or canonical_smiles(row['input_smiles']) != inputs[ident]:
                raise ValueError(f'QM9 archive identity differs for {ident}')
            labels[ident] = row['gap_ev']
    if labels.keys() != inputs.keys():
        raise ValueError(f'Missing requested QM9 labels: {sorted(inputs.keys() - labels.keys())[:10]}')
    return labels


def csv_bytes(rows: list[dict], fieldnames: list[str] | None = None) -> bytes:
    """Write scalar row dictionaries in their declared column order."""
    output = StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames if fieldnames is not None else list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def _json(value: dict) -> bytes:
    return canonical(value).encode()


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(root: Path, artifacts: dict[str, bytes | Path], dependency: str | None = None,
             *, version: str = PILOT_VERSION) -> str:
    """Publish a complete, hashed phase directory before its consumers proceed."""
    with TemporaryDirectory(prefix=f'.{root.name}.', dir=root.parent) as directory:
        stage = Path(directory) / root.name
        started = perf_counter()
        stage.mkdir()
        hashes = {}
        for name, content in artifacts.items():
            if isinstance(content, Path):
                # Move a newly built memmap without copying it into Python memory.
                content.rename(stage / name)
                with (stage / name).open('rb') as stream:
                    os.fsync(stream.fileno())
                hashes[name] = file_hash(stage / name)
            else:
                hashes[name] = atomic_write(stage / name, content)
        manifest = {'version': version, 'dependency': dependency, 'files': hashes}
        if version != PILOT_VERSION:
            manifest['persistence_seconds'] = perf_counter() - started
        digest = atomic_write(stage / 'manifest.json', _json(manifest))
        if root.exists():
            raise ValueError(f'Pilot phase already exists: {root.name}')
        stage.rename(root)
        _sync_directory(root.parent)
    return digest


def _verify_phase(root: Path, files: set[str], dependency: str | None = None,
                  *, version: str = PILOT_VERSION) -> str:
    path = root / 'manifest.json'
    if not path.is_file():
        raise ValueError(f'Missing pilot phase manifest: {path}')
    manifest = json.loads(path.read_text())
    if (not isinstance(manifest, dict) or manifest.get('version') != version or
            manifest.get('dependency') != dependency or not isinstance(manifest.get('files'), dict) or
            set(manifest['files']) != files):
        raise ValueError(f'Broken pilot phase manifest: {root.name}')
    for name, digest in manifest['files'].items():
        _verify_file(root / name, digest)
    return file_hash(path)


def _training_labels(labels: dict[str, float], ids: list[str]) -> None:
    if set(labels) != set(ids) or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in labels.values()):
        raise ValueError('Pilot label membership or target values differ')


def make_batches(population: Population, features: CandidateFeatures, scores: dict[str, float]) -> dict:
    """Construct all reservations from one score table and common start."""
    pool, start = population.ids('pool'), population.ids('initial')
    if set(scores) != set(pool) or any(not math.isfinite(score) or score < 0 for score in scores.values()):
        raise ValueError('Pilot score membership or values differ')
    ranking = sorted(pool, key=lambda ident: (-scores[ident], ident))
    config = population.config
    count = config['budgets']['batch']
    shortlist = acquisition.ranked_shortlist(ranking, count, config['acquisition']['shortlist_cap'])
    batches = {}
    pool_members = set(pool)
    shortlist_members = set(shortlist)
    for arm, strategy in ARMS.items():
        picks, evidence = acquisition.select(strategy, pool, start, features, count, config, 0, 1,
                                             lambda ids: [scores[ident] for ident in ids])
        ordered = [row['source_record_id'] for row in picks]
        members = set(ordered)
        if len(ordered) != count or len(members) != count or not members <= pool_members:
            raise ValueError(f'Pilot batch {arm} must contain exactly {count} distinct pool IDs')
        if (arm == 'B' and ordered != ranking[:count]) or (arm in ('C', 'D') and not members <= shortlist_members):
            raise ValueError(f'Pilot batch {arm} does not follow the frozen ranking or shortlist')
        batches[arm] = {'strategy': strategy, 'picks': picks, 'evidence': evidence}
    expected_shortlist = (hashed(shortlist), len(shortlist))
    for arm in ('C', 'D'):
        evidence = batches[arm]['evidence']
        if (evidence['shortlist_hash'], evidence['shortlist_size']) != expected_shortlist:
            raise ValueError(f'Pilot shortlist differs for arm {arm}')
    return {'initial_ids': start, 'pool_ids': pool, 'ranking': ranking, 'shortlist': shortlist,
            'shortlist_sha256': hashed(shortlist), 'batches': batches}


def _score_rows(ranking: list[str], scores: dict[str, float]) -> list[dict]:
    return [{'source_record_id': ident, 'uncertainty_ev': scores[ident], 'rank': rank}
            for rank, ident in enumerate(ranking, 1)]


def freeze_decision(root: Path, population: Population, features: CandidateFeatures, provenance: dict) -> None:
    """Fit one start, call predict on the pool once, and publish all four decisions."""
    if root.exists():
        return
    config = population.config
    verify_sources(config)
    initial = population.ids('initial')
    labels = requested_labels(Path(config['source']['path']), population.inputs(initial))
    _training_labels(labels, initial)
    bundle = models.fit(features, labels, config, 0, 0)
    model = models.serialize(bundle)
    pool = population.ids('pool')
    predictions = models.predict(bundle, features, pool, config['acquisition']['chunk_size'])
    scores = dict(zip(pool, predictions['uncertainty'], strict=True))
    decision = make_batches(population, features, scores)
    decision.update(pilot=PILOT_VERSION, model_sha256=sha256(model).hexdigest(), model=bundle['metadata'],
                    partitions_sha256=population.partitions['sha256'])
    _publish(root, {'config.json': _json(provenance), 'partitions.json': _json(population.partitions),
                    'scores.csv': csv_bytes(_score_rows(decision['ranking'], scores)), 'decision.json': _json(decision),
                    'initial_labels.json': _json(labels), 'start.pkl': model})


def verify_decision(root: Path, population: Population, features: CandidateFeatures, provenance: dict) -> tuple[dict, dict, dict, str]:
    """Verify sealed inputs, fitted-start identity, scores, and replayed ordered batches."""
    digest = _verify_phase(root, DECISION_FILES)
    if (json.loads((root / 'config.json').read_text()) != provenance or
            json.loads((root / 'partitions.json').read_text()) != population.partitions):
        raise ValueError('Pilot configuration or partition changed')
    decision = json.loads((root / 'decision.json').read_text())
    labels = json.loads((root / 'initial_labels.json').read_text())
    start = population.ids('initial')
    _training_labels(labels, start)
    bundle = models.load(root / 'start.pkl', decision['model_sha256'], population.config, features.settings_hash)
    meta = bundle['metadata']
    if (meta != decision['model'] or meta['round'] != 0 or meta['repeat'] != 0 or
            meta['label_ids_hash'] != hashed(start) or meta['labels_hash'] != hashed([[ident, labels[ident]] for ident in start]) or
            meta['training_features_sha256'] != sha256(features.rows(start).tobytes()).hexdigest()):
        raise ValueError('Pilot common start does not match the saved model')
    with (root / 'scores.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    scores = {row['source_record_id']: float(row['uncertainty_ev']) for row in rows}
    replayed = make_batches(population, features, scores)
    if (decision != {**replayed, 'pilot': PILOT_VERSION, 'model_sha256': decision['model_sha256'], 'model': meta,
                     'partitions_sha256': population.partitions['sha256']} or
            csv_bytes(_score_rows(replayed['ranking'], scores)) != (root / 'scores.csv').read_bytes()):
        raise ValueError('Saved decisions or score ranks differ from deterministic replay')
    return decision, labels, bundle, digest


def evaluate(root: Path, decisions: Path, population: Population, features: CandidateFeatures, provenance: dict) -> dict:
    """Reveal only committed queries and validation, then fit each arm in isolation."""
    decision, start_labels, start_bundle, digest = verify_decision(decisions, population, features, provenance)
    if root.exists():
        _verify_phase(root, EVALUATION_FILES, digest)
        return json.loads((root / 'results.json').read_text())
    config = population.config
    validation = population.ids('validation')
    pick_ids = {arm: [row['source_record_id'] for row in batch['picks']] for arm, batch in decision['batches'].items()}
    union = set().union(*pick_ids.values())
    verify_sources(config)
    permitted = sorted(union | set(validation))
    revealed = requested_labels(Path(config['source']['path']), population.inputs(permitted))
    _training_labels(revealed, permitted)
    observed = [revealed[ident] for ident in validation]
    structure = population.inputs(validation)
    result = {'decision_sha256': digest, 'queried_ids': sorted(union), 'predictions': [], 'metrics': [], 'checkpoints': {}}
    for arm in ('start', *ARMS):
        train = start_labels if arm == 'start' else {**start_labels, **{ident: revealed[ident] for ident in pick_ids[arm]}}
        bundle = start_bundle if arm == 'start' else models.fit(features, train, config, 0, 1)
        predictions = models.predict(bundle, features, validation, config['acquisition']['chunk_size'])
        estimates, disagreement = predictions['committee'], predictions['uncertainty']
        info = {'arm': arm, 'budget': len(train), 'evaluator': 'committee'}
        result['checkpoints'][arm] = {'training_labels': train, 'model': bundle['metadata']}
        result['metrics'].append({**info, **metrics(observed, estimates, disagreement)})
        for ident, actual, predicted, sd in zip(validation, observed, estimates, disagreement, strict=True):
            result['predictions'].append({**info, 'source_record_id': ident, 'input_smiles': structure[ident],
                                          'observed_gap_ev': actual, 'predicted_gap_ev': predicted,
                                          'residual_ev': predicted - actual, 'absolute_error_ev': abs(predicted - actual),
                                          'uncertainty_ev': sd})
    _publish(root, {'results.json': _json(result)}, digest)
    return result


def feature_matrix(population: Population) -> CandidateFeatures:
    """Featurize input graphs and reject any omission or reordering."""
    features, _, rejected = featurize(population.records, population.config['representation'])
    if rejected or features.ids != tuple(record.source_record_id for record in population.records):
        raise FeatureError(f'Pilot requires all input features, rejected {len(rejected)} rows')
    return features


@contextmanager
def _writer(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'writer.lock').open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('The pilot output directory has an active writer') from exc
        yield


def run_pilot(demo_dir: Path, raw_dir: Path, output: Path, *, failpoint: str | None = None) -> dict:
    """Run or resume verified M02 phases and report from saved evaluation evidence."""
    started = perf_counter()
    demo, raw, output = demo_dir.resolve(), raw_dir.resolve(), output.resolve()
    if output.is_relative_to(demo) or demo.is_relative_to(output) or output.is_relative_to(raw) or raw.is_relative_to(output):
        raise ValueError('Pilot output must be separate from the M01 and raw directories')
    with _writer(output):
        config = resolve_config(raw, offline=True)
        config = validate({**config, 'budgets': {'initial': 200, 'batch': 100, 'max_labels': 300, 'max_attempts': 300, 'rounds': 1},
                           'acquisition': {**config['acquisition'], 'strategies': list(ARMS.values()), 'chunk_size': 512},
                           'protocol': {**config['protocol'], 'observed_protocol_id': PROTOCOL}})
        inputs, reservation, m01 = read_m01(demo, config['source'])
        population = prepare_population(config, inputs, reservation, m01)
        features = feature_matrix(population)
        provenance = {'version': PILOT_VERSION, 'fit_config': config, 'm01_sha256': M01_HASHES,
                      'sample_rule': 'SHA-256 of UTF-8 m02-v1|<source_record_id>, then lexical ID',
                      'sample_size': 6000, 'evaluator': 'committee', 'validation_only': True,
                      'predictor': {'molecule_bootstrap': True, 'tree_bootstrap': False},
                      'local_final_partition': None, 'qm9_protocol': PROTOCOL}
        decisions = output / 'decision'
        freeze_decision(decisions, population, features, provenance)
        crash('after_pilot_decision', failpoint)
        results = evaluate(output / 'evaluation', decisions, population, features, provenance)
        from .pilot_diagnostics import write_diagnostics
        report = write_diagnostics(output, population, features, results)
        resources = {'python': platform.python_version(), 'packages': {name: version(name) for name in
                     ('numpy', 'scipy', 'scikit-learn', 'rdkit', 'pandas', 'threadpoolctl')},
                     'uv_lock_sha256': file_hash(PROJECT / 'uv.lock'), 'wall_seconds': perf_counter() - started,
                     'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
                     'output_disk_bytes': sum(path.stat().st_size for path in output.rglob('*') if path.is_file() and path.name != 'resources.json'),
                     'measurement_scope': 'Current invocation through diagnostics; process lifetime peak RSS; output file sizes excluding resources.json, raw sources and the Python environment.'}
        atomic_write(output / 'resources.json', _json(resources))
    return {'report': str(report), 'decisions': str(decisions / 'decision.json'), 'resources': str(output / 'resources.json')}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo-dir', required=True, type=Path)
    parser.add_argument('--raw-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run_pilot(args.demo_dir, args.raw_dir, args.output), indent=2))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(2, f'error: {exc}\n')


if __name__ == '__main__':
    main()
