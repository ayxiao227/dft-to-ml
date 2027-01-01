"""Run the validation-only, group-reserved reproduction on original QM9 labels."""
import argparse
from collections import Counter
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.request import urlopen

from src.qm9 import HARTREE_TO_EV, PROTOCOL
from .artifacts import atomic_write, file_hash
from .config import canonical, hashed, load, validate
from .datasets import CONVERGENCE_EXCEPTIONS, LABEL_TOLERANCE_EV, MAX_XYZ_BYTES, load_source, verify_sources
from .experiment import initialize
from .partitioning import development_inputs, freeze, reserve_groups, sample_development_ids
from .records import MolecularRecord
from .runner import run
from .state import Store

PROJECT = Path(__file__).resolve().parents[2]
CONFIG = PROJECT / 'examples/active_learning/qm9_demo.json'
COHORT_VERSION = 'qm9-official-m01-v1'
SOURCES = {
    'path': 'https://ndownloader.figshare.com/files/3195389',
    'exclusions_path': 'https://ndownloader.figshare.com/files/3195404',
}
CURATION_RULES = {
    'archive_records': 133_885, 'official_exclusions': 3_054,
    'regular_xyz_max_bytes': MAX_XYZ_BYTES,
    'convergence_exception_ids': sorted(CONVERGENCE_EXCEPTIONS),
    'elements': ['C', 'H', 'N', 'O', 'F'], 'frequency_min_cm_inverse': -10,
    'gap_tolerance_hartree': 0.0002, 'hartree_to_ev': HARTREE_TO_EV,
    'target': 'Printed nonnegative HOMO–LUMO orbital gap', 'protocol': PROTOCOL,
    'coordinates_and_properties': 'Finite; coordinate element counts match the optimized graph with H',
    'identity': 'Sanitized organic single-fragment neutral nonradical isotope-free graphs; '
                'matching connectivity and specified input stereochemistry; canonical isomeric identities',
    'optimized_heavy_atoms_max': 9,
    'deduplication': 'Connected components sharing input or optimized identities; '
                     'keep lexical minimum ID; quarantine all on identity, protocol or label conflict',
    'deduplication_label_spread_max_ev': LABEL_TOLERANCE_EV,
}


def resolve_config(raw_dir: Path, offline: bool) -> dict:
    """Resolve pinned inputs and download only missing files into that directory."""
    config = load(CONFIG)
    source = config['source']
    for key, url in SOURCES.items():
        path = raw_dir.resolve() / source[key]
        source[key] = str(path)
        if path.exists() or offline:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        digest_key = 'sha256' if key == 'path' else 'exclusions_sha256'
        with NamedTemporaryFile(prefix=f'.{path.name}.', dir=path.parent, delete_on_close=False) as staged:
            with urlopen(url, timeout=120) as response:
                shutil.copyfileobj(response, staged, length=1024 * 1024)
            staged.flush()
            os.fsync(staged.fileno())
            if file_hash(staged.name) != source[digest_key]:
                raise ValueError(f'Download hash changed: {path.name}')
            # A concurrent download can publish the same verified bytes first.
            try:
                path.hardlink_to(staged.name)
            except FileExistsError:
                pass
    verify_sources(config)
    return config


def _source_hashes(config: dict) -> dict[str, str]:
    return {key: config['source'][key] for key in ('sha256', 'exclusions_sha256')}


def _save_cohort(root: Path, name: str, value: dict | list) -> str:
    content = canonical(value).encode()
    path = root / name
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f'Frozen cohort artifact changed: {name}')
        return file_hash(path)
    return atomic_write(path, content)


def prepare_demo(config: dict, output: Path, *, sample_size: int = 2_000,
                 expected_records: int = 133_885, expected_exclusions: int = 3_054) -> Path:
    """Build full provenance and initialize with sampled development records only."""
    records, labels, ledger = load_source(config, expected_qm9_records=expected_records,
                                          expected_exclusions=expected_exclusions)
    inputs = [(record.source_record_id, record.input_smiles) for record in records]
    if len(inputs) + len(ledger) != expected_records:
        raise ValueError('QM9 accepted and excluded counts do not cover the archive')
    reservation = reserve_groups(inputs, _source_hashes(config))
    reserved = set(reservation['union']['ids'])
    sample_ids = sample_development_ids((ident for ident, _ in inputs if ident not in reserved), sample_size)
    root = output / 'cohort'
    artifacts = {
        name: _save_cohort(root, name, value) for name, value in {
            'accepted_inputs.json': inputs, 'exclusions.json': ledger,
            'future_reservations.json': reservation, 'sample_ids.json': sample_ids,
        }.items()
    }
    manifest = {
        'version': COHORT_VERSION, 'source_hashes': _source_hashes(config), 'source_urls': SOURCES,
        'curation_rules': {**CURATION_RULES, 'archive_records': expected_records, 'official_exclusions': expected_exclusions},
        'artifacts_sha256': artifacts, 'accepted_count': len(inputs), 'excluded_count': len(ledger),
        'reason_counts': dict(Counter(row['reason'] for row in ledger)),
        'sample_size': sample_size, 'sample_rule': 'SHA-256 of UTF-8 m01-v1|<source_record_id>, then lexical ID',
    }
    manifest_hash = _save_cohort(root, 'manifest.json', manifest)
    config = validate({**config, 'development': {
        'cohort_version': COHORT_VERSION, 'validation_only': True, 'provenance_sha256': manifest_hash,
        'reservation_sha256': hashed(reservation), 'sample_sha256': hashed(sample_ids),
    }})
    by_id = {record.source_record_id: record for record in records}
    curated = ([by_id[ident] for ident in sample_ids], {ident: labels[ident] for ident in sample_ids}, [])
    return initialize(config, output / 'experiment', curated=curated, reservation=reservation)


def verify_demo(s: Store, config: dict, cohort_root: Path) -> dict:
    """Check provenance, reserved groups, sampled input identities and local partitions."""
    resolved = s.meta('config')
    development = resolved.get('development', {})
    if development.get('cohort_version') != COHORT_VERSION or validate({**config, 'development': development}) != resolved:
        raise ValueError('Existing demo configuration differs')
    manifest_path = cohort_root / 'manifest.json'
    if file_hash(manifest_path) != development['provenance_sha256']:
        raise ValueError('Frozen cohort manifest changed')
    manifest = json.loads(manifest_path.read_text())
    for name, digest in manifest['artifacts_sha256'].items():
        if file_hash(cohort_root / name) != digest:
            raise ValueError(f'Frozen cohort artifact changed: {name}')
    inputs = json.loads((cohort_root / 'accepted_inputs.json').read_text())
    reservation = json.loads((cohort_root / 'future_reservations.json').read_text())
    if hashed(reservation) != development['reservation_sha256']:
        raise ValueError('Frozen future reservation hash changed')
    if reserve_groups(inputs, _source_hashes(config)) != reservation:
        raise ValueError('Frozen future reservation membership changed')
    ids = json.loads((cohort_root / 'sample_ids.json').read_text())
    reserved = set(reservation['union']['ids'])
    sample = sample_development_ids((ident for ident, _ in inputs if ident not in reserved), manifest['sample_size'])
    if ids != sample or hashed(ids) != development['sample_sha256']:
        raise ValueError('Frozen sample membership changed')
    rows = s.rows('SELECT id, record FROM molecules ORDER BY id')
    records = [json.loads(row['record']) for row in rows]
    actual = [(row['source_record_id'], row['input_smiles']) for row in records]
    by_id = dict(inputs)
    if actual != [(ident, by_id[ident]) for ident in sorted(ids)] or development_inputs(actual, reservation) != actual:
        raise ValueError('Experiment membership differs from the frozen development sample')
    partitions = [freeze([MolecularRecord(**record) for record in records], resolved, repeat)
                  for repeat in range(len(resolved['repeat_seeds']))]
    if partitions != s.meta('partitions') or s.meta('features')['ids'] != sorted(ids):
        raise ValueError('Frozen demo feature or partition membership changed')
    for repeat, partition in enumerate(partitions):
        db_rows = s.rows('SELECT id, origin, group_key FROM partitions WHERE repeat=? ORDER BY id', (repeat,))
        expected = [{'id': row['source_record_id'], 'origin': row['origin'], 'group_key': row['group_key']}
                    for row in partition['rows']]
        if db_rows != expected:
            raise ValueError('Frozen SQL partition membership changed')
    return manifest


def save_trace(s: Store, output: Path) -> Path:
    """Join the pre-query decision to committed delivery and validation metrics."""
    path, _ = s.verified_artifact('trace/pre_acquisition.json', 'pre_acquisition_trace')
    decision = json.loads(path.read_text())
    ident = decision['source_record_id']
    query = "SELECT l.value FROM labels l JOIN attempts a USING (repeat,strategy,id,attempt) WHERE l.repeat=0 AND l.strategy='uncertainty' AND a.round=1 AND l.id=?"
    revealed = s.rows(query, (ident,))[0]['value']
    checkpoints = s.rows("SELECT m.data, c.metadata FROM metrics m JOIN checkpoints c USING (repeat,strategy,round) WHERE m.repeat=0 AND m.strategy='uncertainty' AND m.evaluator='committee' AND m.partition='validation' AND m.round IN (0,1) ORDER BY m.round")
    before, after = [(json.loads(row['metadata'])['label_count'], json.loads(row['data'])) for row in checkpoints]
    change = after[1]['MAE_eV'] - before[1]['MAE_eV']
    result = {'pre_acquisition': decision, 'revealed_gap_ev': revealed,
              'validation': {'before': {'label_count': before[0], **before[1]},
                             'after': {'label_count': after[0], **after[1]}, 'change_mae_ev': change}}
    atomic_write(output / 'trace.json', canonical(result).encode())
    members = ', '.join(f'{value:.6f}' for value in decision['member_predictions_ev'])
    prose = f'''# Why the uncertainty arm selected {ident}

## Before the query

- Input SMILES `{decision['input_smiles']}`.
- Model input uses 28 `input_2d_v2` descriptors and 2,048 binary Morgan bits (radius 2 with chirality).
- Round {decision['checkpoint_round']} checkpoint SHA-256 `{decision['checkpoint_sha256']}`.
- Five forest predictions in eV are {members}. Their mean is {decision['mean_ev']:.6f} eV and their sample SD is {decision['sample_sd_ev']:.6f} eV.
- The molecule ranked {decision['rank']} of {decision['candidate_count']} candidates. The selector ranks by descending sample SD and breaks ties by lexical ID.

## After the committed batch was queried

The revealed QM9 gap was **{revealed:.6f} eV**. Committee MAE on the same {before[1]['n']} validation molecules changed from **{before[1]['MAE_eV']:.6f} eV** at {before[0]} training labels to **{after[1]['MAE_eV']:.6f} eV** at {after[0]} training labels. The signed change after refitting was **{change:+.6f} eV**.

Follow `features.py`, `models.py`, `acquisition.py`, `oracle.py` and `evaluation.py` in `src/active_learning/`. The frozen pre-query evidence is under `experiment/trace/` and the joined values are in `trace.json`.

This single validation split demonstrates how the workflow selects and evaluates molecules. It cannot establish an acquisition advantage, uncertainty calibration, external generalization or DFT savings.
'''
    path = output / 'trace.md'
    atomic_write(path, prose.encode())
    return path


def demo(output: Path | str, raw_dir: Path | str | None = None, *, failpoint: str | None = None) -> dict:
    """Prepare or reopen a demo, run paired trajectories, and render saved evidence."""
    started = perf_counter()
    output = Path(output).resolve()
    config = resolve_config(Path(raw_dir) if raw_dir is not None else output / 'raw', offline=raw_dir is not None)
    experiment = output / 'experiment'
    if not experiment.exists():
        prepare_demo(config, output)
    with Store(experiment) as s:
        manifest = verify_demo(s, config, output / 'cohort')
        if manifest['sample_size'] != 2_000:
            raise ValueError('Demo requires exactly 2,000 sampled records')
        run(s, failpoint=failpoint)
        checkpoints = s.rows('SELECT strategy, round, metadata FROM checkpoints ORDER BY strategy,round')
        budgets = [(row['strategy'], row['round'], json.loads(row['metadata'])['label_count']) for row in checkpoints]
        expected = [(arm, round_number, count) for arm in ('random', 'uncertainty')
                    for round_number, count in enumerate((100, 125, 150))]
        score_counts = s.rows('SELECT partition, COUNT(*) AS count FROM metrics GROUP BY partition')
        if budgets != expected or score_counts != [{'partition': 'validation', 'count': 24}]:
            raise ValueError('Unexpected demo checkpoint count, budgets or evaluation scores')
        from .reporting import report
        result = report(s)
        result['trace'] = str(save_trace(s, output))
        selections = [
            {'repeat': row['repeat'], 'strategy': row['strategy'], 'round': row['round'], **json.loads(row['detail'])}
            for row in s.rows('SELECT repeat,strategy,round,detail FROM selections')
        ]
        selections.sort(key=lambda row: (row['repeat'], row['strategy'], row['round'], row['selection_order']))
        selection_path = output / 'ordered_selections.json'
        atomic_write(selection_path, canonical(selections).encode())
        result['ordered_selections'] = str(selection_path)
    resources = {
        'python': platform.python_version(), 'packages': {name: version(name) for name in (
            'numpy', 'scipy', 'scikit-learn', 'rdkit', 'pandas', 'matplotlib', 'threadpoolctl')},
        'uv_lock_sha256': file_hash(PROJECT / 'uv.lock'),
        'wall_seconds': perf_counter() - started,
        'output_disk_bytes': sum(path.stat().st_size for path in output.rglob('*')
                                 if path.is_file() and path != output / 'resources.json'),
        'peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (1 if sys.platform == 'darwin' else 1024),
        'measurement_scope': 'Wall time for this invocation through report and trace generation; '
                             'process lifetime peak RSS; apparent file size under output except resources.json. '
                             'Includes raw files under output; excludes external raw directory and the Python environment.',
    }
    atomic_write(output / 'resources.json', canonical(resources).encode())
    result['resources'] = str(output / 'resources.json')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, help='Directory for the cohort, experiment and report')
    parser.add_argument('--raw-dir', type=Path, help='Use locally available pinned raw files without network access')
    args = parser.parse_args()
    print(json.dumps(demo(args.output, args.raw_dir), indent=2))


if __name__ == '__main__':
    main()
