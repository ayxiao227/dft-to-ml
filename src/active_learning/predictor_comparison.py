"""Compare six predictors on frozen nested QM9 labels and a shared validation set."""
import argparse
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter

import numpy as np

from src.qm9 import PROTOCOL
from src.splits import chemical_group
from .artifacts import atomic_write, file_hash
from .config import canonical, hashed, seed_for
from .diversity_pilot import M01_HASHES, _writer, read_m01, requested_labels
from .partitioning import development_inputs
from .predictor_features import ADDITIONS, CONJUGATION, GraphFeatures, build_features
from .qm9_demo import PROJECT, resolve_config
from .xtb import Engine, geometry_identity, load_record, measure, resolve_engine, save_record

VERSION = 'qm9-predictors-m03-v1'
BUDGETS = (200, 600, 1200)
M02_PARTITION_SHA256 = '4f617680cfc82f3a1ece63df3721f5ae787b4e08a47588af7f5e71d397f14e34'
EXPECTED = {
    '200': 'b0627379d04b660157533904138029521f85067f07ec762c0af9fe9dc0339cc6',
    '600': '0681460138960d8735892f49654318b7fef7f11570c5ae02c67db534dea611cf',
    '1200': '6bf453a0f12c10250f15d9e700c8b4f8a9acd71129019c3240ed1426a90128bb',
    'full_order': '5103085b712787f5b8c68a34486c54fd2a999852b9fcaa3df24365a2970e0374',
    'validation': '1deecd40ca99306be9b3c3913784da61f96aacea3f8f495cd798ee07e4659df3',
}
TRIAL_COUNT = 20
FOREST_SEED = seed_for(42, 0, 0, 'downstream_rf')


@dataclass(frozen=True)
class Membership:
    """Frozen training order and the only graphs that may be featurized or labeled."""
    order: list[str]
    validation: list[str]
    inputs: dict[str, str]
    group_counts: dict
    budgets: tuple[int, ...] = BUDGETS

    def evidence(self) -> dict:
        prefixes = {str(budget): self.order[:budget] for budget in self.budgets}
        return {'full_order': self.order, 'prefixes': prefixes, 'validation': self.validation,
                'hashes': {name: hashed(ids) for name, ids in {**prefixes, 'full_order': self.order,
                                                              'validation': self.validation}.items()},
                'group_counts': self.group_counts,
                'seeds': {'initial': seed_for(42, 0, 0, 'initial'),
                          'random_order': seed_for(42, 0, 1, 'm03_random_order'), 'forest': FOREST_SEED}}


def freeze_membership(partitions: dict, accepted: list[list[str]], reservation: dict, m01: dict,
                      budgets: tuple[int, ...] = BUDGETS) -> Membership:
    """Replay the start and nested random order, with an independent leakage check."""
    rows = partitions['rows']
    if partitions['sha256'] != hashed(rows):
        raise ValueError('M02 input partition membership hash differs')
    inputs = {row['source_record_id']: row['input_smiles'] for row in rows}
    accepted_by_id = dict(accepted)
    if len(inputs) != len(rows) or len(accepted_by_id) != len(accepted):
        raise ValueError('Duplicate M02 or M01 source ID')
    if len(set(inputs.values())) != len(inputs):
        raise ValueError('Duplicate M02 input graph')
    m01_ids = {row['source_record_id'] for row in m01['rows']}
    m01_groups = {row['group_key'] for row in m01['rows'] if row['origin'] in ('validation', 'final')}
    excluded = {'union': {'ids': m01_ids | set(reservation['union']['ids']),
                          'groups': m01_groups | set(reservation['union']['groups'])}}
    if len(development_inputs(inputs.items(), excluded)) != len(rows):
        raise ValueError('M02 partition includes a reserved ID or chemical group')
    by_role = {role: [] for role in ('initial', 'pool', 'validation')}
    groups = {role: set() for role in by_role}
    for row in rows:
        ident, smiles, group, role = (row[key] for key in ('source_record_id', 'input_smiles', 'group_key', 'role'))
        if role not in by_role or accepted_by_id.get(ident) != smiles or chemical_group(smiles) != group:
            raise ValueError(f'M02 input identity or group differs for {ident}')
        by_role[role].append(ident)
        groups[role].add(group)
    if not by_role['validation'] or (groups['initial'] | groups['pool']) & groups['validation']:
        raise ValueError('M02 validation groups are empty or overlap training groups')
    development = sorted(by_role['initial'] + by_role['pool'])
    if not budgets or tuple(sorted(set(budgets))) != budgets or not 0 < budgets[0] <= budgets[-1] <= len(development):
        raise ValueError('Invalid nested M03 label budgets')
    start = np.random.default_rng(seed_for(42, 0, 0, 'initial')).choice(development, budgets[0], replace=False).tolist()
    if set(start) != set(by_role['initial']):
        raise ValueError('M03 initial draw differs from the M02 initial set')
    pool = np.random.default_rng(seed_for(42, 0, 1, 'm03_random_order')).permutation(sorted(by_role['pool'])).tolist()
    order = start + pool
    validation = sorted(by_role['validation'])
    selected = {ident: inputs[ident] for ident in sorted(order[:budgets[-1]] + validation)}
    return Membership(order, validation, selected, {'development': len(groups['initial'] | groups['pool']),
                                                    'validation': len(groups['validation'])}, budgets)


def verified_membership(demo_dir: Path, pilot_dir: Path, config: dict) -> Membership:
    """Verify public M01 and input-only M02 bytes before trusting their membership."""
    accepted, reservation, m01 = read_m01(demo_dir, config['source'])
    path = pilot_dir / 'decision/partitions.json'
    if not path.is_file() or file_hash(path) != M02_PARTITION_SHA256:
        raise ValueError('Missing or altered M02 input partition')
    frozen = freeze_membership(json.loads(path.read_text()), accepted, reservation, m01)
    if (frozen.evidence()['hashes'] != EXPECTED or len(frozen.order) != 5137 or len(frozen.validation) != 863 or
            len(frozen.inputs) != 2063 or frozen.group_counts['validation'] != 336 or FOREST_SEED != 1948476221):
        raise ValueError('Replayed M03 membership differs from the pinned reference')
    return frozen


def _immutable(path: Path, value: dict) -> None:
    content = canonical(value).encode()
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f'Frozen M03 artifact differs: {path.name}')
    else:
        atomic_write(path, content)


def _metadata(config: dict, membership: Membership, features: GraphFeatures, engine: Engine) -> dict:
    geometry = geometry_identity('', '')
    return {'version': VERSION, 'source': config['source'], 'qm9_protocol': PROTOCOL, 'target_units': 'eV',
            'm01_sha256': M01_HASHES, 'm02_partition_sha256': M02_PARTITION_SHA256,
            'membership_hashes': membership.evidence()['hashes'],
            'geometry_policy': {key: geometry[key] for key in ('rdkit', 'policy', 'charge', 'uhf', 'threads', 'coordinate_unit')},
            'geometry_seed_rule': "seed_for(42, 0, 0, ['m03_etkdg', source_record_id])",
            'predictors': ['rf', 'rf_conjugation', 'rf_all', 'xtb', 'xtb_offset', 'xtb_delta_rf'],
            'features': {'baseline': list(features.baseline.names), 'conjugation': list(CONJUGATION),
                         'all_additions': list(CONJUGATION + ADDITIONS), 'settings_sha256': features.baseline.settings_hash},
            'forest': {**config['models'], 'seed': FOREST_SEED, 'bootstrap': False, 'threads': 1},
            'engine': engine.identity, 'engine_path': str(engine.executable), 'parameter_dir': str(engine.parameter_dir),
            'python': platform.python_version(), 'packages': {name: version(name) for name in
                       ('numpy', 'scipy', 'scikit-learn', 'rdkit', 'matplotlib', 'threadpoolctl')},
            'uv_lock_sha256': file_hash(PROJECT / 'uv.lock'), 'split': 'm02_grouped_validation', 'seed': 42,
            'trial_size': TRIAL_COUNT, 'stretch_model_ran': False}


def _trial_evidence(rows: list[dict], union_count: int, contract: str) -> dict:
    # The cold projection charges failed generation and subprocess attempts too.
    costs = [row['embedding_seconds'] + row['xtb_seconds'] for row in rows]
    count = len(costs)
    total = sum(costs)
    statuses = Counter(row['xtb_status'] for row in rows)
    checks = [{k: v for k, v in row.items() if not k.endswith('_cache_hit')} for row in rows]
    return {'contract': contract, 'rows': checks, 'cache_hits_at_trial': {
                'embedding': sum(row['embedding_cache_hit'] for row in rows), 'xtb': sum(row['xtb_cache_hit'] for row in rows)},
            'attempted': count, 'xtb_attempted': sum(row['xtb_key'] is not None for row in rows),
            'statuses': dict(statuses), 'total_original_seconds': total, 'mean_seconds_per_molecule': total / count,
            'projected_union_seconds': (total / count) * union_count, 'union_count': union_count,
            'successful': statuses['ok'], 'inspection_example': next((row['source_record_id'] for row in rows if row['xtb_status'] == 'ok'), None)}


def measure_trial(path: Path, cache: Path, engine: Engine, inputs: dict[str, str], ids: list[str], contract: str) -> tuple[dict, list[dict]]:
    """Seal the timing trial, verify its original attempts, and stop on systemic errors."""
    previous = load_record(path) if path.exists() else None
    if previous and (previous.get('contract') != contract or [row['source_record_id'] for row in previous['rows']] != ids[:previous['attempted']]):
        raise ValueError('Existing M03 trial does not match the frozen membership or engine')
    rows = []
    for ident in ids:
        if previous:
            expected = previous['rows'][len(rows)] if len(rows) < previous['attempted'] else None
            if expected is None or not (cache / 'embedding' / f"{expected['embedding_key']}.json").is_file() or (
                    expected['xtb_key'] and not (cache / 'singlepoints' / f"{expected['xtb_key']}.json").is_file()):
                raise ValueError('M03 trial cache entry is missing')
        row = measure(cache, engine, ident, inputs[ident])
        rows.append(row)
        if row['xtb_status'] == 'contract_error':
            break
    result = _trial_evidence(rows, len(inputs), contract)
    if previous:
        if {key: val for key, val in previous.items() if key != 'cache_hits_at_trial'} != {
                key: val for key, val in result.items() if key != 'cache_hits_at_trial'}:
            raise ValueError('M03 trial cache evidence differs from the sealed timing trial')
        result = previous
    else:
        save_record(path, result)
    if rows[-1]['xtb_status'] == 'contract_error':
        raise ValueError(f"M03 trial rejected {rows[-1]['source_record_id']}: {rows[-1]['failure_reason']}")
    if not result['successful']:
        raise ValueError('M03 timing trial had no successful xTB single points')
    return result, rows


def run_comparison(demo_dir: Path, pilot_dir: Path, raw_dir: Path, executable: Path, output: Path,
                   *, cache: Path | None = None, parameter_dir: Path | None = None,
                   trial_only: bool = False, timeout_seconds: float = 120.) -> dict:
    """Verify the frozen source, run or reuse the trial, then optionally scale."""
    started = perf_counter()
    demo_dir, pilot_dir, raw_dir, output = (path.resolve() for path in (demo_dir, pilot_dir, raw_dir, output))
    cache = (cache or output.with_name(output.name + '-cache')).resolve()
    engine_path = executable.resolve()
    parameters = (parameter_dir or engine_path.parent.parent / 'share/xtb').resolve()
    protected = (demo_dir, pilot_dir, raw_dir, engine_path.parent, parameters)
    if any(left.is_relative_to(right) or right.is_relative_to(left)
           for left, right in [(output, cache), *((path, source) for path in (output, cache) for source in protected)]):
        raise ValueError('M03 output, cache and input directories must be separate')
    with _writer(output), _writer(cache):
        engine = resolve_engine(executable, parameter_dir, timeout_seconds)
        config = resolve_config(raw_dir, offline=True)
        membership = verified_membership(demo_dir, pilot_dir, config)
        features = build_features(membership.inputs, config)
        metadata = _metadata(config, membership, features, engine)
        _immutable(output / 'config.json', metadata)
        _immutable(output / 'ids.json', membership.evidence())
        trial, trial_rows = measure_trial(output / 'trial.json', cache, engine, membership.inputs,
                                          membership.order[:TRIAL_COUNT], hashed(metadata))
        if trial_only:
            return {'trial': str(output / 'trial.json'), 'successes': trial['successful'],
                    'mean_seconds_per_molecule': trial['mean_seconds_per_molecule'],
                    'projected_union_seconds': trial['projected_union_seconds'],
                    'inspection_example': trial['inspection_example'],
                    'invocation_wall_seconds': perf_counter() - started, 'cache': str(cache)}
        from .predictor_report import scale_and_report
        return scale_and_report(output, cache, config, metadata, membership, features, engine, trial_rows, started)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('demo-dir', 'pilot-dir', 'raw-dir', 'xtb', 'output'):
        parser.add_argument(f'--{flag}', required=True, type=Path)
    parser.add_argument('--cache', type=Path, help='Separate verified cache (defaults to OUTPUT-cache)')
    parser.add_argument('--parameter-dir', type=Path, help='xTB share/xtb directory')
    parser.add_argument('--timeout-seconds', type=float, default=120.)
    parser.add_argument('--trial-only', action='store_true', help='Stop after verifying the 20 timing-trial attempts')
    args = parser.parse_args()
    try:
        result = run_comparison(args.demo_dir, args.pilot_dir, args.raw_dir, args.xtb, args.output, cache=args.cache,
                                parameter_dir=args.parameter_dir, trial_only=args.trial_only, timeout_seconds=args.timeout_seconds)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(2, f'error: {exc}\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
