"""Freeze the M04 acquisition study using only pinned input graphs and partitions."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from src.schema import molecule_key
from src.splits import chemical_group
from .artifacts import atomic_write
from .config import canonical, hashed
from .diversity_pilot import M01_HASHES, read_m01
from .partitioning import paired_starts
from .predictor_comparison import M02_PARTITION_SHA256
from .qm9_demo import CONFIG
from .selectedml import provenance

PROTOCOL = CONFIG.with_name('qm9_m04.json')
PROTOCOL_SHA256 = 'a65e15a312062fac3c2091e264dd61817e15e9f63113b8dc47ff730089196233'
DEMO_SHA256 = '69c80f3e3c5f0d7aad2f6dcafb183368245c213b6ad21bbcdd3c0641d657fd9d'


def pinned_json(path: Path, expected: str) -> dict:
    """Parse the same bytes whose digest was verified."""
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f'Changed study input or protocol: {path}')
    return json.loads(data)


def population(accepted: list, reservation: dict, demo: dict, pilot: dict) -> tuple[dict, dict, dict]:
    """Recompute topology once per input. Never mix another panel's final IDs into development."""
    smiles = dict(accepted)
    if (len(smiles) != len(accepted) or len(set(smiles.values())) != len(accepted)
            or any(not i or not s for i, s in accepted)):
        raise ValueError('Duplicate or missing input ID or graph')
    groups = {i: chemical_group(s) for i, s in accepted}
    all_groups = set(groups.values())
    if (reservation['cohort_group_count'] != len(all_groups)
            or reservation['cohort_molecule_count'] != len(groups)):
        raise ValueError('Cohort group or molecule count changed')

    def reserved_ids(panel: dict) -> list[str]:
        keys = set(panel['groups'])
        ids = sorted(i for i, g in groups.items() if g in keys)
        if (not keys <= all_groups or sorted(keys) != panel['groups']
                or hashed(panel['groups']) != panel['groups_sha256']
                or len(keys) != panel['group_count'] or len(ids) != panel['molecule_count']):
            raise ValueError('Inconsistent reserved group membership')
        return ids

    finals = {p['seed']: reserved_ids(p) for p in reservation['splits']}
    union = reservation['union']
    held = reserved_ids(union)
    if (len(finals) != len(reservation['splits']) or held != union['ids']
            or hashed(held) != union['ids_sha256'] or set(held) != set().union(*finals.values())):
        raise ValueError('Invalid final panel union')
    barred = set(union['groups'])
    prior = set()
    local_holdout = set()
    for r in demo['rows']:
        i = r['source_record_id']
        if (i in prior or i not in smiles or groups[i] != r['group_key'] or groups[i] in barred
                or molecule_key(smiles[i]) != r['input_structure_key']):
            raise ValueError('Invalid M01 sample membership')
        prior.add(i)
        if r['origin'] in ('validation', 'final'):
            local_holdout.add(groups[i])
    excluded = prior.union(held)
    excluded_groups = barred | local_holdout
    fresh = {i: g for i, g in groups.items() if i not in excluded and g not in excluded_groups}
    for r in pilot['rows']:
        i = r['source_record_id']
        if i not in fresh or fresh[i] != r['group_key'] or smiles[i] != r['input_smiles']:
            raise ValueError('Invalid M02 membership or graph')
        del fresh[i]
    return groups, fresh, finals


def overlap(sets: dict[int, list[str]], groups: dict[str, str]) -> list[dict]:
    """Shared groups can include distinct molecules even when ID sets do not overlap."""
    result = []
    for a, b in combinations(sets, 2):
        ga = {groups[i] for i in sets[a]}
        gb = {groups[i] for i in sets[b]}
        result.append({'seeds': [a, b], 'molecule_count': len(set(sets[a]).intersection(sets[b])),
                       'group_count': len(ga & gb)})
    return result


def memberships(protocol: dict, groups: dict, fresh: dict, finals: dict) -> dict:
    """Record each universe once. Pool hashes cover the sorted universe minus that start."""
    if (hashed(sorted(fresh)) != protocol['fresh_ids_sha256']
            or list(finals) != [s['final_seed'] for s in protocol['splits']]):
        raise ValueError('Development IDs or reserved panels differ from the lock')

    def role(ids: list[str], *, store: bool = True) -> dict:
        keys = sorted({groups[i] for i in ids})
        result = {'molecule_count': len(ids), 'ids_sha256': hashed(ids),
                  'group_count': len(keys), 'groups_sha256': hashed(keys)}
        if store:
            result['ids'] = ids
        return result

    splits = []
    for spec in protocol['splits']:
        training, validation, draws = paired_starts(
            fresh, spec['validation_seed'], protocol['validation_group_fraction'],
            protocol['repeat_seeds'], protocol['budgets'], protocol['acquisition']['shortlist_size'])
        final = finals[spec['final_seed']]
        if [len(training), len(validation), len(final)] != spec['expected_rows']:
            raise ValueError('Unexpected training, validation or final size')
        group_sets = [{groups[i] for i in ids} for ids in (training, validation, final)]
        if any(a & b for a, b in combinations(group_sets, 2)):
            raise ValueError('Split contains overlapping groups')
        starts = dict(zip(protocol['repeat_seeds'], draws, strict=True))
        entries = []
        for seed, initial in starts.items():
            pool = sorted(set(training).difference(initial))
            entries.append({'seed': seed, 'initial': role(initial), 'pool': role(pool, store=False)})
        splits.append({'final_seed': spec['final_seed'], 'validation_seed': spec['validation_seed'],
                       'training': role(training), 'validation': role(validation), 'final': role(final),
                       'starts': entries, 'start_overlap': overlap(starts, groups)})
    return {'splits': splits, 'final_overlap': overlap(finals, groups),
            'fresh': role(sorted(fresh), store=False), 'cohort_groups_sha256': hashed(groups)}


def summary(plan: dict, digest: str) -> str:
    lines = ['# QM9 acquisition study plan', '',
             'Input-only preflight. No label reads, training, acquisition or scoring.', '',
             'Fresh development IDs exclude earlier examples and the entire pilot. Other molecules '
             'with the same topology as a pilot molecule may still appear in development.', '',
             'Each cell gives molecules / chemical groups. Each training universe includes its starting labels.', '',
             '| Final seed | Validation seed | Training | Validation | Reserved final |',
             '|---:|---:|---:|---:|---:|']
    for s in plan['splits']:
        counts = [f"{s[k]['molecule_count']:,} / {s[k]['group_count']:,}" for k in ('training', 'validation', 'final')]
        lines.append(f"| {s['final_seed']} | {s['validation_seed']} | " + ' | '.join(counts) + ' |')
    lines.extend(['', 'Each split has three paired starts of 200 labels. Arms A–D share each start. '
                  'The four arms plan ten batches of 100, for 36 trajectories and 396 checkpoints.', '',
                  'All reserved panels are excluded together from development. They overlap, so their '
                  'errors cannot be treated as independent. Group separation cannot ensure low fingerprint similarity.',
                  '', '## Shared final membership', ''])
    for pair in plan['final_overlap']:
        a, b = pair['seeds']
        lines.append(f"- {a} and {b} share {pair['molecule_count']:,} molecules in {pair['group_count']:,} groups.")
    lines.extend(['', 'Random remains the default. The planned primary comparison is the mean D minus A '
                  'MAE over the label curve. See [protocol](protocol.json) and [memberships](memberships.json).',
                  '', f'Scientific digest `{digest}`.', ''])
    return '\n'.join(lines)


def run(demo_dir: Path, pilot_dir: Path, output: Path) -> Path:
    """Write a new plan. Only a complete plan has a manifest."""
    output = output.resolve()
    for source in (demo_dir.resolve(), pilot_dir.resolve()):
        if output.is_relative_to(source) or source.is_relative_to(output) or output.exists():
            raise ValueError('Choose a new output path separate from the input directories')
    protocol = pinned_json(PROTOCOL, PROTOCOL_SHA256)
    demo = pinned_json(CONFIG, DEMO_SHA256)
    accepted, reservation, m01 = read_m01(demo_dir, demo['source'])
    pilot = pinned_json(pilot_dir / 'decision/partitions.json', M02_PARTITION_SHA256)
    groups, fresh, finals = population(accepted, reservation, m01, pilot)
    plan = memberships(protocol, groups, fresh, finals)
    protocol['input_sha256'] = {**M01_HASHES, 'decision/partitions.json': M02_PARTITION_SHA256,
                                'qm9_demo.json': DEMO_SHA256, 'qm9_m04.json': PROTOCOL_SHA256}
    protocol['source'] = demo['source']
    digest = hashed({'protocol': protocol, 'memberships': plan})
    output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name, data in [('protocol.json', canonical(protocol)), ('memberships.json', canonical(plan)),
                       ('report.md', summary(plan, digest))]:
        hashes[name] = atomic_write(output / name, data.encode())
    manifest = {**provenance(), 'scientific_sha256': digest, 'artifacts_sha256': hashes}
    atomic_write(output / 'manifest.json', canonical(manifest).encode())
    return output / 'report.md'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('demo-dir', 'pilot-dir', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    try:
        print(run(**vars(parser.parse_args())))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f'error: {exc}\n')


if __name__ == '__main__':
    main()
