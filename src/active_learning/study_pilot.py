"""Resource gate for the first paired M04 batch. Only training targets are accessible."""
import argparse
from hashlib import sha256
from inspect import getsource
from itertools import combinations
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from src.feature_registry import INPUT_FEATURES
from src.splits import chemical_group
from . import acquisition, acquisition_study as study, diversity_pilot as pilot, features, models
from .config import canonical, hashed, seed_for, validate
from .qm9_demo import resolve_config
from .records import MolecularRecord
from .selectedml import provenance
from .selectedml_report import peak_rss

LOCK = '53cc64ae7a700e36be072f1b6eacc73e3bec22e5bc1f23b2d2b8bac0edf4b658'
VERSION = 'm04-paired-pilot-v1'
STAGES = ('features', 'initial', 'common', 'decisions', 'delivery', *pilot.ARMS, 'complete')
ARRAYS = ('features_work.npy', 'binary_work.npy')


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def inputs(plan_dir: Path, demo_dir: Path, raw_dir: Path) -> tuple[dict, dict, list]:
    """Authenticate the full lock before restricting to one training universe."""
    manifest = read(plan_dir / 'manifest.json')
    files = manifest['artifacts_sha256']
    if set(files) != {'protocol.json', 'memberships.json', 'report.md'}:
        raise ValueError('Incomplete preflight manifest')
    for name, digest in files.items():
        pilot._verify_file(plan_dir / name, digest)
    protocol = read(plan_dir / 'protocol.json')
    plan = read(plan_dir / 'memberships.json')
    expected = study.pinned_json(study.PROTOCOL, study.PROTOCOL_SHA256)
    demo = study.pinned_json(study.CONFIG, study.DEMO_SHA256)
    if (manifest['scientific_sha256'] != LOCK or hashed({'protocol': protocol, 'memberships': plan}) != LOCK
            or any(protocol[k] != v for k, v in expected.items()) or protocol['source'] != demo['source']):
        raise ValueError('Not the approved M04 lock')
    accepted, reservation, _ = pilot.read_m01(demo_dir, demo['source'])
    split = plan['splits'][0]
    start = split['starts'][0]
    universe = split['training']['ids']
    initial = start['initial']['ids']
    panel = set(split['final']['ids'])
    val = set(split['validation']['ids'])
    pool = sorted(set(universe) - set(initial))
    if ((split['final_seed'], start['seed']) != (1001, 42) or len(universe) != 26533 or len(pool) != 26333
            or universe != sorted(set(universe)) or set(universe) & (panel | val) or panel & val
            or initial != np.random.default_rng(42).choice(universe, 200, replace=False).tolist()):
        raise ValueError('M04 membership or direct draw changed')
    graphs = dict(accepted)
    training = {i: graphs[i] for i in universe}
    groups = {i: chemical_group(s) for i, s in training.items()}
    union = reservation['union']
    if (set(training).intersection(union['ids']) or set(groups.values()).intersection(union['groups'])
            or set(groups.values()).intersection(chemical_group(graphs[i]) for i in val)):
        raise ValueError('Holdout leakage in training universe')
    for role, ids in [(split['training'], universe), (start['initial'], initial), (start['pool'], pool)]:
        keys = sorted({groups[i] for i in ids})
        if (role['ids_sha256'] != hashed(ids) or role['molecule_count'] != len(ids)
                or role['groups_sha256'] != hashed(keys) or role['group_count'] != len(keys)):
            raise ValueError('Training membership mismatch')
    config = resolve_config(raw_dir, offline=True)
    config['repeat_seeds'] = protocol['repeat_seeds']
    config['budgets'] = dict(protocol['budgets'], max_attempts=1200)
    config['acquisition']['strategies'] = list(pilot.ARMS.values())
    if (protocol['arms'] != pilot.ARMS or config['representation'] != protocol['representation']
            or config['resources']['threads'] != protocol['threads']
            or any(config['models'][k] != protocol['models'][k] for k in ('members','trees','max_depth','min_samples_leaf','max_features'))
            or any(config['acquisition'][k] != protocol['acquisition'][k] for k in ('chunk_size','candidate_cap','shortlist_cap'))):
        raise ValueError('Model or acquisition settings changed')
    return validate(config), training, initial


def binding(config: dict, graphs: dict, initial: list, audit: dict) -> dict:
    """Keep unrelated Git changes out of the numerical compatibility check."""
    numerical = ('models.py', 'features.py', 'acquisition.py', 'descriptors.py', 'feature_registry.py',
                 'qm9.py', 'schema.py', 'records.py', 'config.py', 'diversity_pilot.py')
    return {'version': VERSION, 'lock': LOCK, 'split': 1001, 'seed': 42, 'config': config,
            'inputs_sha256': hashed(graphs), 'initial_ids': initial,
            'runtime': {k: audit[k] for k in ('os', 'architecture', 'python', 'packages', 'uv_lock_sha256')},
            'numerical_code': {p: h for p, h in audit['source_sha256'].items() if Path(p).name in numerical}}


def check_history(root: Path) -> None:
    """Only an ordered prefix may exist. Never silently repair a missing prerequisite."""
    for path in root.iterdir():
        if path.is_symlink() or (path.name not in STAGES and path.name != 'writer.lock' and not path.name.startswith('.')):
            raise ValueError(f'Unexpected pilot state: {path}')
    present = tuple(name for name in STAGES if (root / name).exists())
    if present != STAGES[:len(present)]:
        raise ValueError('Missing pilot prerequisite')


def phase(root: Path, name: str, previous: str, build, extra: tuple = ()) -> tuple[dict, str]:
    """Consume verified local phases or publish the next phase by atomic rename."""
    path = root / name
    dependency = hashed([LOCK, VERSION, name, previous])
    if not path.exists():
        with TemporaryDirectory(dir=root, prefix='.work-') as temp:
            record, blobs = build(Path(temp))
            if set(blobs) != set(extra):
                raise ValueError('Unexpected stage artifacts')
            pilot._publish(path, {'record.json': canonical(record).encode(), **blobs},
                           dependency, version=VERSION)
    files = {'record.json', *extra}
    if any(p.is_symlink() for p in path.iterdir()) or {p.name for p in path.iterdir()} != files | {'manifest.json'}:
        raise ValueError(f'Invalid stage contents: {name}')
    digest = pilot._verify_phase(path, files, dependency, version=VERSION)
    return read(path / 'record.json'), digest


def matrix(root: Path, graphs: dict, context: dict, audit: dict) -> tuple[features.CandidateFeatures, str]:
    settings = context['config']['representation']
    ids = tuple(sorted(graphs))
    smiles = tuple(graphs[i] for i in ids)
    names = tuple(INPUT_FEATURES + [f'morgan_{i}' for i in range(settings['bits'])])
    feature_hash = hashed(features.metadata(settings))

    def build(stage):
        started = perf_counter()
        source = context['config']['source']['sha256']
        records = [MolecularRecord.create('qm9', i, graphs[i], source) for i in ids]
        x, _, rejected = features.featurize(records, settings, array_dir=stage)
        if (rejected or x.ids != ids or x.smiles != smiles or x.names != names or x.settings_hash != feature_hash):
            raise ValueError('Incomplete or misaligned feature matrix')
        info = {'context': context, 'audit': audit, 'graphs': graphs, 'names': names,
                'feature_hash': feature_hash, 'feature_seconds': perf_counter() - started, 'peak_bytes': peak_rss()}
        return info, {name: stage / name for name in ARRAYS}

    record, digest = phase(root, 'features', hashed(context), build, ARRAYS)
    if (record['context'] != context or record['graphs'] != graphs or tuple(record['names']) != names
            or record['feature_hash'] != feature_hash):
        raise ValueError('Feature provenance differs')
    x, bits = [np.load(root / 'features' / name, mmap_mode='r', allow_pickle=False) for name in ARRAYS]
    if x.dtype != np.float32 or bits.dtype != np.uint8 or bits.shape != (len(ids), settings['bits']):
        raise ValueError('Wrong matrix format')
    for offset in range(0, len(ids), 1024):
        subset = slice(offset, offset + 1024)
        if not np.array_equal(x[subset, len(INPUT_FEATURES):], bits[subset]):
            raise ValueError('Mismatched fingerprint matrix')
    return features.CandidateFeatures(ids, smiles, names, x, bits, feature_hash), digest


def delivery(root: Path, name: str, previous: str, ids: list, graphs: dict, config: dict) -> tuple[dict, str]:
    """Use only the verified start or sealed batch union supplied by the coordinator."""
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= graphs.keys():
        raise ValueError('Invalid delivery membership')
    requested = {i: graphs[i] for i in sorted(ids)}

    def build(_):
        started = perf_counter()
        labels = pilot.requested_labels(Path(config['source']['path']), requested)
        pilot._training_labels(labels, ids)
        return {'labels': labels, 'graphs_sha256': hashed(requested),
                'archive_seconds': perf_counter() - started, 'peak_bytes': peak_rss()}, {}

    record, digest = phase(root, name, previous, build)
    pilot._training_labels(record['labels'], ids)
    if record['graphs_sha256'] != hashed(requested):
        raise ValueError('Wrong delivery graph identities')
    return record['labels'], digest


def ranked(pool: list, means: list, stds: list, config: dict) -> dict:
    if (len(pool) != len(means) or len(pool) != len(stds) or not np.isfinite(means).all()
            or not np.isfinite(stds).all() or np.any(np.asarray(stds) < 0)):
        raise ValueError('Invalid pool scores')
    scores = dict(zip(pool, stds, strict=True))
    ranking = sorted(pool, key=lambda i: (-scores[i], i))
    shortlist = acquisition.ranked_shortlist(ranking, config['budgets']['batch'], config['acquisition']['shortlist_cap'])
    return {'pool': pool, 'committee': means, 'uncertainty': stds, 'ranking': ranking, 'shortlist': shortlist,
            'pool_sha256': hashed(pool), 'ranking_sha256': hashed(ranking), 'shortlist_sha256': hashed(shortlist),
            'predictions_sha256': hashed([pool, means, stds])}


def checkpoint(root, arm, previous, x, labels, config, pool=None) -> tuple[dict, str]:
    """Commit the common model and its scores together. Recovery needs no unpickling."""
    ids = sorted(labels)
    round_number = 0 if arm == 'common' else 1

    def build(_):
        started = perf_counter()
        bundle = models.fit(x, labels, config, 0, round_number)
        record = {'arm': arm, 'training_ids': ids, 'model': bundle['metadata'], 'fit_seconds': perf_counter()-started}
        if pool is not None:
            started = perf_counter()
            p = models.predict(bundle, x, pool, config['acquisition']['chunk_size'])
            record['scores'] = ranked(pool, p['committee'], p['uncertainty'], config)
            record['prediction_seconds'] = perf_counter()-started
        binary = models.serialize(bundle)
        record.update(model_sha256=sha256(binary).hexdigest(), peak_bytes=peak_rss())
        return record, {'model.pkl': binary}

    row, digest = phase(root, arm, previous, build, ('model.pkl',))
    meta = row['model']
    seed = config['repeat_seeds'][0]
    expected = [{'bootstrap': seed_for(seed, 0, round_number, 'outer_bootstrap', k),
                 'forest': seed_for(seed, 0, round_number, 'committee_forest', k)}
                for k in range(config['models']['members'])]
    bootstraps = []
    for member in expected:
        indices = np.random.default_rng(member['bootstrap']).integers(len(ids), size=len(ids))
        bootstraps.append(hashed([ids[k] for k in indices]))
    if meta['member_seeds'] != expected or meta['bootstrap_hashes'] != bootstraps:
        raise ValueError('Invalid committee seeds or bootstrap histories')
    if (row['arm'] != arm or row['training_ids'] != ids or meta['repeat'] != 0 or meta['round'] != round_number
            or meta['config_hash'] != hashed(config) or meta['feature_hash'] != x.settings_hash
            or meta['label_ids_hash'] != hashed(ids) or meta['labels_hash'] != hashed([[i, labels[i]] for i in ids])
            or meta['training_features_sha256'] != sha256(x.rows(ids).tobytes()).hexdigest()
            or row['model_sha256'] != read(root / arm / 'manifest.json')['files']['model.pkl']):
        raise ValueError('Wrong model checkpoint')
    if pool is not None:
        saved = row['scores']
        if saved != ranked(pool, saved['committee'], saved['uncertainty'], config):
            raise ValueError('Wrong common scores or ranking')
    return row, digest


def verify_maxmin(shortlist: list, initial: list, picks: list, x: features.CandidateFeatures, chunk: int) -> None:
    """Check every saved D pick against the current nearest distance, breaking ties lexically."""
    candidates = sorted(shortlist)
    fp = x.fingerprints(candidates)
    nearest = np.ones(len(candidates))
    for reference in x.fingerprints(initial):
        np.minimum(nearest, acquisition.distances(fp, reference, chunk), out=nearest)
    for k, pick in enumerate(picks, 1):
        j = int(np.argmax(nearest))
        if (pick['source_record_id'] != candidates[j] or pick['diversity_rank'] != k
                or pick['diversity_distance'] != nearest[j]):
            raise ValueError('Invalid D greedy choice or distance')
        nearest[j] = -1
        np.minimum(nearest, acquisition.distances(fp, fp[j], chunk), out=nearest)


def decisions(root, previous, scores, initial, x, config) -> tuple[dict, str]:
    """Use exactly one common score vector, sealing all arms before delivery."""
    pool, shortlist = scores['pool'], scores['shortlist']
    n = config['budgets']['batch']

    def scorer(candidates):
        if candidates != pool:
            raise ValueError('Changed candidate order')
        return scores['uncertainty']

    def build(_):
        batches = {}
        for arm, strategy in pilot.ARMS.items():
            start = perf_counter()
            picks, evidence = acquisition.select(strategy, pool, initial, x, n, config, 0, 1, scorer)
            if evidence.pop('candidate_ids') != pool:
                raise ValueError('Changed candidate IDs')
            batches[arm] = {'strategy': strategy, 'picks': picks, 'evidence': evidence,
                            'selection_seconds': perf_counter()-start}
        result = {'batches': batches, 'shortlist_sha256': hashed(shortlist), 'peak_bytes': peak_rss()}
        verify_choices(result, scores, initial, x, config)
        return result, {}

    row, digest = phase(root, 'decisions', previous, build)
    return verify_choices(row, scores, initial, x, config), digest


def verify_choices(row: dict, scores: dict, initial: list, x: features.CandidateFeatures, config: dict) -> dict:
    pool, shortlist = scores['pool'], scores['shortlist']
    n = config['budgets']['batch']
    sd = dict(zip(pool, scores['uncertainty'], strict=True))
    seed = config['repeat_seeds'][0]
    random = seed_for(seed, 0, 1, 'random_selection')
    control = seed_for(seed, 0, 1, 'shortlist_random')
    if set(row['batches']) != set(pilot.ARMS) or row['shortlist_sha256'] != hashed(shortlist):
        raise ValueError('Incomplete decision history')
    selected = {}
    ranks = {i: k for k, i in enumerate(scores['ranking'], 1)}
    for arm, strategy in pilot.ARMS.items():
        batch = row['batches'][arm]
        evidence = batch['evidence']
        ids = [r['source_record_id'] for r in batch['picks']]
        if (batch['strategy'] != strategy or evidence['candidate_hash'] != hashed(pool)
                or len(ids) != n or len(set(ids)) != n or not set(ids) <= ranks.keys()):
            raise ValueError(f'Invalid batch {arm}')
        if arm in ('C', 'D') and (not set(ids) <= set(shortlist) or evidence['shortlist_hash'] != hashed(shortlist)):
            raise ValueError('Inconsistent shortlist')
        if evidence['seeds']['random'] != random or evidence['capped']:
            raise ValueError('Unexpected acquisition settings')
        if arm in ('A', 'C'):
            if arm == 'C' and evidence['shortlist_random_seed'] != control:
                raise ValueError('Unexpected random control seed')
            rng = np.random.default_rng(random if arm == 'A' else control)
            if ids != rng.choice(pool if arm == 'A' else shortlist, n, replace=False).tolist():
                raise ValueError('Wrong seeded draw')
        if arm == 'D':
            verify_maxmin(shortlist, initial, batch['picks'], x, config['acquisition']['chunk_size'])
        if arm == 'B' and ids != scores['ranking'][:n]:
            raise ValueError('Invalid disagreement order')
        for k, pick in enumerate(batch['picks']):
            ident = pick['source_record_id']
            if (pick['selection_order'] != k or pick['uncertainty_rank'] != (None if arm == 'A' else ranks[ident])
                    or pick['uncertainty_ev'] != (None if arm == 'A' else sd[ident])):
                raise ValueError('Invalid selection ranks')
        selected[arm] = ids
    return selected


def resources(root: Path, selected: dict, unique: int) -> dict:
    """Estimate aggregate one-thread costs. No accuracy or savings inference."""
    records = {s: read(root / s / 'record.json') for s in STAGES[:-1]}
    seconds = {
        'features': records['features']['feature_seconds'],
        'archive': sum(records[s]['archive_seconds'] for s in ('initial','delivery')),
        'fit': sum(records[s]['fit_seconds'] for s in ('common', *pilot.ARMS)),
        'prediction': records['common']['prediction_seconds'],
        'persistence': sum(read(root / s / 'manifest.json')['persistence_seconds'] for s in STAGES[:-1]),
    }
    picks = {a: b['selection_seconds'] for a, b in records['decisions']['batches'].items()}
    seconds['selection'] = sum(picks.values())
    sizes = {s: sum(f.stat().st_size for f in (root / s).iterdir()) for s in records}
    def project(cost):
        # One common fit at 200 and four arms at each larger budget.
        return 9 * (cost['common'] + sum(cost[a] for a in pilot.ARMS) * sum(range(300, 1201, 100))/300)
    fit = project({s: records[s]['fit_seconds'] for s in ('common', *pilot.ARMS)})
    # One shared pool prediction followed by nine separate rankings for B, C, D.
    predict = 9 * 28 * seconds['prediction']
    # MaxMin distances update for every training label and each new choice.
    selection = 9 * (10 * sum(picks[a] for a in 'ABC') + picks['D'] * sum(range(300, 1201, 100))/300)
    disk = project(sizes) + 9 * (sizes['features'] + sizes['initial'] + 10 * (sizes['decisions'] + sizes['delivery']))
    disk += 9 * 27 * (root / 'common/record.json').stat().st_size
    projected = 9 * (seconds['features'] + 11 * seconds['archive']/2) + fit + predict + selection
    common = records['common']['scores']
    return {'seconds': seconds, 'selection_seconds': picks,
            'attempted_labels': len(records['initial']['labels']) + sum(map(len, selected.values())),
            'unique_labels': unique, 'batch_overlap': {a+b: len(set(selected[a]) & set(selected[b]))
                                                      for a,b in combinations(pilot.ARMS, 2)},
            'hashes': {k:v for k,v in common.items() if k.endswith('_sha256')},
            'output_bytes': sum(sizes.values()), 'free_bytes': shutil.disk_usage(root).free,
            'peak_bytes': max(peak_rss(), *(r['peak_bytes'] for r in records.values())),
            'projected_compute_hours': projected/3600, 'projected_output_bytes': int(disk)}


def report(info: dict) -> str:
    lines = ['# M04 resource pilot · split 1001, start 42', '',
             'Stopped after one paired batch. Five models cover eight logical checkpoints. '
             'No validation or final targets were read. Review resources before scaling.', '',
             f"Starting labels counted once plus all four batches give {info['attempted_labels']} attempts "
             f"and {info['unique_labels']} unique labels. Shared new molecules per arm pair follow.", '',
             ', '.join(f'{pair} {n}' for pair,n in sorted(info['batch_overlap'].items())), '',
             '| Stage | Seconds |', '|---|---:|']
    lines.extend(f'| {key} | {v:.3f} |' for key,v in sorted(info['seconds'].items()))
    lines += ['', f"Process peak {info['peak_bytes']/2**20:.1f} MiB. Phase files before summary "
              f"{info['output_bytes']:,} bytes. Free space {info['free_bytes']:,} bytes.", '',
              '## Rough projection', '',
              f"{info['projected_compute_hours']:.2f} one-thread hours and "
              f"{info['projected_output_bytes']/2**30:.2f} GiB for nine starts, 90 paired rounds, "
              '369 physical bundles and 396 logical checkpoints. Assume one feature build, 11 archive '
              'passes and 28 rankings per start. Scale fit cost, model size and MaxMin updates '
              'linearly with labels from 300 to 1,200. Use one shared 200-label fit per start. '
              'Fitting and prediction include auxiliary evaluators. Persistence measures file staging '
              'and hashing. Projections exclude persistence time, verification, scoring and reports. '
              'Tree growth, contention and pool sizes can change these estimates.', '', '## Digests', '']
    lines.extend(f'- {k} `{v}`' for k,v in sorted(info['hashes'].items()))
    return '\n'.join(lines) + '\n'


RECIPE = {fn.__name__: hashed(getsource(fn)) for fn in
          (inputs, matrix, delivery, checkpoint, ranked, decisions, verify_choices, verify_maxmin)}


def execute(root: Path, config: dict, graphs: dict, initial: list) -> dict:
    check_history(root)
    reused = (root / 'complete').exists()
    audit = provenance()
    pool = sorted(set(graphs).difference(initial))
    x, link = matrix(root, graphs, binding(config, graphs, initial, audit), audit)
    # The feature stage may precede pilot code deployment. Pin this version's
    # execution source separately before the first irreversible target read.
    link = hashed([link, RECIPE])
    start, link = delivery(root, 'initial', link, initial, graphs, config)
    common, link = checkpoint(root, 'common', link, x, start, config, pool)
    selected, link = decisions(root, link, common['scores'], initial, x, config)
    union = sorted(set().union(*selected.values()))
    new, link = delivery(root, 'delivery', link, union, graphs, config)
    for arm in pilot.ARMS:
        labels = {**start, **{i: new[i] for i in selected[arm]}}
        _, link = checkpoint(root, arm, link, x, labels, config)

    def finish(_):
        info = resources(root, selected, len(start) + len(new))
        info['execution_audit'] = audit
        info['recipe_sha256'] = RECIPE
        return info, {'report.md': report(info).encode()}
    info, digest = phase(root, 'complete', link, finish, ('report.md',))
    if (root / 'complete/report.md').read_text() != report(info):
        raise ValueError('Pilot summary mismatch')
    return {'reused': reused, 'manifest_sha256': digest, 'report': str(root / 'complete/report.md')}


def run(plan_dir: Path, demo_dir: Path, raw_dir: Path, output: Path) -> dict:
    """Run only the first paired batch. Reuse verified local artifacts on restart."""
    output = output.resolve()
    root = output / '1001/42'
    if any(root.resolve() != root or output.is_relative_to(p.resolve()) or p.resolve().is_relative_to(output)
           for p in (plan_dir, demo_dir, raw_dir)):
        raise ValueError('Require separate input and output directories')
    with pilot._writer(root):
        return execute(root, *inputs(plan_dir, demo_dir, raw_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan-dir', 'demo-dir', 'raw-dir', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    try:
        print(json.dumps(run(**vars(parser.parse_args())), indent=2))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f'error: {exc}')


if __name__ == '__main__':
    main()
