"""Immutable four-way membership; group policy is a topology heuristic."""
from collections import Counter
from collections.abc import Iterable
from hashlib import sha256
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from src.splits import chemical_group
from .config import seed_for, hashed

RESERVATION_RULE = 'murcko_plus_generic_acyclic_v1'
RESERVATION_SEEDS = (1001, 1002, 1003)
RESERVATION_FRACTION = 0.2


def reserve_groups(inputs: Iterable[tuple[str, str]], source_hashes: dict[str, str]) -> dict:
    """Freeze future group splits on the same complete, sorted input-only cohort."""
    cohort = sorted(inputs)
    ids = [ident for ident, _ in cohort]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate cohort IDs before group reservation')
    groups = [chemical_group(smiles) for _, smiles in cohort]
    counts = Counter(groups)
    if len(counts) < 2:
        raise ValueError('Group reservation needs at least two chemical groups')

    def describe(selected: set[str]) -> dict:
        ordered = sorted(selected)
        return {'groups': ordered, 'groups_sha256': hashed(ordered),
                'group_count': len(ordered), 'molecule_count': sum(counts[g] for g in ordered)}

    reservations = []
    union = set()
    for seed in RESERVATION_SEEDS:
        splitter = GroupShuffleSplit(n_splits=1, test_size=RESERVATION_FRACTION, random_state=seed)
        _, final = next(splitter.split(ids, groups=groups))
        selected = {groups[i] for i in final}
        reservations.append({'seed': seed, **describe(selected)})
        union.update(selected)
    heldout_ids = [ident for ident, group in zip(ids, groups) if group in union]
    return {'version': 1, 'rule': RESERVATION_RULE, 'test_group_fraction': RESERVATION_FRACTION,
            'source_hashes': source_hashes, 'cohort_sha256': hashed(cohort),
            'cohort_group_count': len(counts), 'cohort_molecule_count': len(cohort),
            'splits': reservations,
            'union': {**describe(union), 'ids': heldout_ids, 'ids_sha256': hashed(heldout_ids)}}


def development_inputs(inputs: Iterable[tuple[str, str]], reservation: dict) -> list[tuple[str, str]]:
    """Exclude reserved IDs and any input graph belonging to a reserved group."""
    reserved_ids = set(reservation['union']['ids'])
    reserved_groups = set(reservation['union']['groups'])
    return [(ident, smiles) for ident, smiles in inputs
            if ident not in reserved_ids and chemical_group(smiles) not in reserved_groups]


def sample_development_ids(eligible_ids: Iterable[str], size: int) -> list[str]:
    """Choose by an ID-only digest; lexical IDs break any digest tie."""
    ids = list(eligible_ids)
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate eligible IDs before sampling')
    if size < 1 or len(ids) < size:
        raise ValueError(f'Cannot sample {size} molecules from {len(ids)} eligible IDs')
    return sorted(ids, key=lambda ident: (sha256(f'm01-v1|{ident}'.encode()).hexdigest(), ident))[:size]


def freeze(records, config, repeat):
    records=sorted(records,key=lambda r:r.source_record_id)
    ids=[r.source_record_id for r in records];n=len(ids)
    if len({r.input_structure_key for r in records})!=n:
        raise ValueError('Duplicate input structures before partitioning')
    optimized=[r.optimized_structure_key for r in records if r.optimized_structure_key]
    if len(set(optimized))!=len(optimized):raise ValueError('Duplicate optimized structures before partitioning')
    groups=[chemical_group(r.input_smiles) for r in records]
    s=config['split'];seed=config['repeat_seeds'][repeat]
    final_seed=seed_for(seed,repeat,0,'split_final');val_seed=seed_for(seed,repeat,0,'split_validation')
    if n<5:raise ValueError(f'Insufficient rows: {n}')
    if s['mode']=='group':
        if len(set(groups))<5:raise ValueError(f'Insufficient groups: {len(set(groups))}; rows: {n}; need >=5')
        dev,final=next(GroupShuffleSplit(n_splits=1,test_size=s['final_fraction'],random_state=final_seed).split(ids,groups=groups))
        dg=np.asarray(groups)[dev]
        if len(set(dg))<2:raise ValueError(f'Insufficient development groups: {len(set(dg))}')
        train,val=next(GroupShuffleSplit(n_splits=1,test_size=s['validation_fraction']/(1-s['final_fraction']),random_state=val_seed).split(dev,groups=dg))
        universe,validation=dev[train],dev[val]
    else:
        dev,final=train_test_split(np.arange(n),test_size=s['final_fraction'],random_state=final_seed)
        universe,validation=train_test_split(dev,test_size=s['validation_fraction']/(1-s['final_fraction']),random_state=val_seed)
    b=config['budgets']
    if len(universe)<b['max_labels']:
        raise ValueError(f'Development universe {len(universe)} < max_labels {b["max_labels"]}; groups={len(set(groups))}, rows={n}')
    universe=sorted(universe,key=lambda i:ids[i])
    initial=set(np.random.default_rng(seed_for(seed,repeat,0,'initial')).choice(universe,size=b['initial'],replace=False).tolist())
    roles={i:'pool' for i in universe};roles.update({i:'initial' for i in initial})
    roles.update({int(i):'validation' for i in validation});roles.update({int(i):'final' for i in final})
    rows=[{'source_record_id':ident,'input_structure_key':r.input_structure_key,'group_key':groups[i],'origin':roles[i]} for i,(ident,r) in enumerate(zip(ids,records))]
    sizes={role:sum(r['origin']==role for r in rows) for role in ['initial','pool','validation','final']}
    return {'rows':rows,'hash':hashed(rows),'sizes':sizes,'seeds':{'final':final_seed,'validation':val_seed,'initial':seed_for(seed,repeat,0,'initial')},
            'mode':s['mode'],'policy':s['policy'],'achieved_fractions':{k:v/n for k,v in sizes.items()}}


def paired_starts(groups: dict[str, str], validation_seed: int, validation_fraction: float,
                  start_seeds: list[int], budgets: dict, shortlist_size: int) -> tuple[list, list, list]:
    """Split fresh groups once, then draw paired starts independently of that split."""
    ids = sorted(groups)
    if len(set(groups.values())) < 2 or not start_seeds or len(set(start_seeds)) != len(start_seeds):
        raise ValueError('Need multiple groups and distinct starting seeds')
    split = GroupShuffleSplit(n_splits=1, test_size=validation_fraction, random_state=validation_seed)
    train, valid = next(split.split(ids, groups=[groups[i] for i in ids]))
    universe = sorted(ids[j] for j in train)
    validation = sorted(ids[j] for j in valid)
    # Even the last acquisition needs a complete disagreement shortlist.
    used = budgets['initial'] + (budgets['rounds'] - 1) * budgets['batch']
    if len(universe) - used < max(shortlist_size, budgets['batch']):
        raise ValueError('Insufficient pool for the last acquisition')
    draws = [np.random.default_rng(seed).choice(universe, budgets['initial'], replace=False).tolist()
             for seed in start_seeds]
    return universe, validation, draws
