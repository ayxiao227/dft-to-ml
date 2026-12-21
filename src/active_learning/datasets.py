"""Curate hidden labels separately from input-only records. Legacy imports unchanged."""
import csv
import math
from numbers import Real
import re
import tarfile
from pathlib import Path
from typing import Iterator
from src.schema import canonical_smiles
from src.csv_conversion import passes_filters
from src.gaussian_records import identity_matches
from src.qm9 import parse_xyz, excluded_ids, PROTOCOL, HARTREE_TO_EV
from .records import MolecularRecord, check_collisions
from .artifacts import file_hash

CONVERGENCE_EXCEPTIONS = {21725,87037,59827,117523,128113,129053,129152,129158,130535,6620,59818}
# Source printed gap precision is 1e-4 Ha; tolerate one last printed unit, not identity changes.
LABEL_TOLERANCE_EV = 1e-4 * HARTREE_TO_EV
MAX_XYZ_BYTES = 1_000_000
QM9_MEMBER = re.compile(r'dsgdb9nsd_(\d{6})\.xyz')


def verify_sources(config):
    source=config['source']
    if file_hash(source['path']) != source['sha256']:
        raise ValueError('Source hash changed')
    if source['exclusions_path'] and file_hash(source['exclusions_path']) != source['exclusions_sha256']:
        raise ValueError('Exclusions hash changed')


def validate_labeled(rows: list[dict], expected: str | None = None, *, provenance: str | None = None) -> None:
    """Require valid eV targets and a common verified label protocol."""
    protocols = [row.get('observed_protocol_id') for row in rows]
    if not protocols or any(not isinstance(protocol, str) or not protocol.strip() for protocol in protocols) or len(set(protocols)) != 1:
        raise ValueError('Labels require one explicit observed protocol')
    if expected is not None and protocols[0] != expected:
        raise ValueError('Labels violate expected protocol')
    for row in rows:
        target = row.get('gap_ev')
        label_provenance = row.get('provenance_type')
        if (row.get('units') != 'eV' or label_provenance not in ('publisher_qm9', 'verified_gaussian', 'synthetic_fixture')
                or (provenance is not None and label_provenance != provenance)
                or isinstance(target, bool) or not isinstance(target, Real) or not math.isfinite(target) or target < 0):
            raise ValueError('Invalid label provenance, units or target')


def deduplicate(records, labels):
    """Quarantine connected duplicate components with conflicts; never average."""
    check_collisions(records)
    by_id={r.source_record_id:r for r in records}; parent={i:i for i in by_id}
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    seen={}
    for r in records:
        for kind,key in [('input',r.input_structure_key),('optimized',r.optimized_structure_key)]:
            if key is None:continue
            k=(kind,key)
            if k in seen:parent[find(r.source_record_id)]=find(seen[k])
            else:seen[k]=r.source_record_id
    groups={}
    for i in sorted(by_id):groups.setdefault(find(i),[]).append(i)
    kept=[];ledger=[];kept_labels={}
    for ids in groups.values():
        members=[by_id[i] for i in ids]
        values=[labels[i]['gap_ev'] for i in ids if i in labels]
        protocols={labels[i]['observed_protocol_id'] for i in ids if i in labels}
        inputs={r.input_smiles for r in members};outputs={r.optimized_structure_key for r in members}
        spread = max(values) - min(values) if values else 0.
        # An exact one-unit spread in the printed Hartree values can round up
        # after conversion to eV and subtraction.
        label_conflict = spread > LABEL_TOLERANCE_EV and not math.isclose(
            spread, LABEL_TOLERANCE_EV, rel_tol=0, abs_tol=1e-12)
        conflict = len(inputs) > 1 or len(outputs) > 1 or len(protocols) > 1 or label_conflict
        representative=min(ids)
        if conflict:
            ledger.extend({'source_record_id':i,'reason':'conflicting duplicate identity/label/protocol','stage':'dedup','representative':None} for i in ids)
            continue
        kept.append(by_id[representative])
        if representative in labels:kept_labels[representative]=labels[representative]
        ledger.extend({'source_record_id':i,'reason':'consistent duplicate','stage':'dedup','representative':representative} for i in ids if i!=representative)
    return sorted(kept,key=lambda r:r.source_record_id),kept_labels,ledger


def qm9_entries(path: str, expected_count: int | None) -> Iterator[tuple[str, bytes | None]]:
    """Read bounded regular members and account for the original numbered records."""
    seen = set()
    with tarfile.open(path, 'r|*') as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith('.xyz'):
                continue
            match = QM9_MEMBER.fullmatch(member.name)
            if expected_count is not None:
                if not match or not 1 <= int(match[1]) <= expected_count:
                    raise ValueError(f'Unexpected QM9 archive member: {member.name}')
                if member.name in seen:
                    raise ValueError(f'Duplicate QM9 archive member: {member.name}')
                seen.add(member.name)
            if member.size > MAX_XYZ_BYTES:
                yield member.name, None
            else:
                with archive.extractfile(member) as stream:
                    yield member.name, stream.read()
        if expected_count is not None and len(seen) != expected_count:
            raise ValueError(f'Expected {expected_count} original QM9 records, found {len(seen)}')


def load_source(config: dict, *, expected_qm9_records: int | None = None,
                expected_exclusions: int | None = None) -> tuple[list[MolecularRecord], dict, list[dict]]:
    """Verify and curate source records while keeping labels in a separate table."""
    verify_sources(config)
    source=config['source'];dataset=config['dataset'];records=[];labels={};ledger=[]
    def add(ident, original, optimized=None, gap=None, protocol=None, provenance=None, evidence=None):
        # Sanitize both before identity_matches; do not normalize tautomers or strip stereo.
        original_c=canonical_smiles(original)
        optimized_c=canonical_smiles(optimized) if optimized is not None else None
        if not passes_filters(original_c):raise ValueError('Input fails organic eligibility')
        if optimized_c is not None and (not passes_filters(optimized_c) or not identity_matches(original_c,optimized_c)):
            raise ValueError('Input/optimized graph or specified stereo mismatch')
        if not isinstance(ident,str) or not ident.strip():raise ValueError('Explicit stable source record ID required')
        if gap is not None and (not math.isfinite(float(gap)) or float(gap)<0):raise ValueError('Invalid finite label')
        record=MolecularRecord.create(dataset,str(ident),original,source['sha256'],optimized)
        records.append(record)
        if gap is not None:
            labels[record.source_record_id]={'source_record_id':record.source_record_id,'gap_ev':float(gap),'units':'eV',
                'observed_protocol_id':protocol,'provenance_type':provenance,'evidence':evidence}
    if dataset=='qm9':
        exclusions=excluded_ids(source['exclusions_path'])
        if expected_exclusions is not None and len(exclusions) != expected_exclusions:
            raise ValueError(f'Expected {expected_exclusions} official exclusions, found {len(exclusions)}')
        if expected_qm9_records is not None and any(not 1 <= i <= expected_qm9_records for i in exclusions):
            raise ValueError('An official exclusion is outside the numbered archive')
        seen_ids = set()
        for name, content in qm9_entries(source['path'], expected_qm9_records):
            match = QM9_MEMBER.fullmatch(name)
            ident = f'qm9_{int(match[1])}' if match else name
            try:
                if content is None:
                    raise ValueError('Oversized record')
                text = content.decode()
                raw_id = int(text.splitlines()[1].split()[1])
            except (ValueError, IndexError) as exc:
                ledger.append({'source_record_id':ident,'reason':str(exc),'stage':'curation'})
                continue
            if expected_qm9_records is not None and ident != f'qm9_{raw_id}':
                raise ValueError(f'QM9 property ID conflicts with archive member: {name}')
            if raw_id in seen_ids:
                raise ValueError(f'Duplicate QM9 source record ID: {raw_id}')
            seen_ids.add(raw_id)
            ident = f'qm9_{raw_id}'
            try:
                if raw_id in exclusions:
                    raise ValueError(source['exclusions_kind']+' uncharacterized exclusion')
                if raw_id in CONVERGENCE_EXCEPTIONS:
                    raise ValueError('Additional convergence exception')
                row,_=parse_xyz(text)
                if abs(row['gap_ev']-row['gap_hartree']*HARTREE_TO_EV)>1e-12:raise ValueError('Unit conversion mismatch')
                add(row['molecule_id'],row['input_smiles'],row['optimized_smiles'],row['gap_ev'],PROTOCOL,'publisher_qm9',
                    {'member':name,'exclusions_sha256':source['exclusions_sha256'],'exclusions_kind':source['exclusions_kind']})
            except (ValueError,IndexError,RuntimeError) as exc:
                ledger.append({'source_record_id':ident,'reason':str(exc),'stage':'curation'})
    else:
        with Path(source['path']).open() as stream:
            reader=csv.DictReader(stream)
            for index,row in enumerate(reader):
                ident=row.get('source_record_id',row.get('molecule_id'))
                try:
                    original=row.get('input_smiles',row.get('SMILES'))
                    if dataset=='synthetic':
                        add(ident,original,row.get('optimized_smiles') or original,float(row['gap_ev']),'synthetic_fixture_v1','synthetic_fixture')
                    elif config['mode']=='prospective':
                        if any(row.get(k) for k in ['gap_ev','accepted','observed_protocol_id']):
                            raise ValueError('Prospective candidate source must be unlabeled')
                        add(ident,original)
                    else:
                        # An accepted=True column is never sufficient. Reinspect raw evidence.
                        from .gaussian import verify_external_label
                        verified=verify_external_label(row, Path(source['path']).parent,config)
                        add(ident,original,verified['optimized_smiles'],verified['gap_ev'],verified['observed_protocol_id'],'verified_gaussian',verified)
                except (ValueError,TypeError,KeyError,RuntimeError) as exc:
                    ledger.append({'source_record_id':str(ident),'reason':str(exc),'stage':'curation'})
    records,labels,duplicates=deduplicate(records,labels);ledger.extend(duplicates)
    if labels:validate_labeled(list(labels.values()),config['protocol']['observed_protocol_id'] if dataset=='gaussian' else None)
    elif config['mode']=='retrospective':raise ValueError('No valid verified labels')
    if not records:raise ValueError('No eligible unique records')
    return records,labels,ledger
