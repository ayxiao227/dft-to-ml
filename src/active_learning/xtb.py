"""Isolated GFN2-xTB single points from a deterministic input-only conformer."""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

from src.qm9 import HARTREE_TO_EV
from .artifacts import atomic_write, file_hash
from .config import canonical, hashed, seed_for

VERSION = '6.7.1'
REFERENCE_BINARY_SHA256 = 'debf27a9e0fa4bfb5ca75aafe4b90d8211f08ec2f4a482f375a4987212eaa12a'
ARGUMENTS = ('input.xyz', '--gfn', '2', '--sp', '--chrg', '0', '--uhf', '0', '--json')
GEOMETRY_POLICY = 'etkdgv3_explicit_h_no_relaxation_v1'
FLOAT = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
SUMMARY = re.compile(r'HOMO-LUMO[ \t]+gap\b(.*)', re.IGNORECASE)
SUMMARY_VALUE = re.compile(rf'[ \t]+({FLOAT})[ \t]+([^\s|:]+)')
FRONTIER = re.compile(rf'^[ \t]*\d+[ \t]+(?:{FLOAT}[ \t]+)?{FLOAT}[ \t]+({FLOAT})[ \t]+\((HOMO|LUMO)\)',
                      re.MULTILINE | re.IGNORECASE)
SCC_FAILURE = re.compile(r'\b(?:scc|scf)\b.{0,60}(?:not converg|failed to converg|nonconverg)|'
                         r'\b(?:no|not) convergence criteria satisfied\b|\bconvergence criteria (?:not|never) satisfied\b')
SCC_SUCCESS = re.compile(r'^[ \t]*(?:\*+[ \t]+)?convergence criteria satisfied\b', re.MULTILINE)
NORMAL_TERMINATION = re.compile(r'^[ \t]*(?:stop[ \t]+)?normal termination of xtb\b', re.MULTILINE)
ENVIRONMENT = {'PATH': os.defpath, 'LC_ALL': 'C', 'OMP_NUM_THREADS': '1', 'OMP_DYNAMIC': 'FALSE',
               'OMP_STACKSIZE': '64M', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'BLIS_NUM_THREADS': '1'}


class EngineContractError(ValueError):
    """An xTB result does not meet the versioned output and units contract."""


def save_record(path: Path, payload: dict) -> None:
    """Seal a JSON record with a digest and publish it atomically."""
    if path.exists():
        raise ValueError(f'Cannot replace sealed M03 record: {path}')
    atomic_write(path, canonical({'sha256': hashed(payload), 'payload': payload}).encode())


def load_record(path: Path) -> dict:
    """Verify a sealed JSON record before any cached value is returned."""
    envelope = json.loads(path.read_text())
    if (not isinstance(envelope, dict) or not isinstance(envelope.get('payload'), dict) or
            envelope.get('sha256') != hashed(envelope['payload'])):
        raise ValueError(f'Corrupt sealed M03 record: {path}')
    return envelope['payload']


def _child_rss() -> int:
    value = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return int(value) * (1 if sys.platform == 'darwin' else 1024)


@dataclass(frozen=True)
class Engine:
    """An exact xTB build with pinned parameters and an isolated child environment."""
    executable: Path
    parameter_dir: Path
    timeout_seconds: float
    identity: dict

    def environment(self, work: Path) -> dict[str, str]:
        return {**ENVIRONMENT, 'XTBPATH': str(self.parameter_dir), 'HOME': str(work), 'XDG_CONFIG_HOME': str(work)}


def resolve_engine(executable: Path, parameter_dir: Path | None = None, timeout_seconds: float = 120.) -> Engine:
    """Hash the engine once and validate version and GFN2 parameters before use."""
    executable = executable.resolve()
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError(f'xTB executable is unavailable: {executable}')
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError('xTB timeout must be positive and finite')
    parameter_dir = (parameter_dir or executable.parent.parent / 'share/xtb').resolve()
    parameter = parameter_dir / 'param_gfn2-xtb.txt'
    if not parameter.is_file():
        raise ValueError(f'xTB GFN2 parameter file is unavailable: {parameter}')
    identity = {'version': VERSION, 'executable_sha256': file_hash(executable),
                'parameters_sha256': file_hash(parameter), 'arguments': list(ARGUMENTS),
                'timeout_seconds': timeout_seconds, 'environment': ENVIRONMENT,
                'environment_policy': 'isolated HOME and XDG_CONFIG_HOME; XTBPATH uses pinned GFN2 parameters'}
    engine = Engine(executable, parameter_dir, timeout_seconds, identity)
    with TemporaryDirectory(prefix='m03-xtb-version-') as directory:
        work = Path(directory)
        try:
            probe = subprocess.run([str(executable), '--version'], cwd=work, env=engine.environment(work),
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   timeout=min(timeout_seconds, 15.), check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError(f'xTB version probe failed: {exc}') from exc
    if probe.returncode or not re.search(r'\bxtb version\s+6\.7\.1\b', probe.stdout, flags=re.IGNORECASE):
        raise ValueError(f'Expected xTB {VERSION} from {executable}')
    return engine


def _printed_error(token: str) -> float:
    coefficient, _, exponent = token.lower().partition('e')
    digits = len(coefficient.partition('.')[2])
    return .5 * 10. ** (int(exponent or 0) - digits)


def _consistent(reference: float, token: str, factor: float = 1.) -> bool:
    return math.isclose(reference, float(token) * factor, rel_tol=0., abs_tol=_printed_error(token) * factor + 1e-8)


def parse_gap(text: str, json_text: str) -> float:
    """Cross-check a unit-tagged final gap against all printed summaries and frontier rows."""
    def object_pairs(pairs: list[tuple]) -> dict:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise EngineContractError('Duplicate fields in xTB JSON output')
        return result

    try:
        data = json.loads(json_text, object_pairs_hook=object_pairs)
    except json.JSONDecodeError as exc:
        raise EngineContractError('Malformed or unavailable xTB JSON output') from exc
    if not isinstance(data, dict):
        raise EngineContractError('xTB JSON output must be an object')
    gap_keys = [key for key in data if key.lower().startswith('homo-lumo gap')]
    factors = {'HOMO-LUMO gap / eV': 1., 'HOMO-LUMO gap / Eh': HARTREE_TO_EV,
               'HOMO-LUMO gap / Hartree': HARTREE_TO_EV}
    if len(gap_keys) != 1 or gap_keys[0] not in factors:
        raise EngineContractError('Missing, unsupported or ambiguous xTB gap units')
    value = data[gap_keys[0]]
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0.:
        raise EngineContractError('xTB gap must be finite and nonnegative')
    method = data.get('method', 'GFN2-xTB')
    version = data.get('xtb version', VERSION)
    if method != 'GFN2-xTB' or not isinstance(version, str) or version.split()[:1] != [VERSION]:
        raise EngineContractError('Unexpected xTB method or version in result')
    gap = float(value) * factors[gap_keys[0]]
    if not math.isfinite(gap):
        raise EngineContractError('Converted xTB gap must be finite')
    summaries = [SUMMARY_VALUE.match(line) for line in SUMMARY.findall(text)]
    summary_factors = {'ev': 1., 'eh': HARTREE_TO_EV, 'hartree': HARTREE_TO_EV}
    if not summaries or any(not match or match[2].lower() not in summary_factors or
                            not _consistent(gap, match[1], summary_factors[match[2].lower()]) for match in summaries):
        raise EngineContractError('Missing or inconsistent xTB final gap summaries')
    frontier = {name: [token for token, marker in FRONTIER.findall(text) if marker.upper() == name]
                for name in ('HOMO', 'LUMO')}
    if frontier['HOMO'] or frontier['LUMO']:
        if not frontier['HOMO'] or not frontier['LUMO']:
            raise EngineContractError('Incomplete printed xTB frontier energies')
        for homo in frontier['HOMO']:
            for lumo in frontier['LUMO']:
                tolerance = _printed_error(homo) + _printed_error(lumo) + 1e-8
                if not math.isclose(gap, float(lumo) - float(homo), rel_tol=0., abs_tol=tolerance):
                    raise EngineContractError('xTB gap disagrees with printed frontier energies')
    return gap


def geometry_identity(ident: str, smiles: str) -> dict:
    """Bind a single-conformer seed and geometry policy to the canonical input ID."""
    return {'source_record_id': ident, 'input_smiles': smiles, 'rdkit': rdBase.rdkitVersion,
            'policy': GEOMETRY_POLICY, 'seed': seed_for(42, 0, 0, ['m03_etkdg', ident]),
            'charge': 0, 'uhf': 0, 'threads': 1, 'coordinate_unit': 'angstrom'}


def embed(identity: dict) -> dict:
    """Generate one explicit-H geometry and preserve atom and coordinate order."""
    started = perf_counter()
    mol = Chem.MolFromSmiles(identity['input_smiles'])
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError('Expected a single canonical input graph for xTB')
    mol = Chem.AddHs(mol)
    if (Chem.GetFormalCharge(mol) != 0 or any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()) or
            sum(atom.GetAtomicNum() for atom in mol.GetAtoms()) % 2):
        return {'status': 'invalid_charge_or_spin', 'seconds': perf_counter() - started}
    params = AllChem.ETKDGv3()
    params.randomSeed = identity['seed']
    params.numThreads = 1
    number = AllChem.EmbedMolecule(mol, params)
    if number < 0:
        return {'status': 'embedding_failed', 'seconds': perf_counter() - started}
    atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]
    coordinates = mol.GetConformer(number).GetPositions()
    if not all(math.isfinite(float(value)) for row in coordinates for value in row):
        return {'status': 'nonfinite_coordinates', 'seconds': perf_counter() - started}
    lines = [f'{symbol} {x:.12f} {y:.12f} {z:.12f}' for symbol, (x, y, z) in zip(atoms, coordinates, strict=True)]
    xyz = f'{len(atoms)}\n{identity["source_record_id"]} ETKDGv3 angstrom\n' + '\n'.join(lines) + '\n'
    return {'status': 'ok', 'seconds': perf_counter() - started, 'atoms': atoms, 'xyz': xyz,
            'xyz_sha256': sha256(xyz.encode()).hexdigest()}


def run_single_point(engine: Engine, xyz: str) -> dict:
    """Run a fresh gas-phase single point, recording result and failure evidence."""
    with TemporaryDirectory(prefix='m03-xtb-sp-') as directory:
        work = Path(directory)
        (work / 'input.xyz').write_text(xyz)
        started = perf_counter()
        try:
            completed = subprocess.run([str(engine.executable), *ARGUMENTS], cwd=work, env=engine.environment(work),
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8', errors='replace',
                                       timeout=engine.timeout_seconds, check=False)
        except subprocess.TimeoutExpired as exc:
            log = exc.stdout or b''
            return {'status': 'timeout', 'exit_code': None, 'seconds': perf_counter() - started,
                    'stdout': log.decode('utf-8', errors='replace') if isinstance(log, bytes) else log,
                    'json': '', 'child_peak_rss_bytes': _child_rss()}
        elapsed = perf_counter() - started
        log = completed.stdout
        summary_path = work / 'xtbout.json'
        output = summary_path.read_text() if summary_path.is_file() else ''
    audit = {'exit_code': completed.returncode, 'seconds': elapsed, 'stdout': log,
             'json': output, 'child_peak_rss_bytes': _child_rss()}
    lower = log.lower()
    if SCC_FAILURE.search(lower):
        return {**audit, 'status': 'nonconvergence'}
    if completed.returncode:
        return {**audit, 'status': 'nonzero_exit'}
    if not SCC_SUCCESS.search(lower):
        return {**audit, 'status': 'nonconvergence'}
    if not NORMAL_TERMINATION.search(lower) or 'abnormal termination' in lower:
        return {**audit, 'status': 'contract_error', 'reason': 'Missing or conflicting normal xTB termination'}
    try:
        gap = parse_gap(log, output)
    except EngineContractError as exc:
        return {**audit, 'status': 'contract_error', 'reason': str(exc)}
    return {**audit, 'status': 'ok', 'gap_ev': gap}


def _cached(path: Path, identity: dict, produce) -> tuple[dict, bool]:
    if path.exists():
        entry = load_record(path)
        if entry.get('identity') != identity:
            raise ValueError(f'M03 cache identity mismatch: {path}')
        return entry['result'], True
    result = produce()
    save_record(path, {'identity': identity, 'result': result})
    return result, False


def measure(cache: Path, engine: Engine, ident: str, smiles: str) -> dict:
    """Return per-stage timings, cache keys and outcome without redrawing or retrying."""
    identity = geometry_identity(ident, smiles)
    key = hashed(identity)
    embedding_path = cache / 'embedding' / f'{key}.json'
    geom, geom_hit = _cached(embedding_path, identity, lambda: embed(identity))
    record = {'source_record_id': ident, 'input_smiles': smiles, 'embedding_status': geom['status'],
              'embedding_seconds': geom['seconds'], 'embedding_key': key,
              'embedding_sha256': file_hash(embedding_path), 'embedding_cache_hit': geom_hit,
              'embedding_seed': identity['seed'], 'xtb_status': 'skipped_embedding_failed',
              'xtb_seconds': 0., 'xtb_key': None, 'xtb_sha256': None, 'xtb_cache_hit': False,
              'xtb_exit_code': None, 'child_peak_rss_bytes': 0, 'gap_ev': None, 'failure_reason': None}
    if geom['status'] != 'ok':
        return record
    xyz = geom['xyz']
    if sha256(xyz.encode()).hexdigest() != geom['xyz_sha256']:
        raise ValueError(f'Cached xTB coordinates changed for {ident}')
    point_identity = {'geometry_key': key, 'xyz_sha256': geom['xyz_sha256'], 'atoms': geom['atoms'],
                      'charge': identity['charge'], 'uhf': identity['uhf'], 'engine': engine.identity}
    point_key = hashed(point_identity)
    point_path = cache / 'singlepoints' / f'{point_key}.json'
    point, point_hit = _cached(point_path, point_identity, lambda: run_single_point(engine, xyz))
    return {**record, 'xtb_key': point_key, 'xtb_sha256': file_hash(point_path),
            'xtb_status': point['status'], 'xtb_cache_hit': point_hit, 'xtb_seconds': point['seconds'],
            'child_peak_rss_bytes': point['child_peak_rss_bytes'], 'xtb_exit_code': point['exit_code'],
            'gap_ev': point.get('gap_ev'), 'failure_reason': point.get('reason')}
