"""Evaluate frozen checkpoints once and commit one verified shard at a time."""
import json

from .config import canonical, hashed
from .experiment import read_features
from .oracle import EvaluationOracle
from .state import Store, crash
from . import models
from .evaluation import metrics, prediction_rows

FINAL_VERSION = 2
FINAL_EVALUATORS = ('mean', 'ridge', 'rf', 'committee')


def checkpoint_key(row: dict) -> tuple[int, str, int]:
    return row['repeat'], row['strategy'], row['round']


def _contract(s: Store, checkpoints: list[dict]) -> dict:
    return {'experiment_hash': s.meta('experiment_hash'), 'config_hash': s.meta('config_hash'),
            'partition_hashes': [p['hash'] for p in s.meta('partitions')],
            'checkpoint_set_hash': hashed(checkpoints)}


def _check_ready(s: Store, config: dict) -> None:
    if s.rows("SELECT 1 FROM attempts WHERE status IN ('reserved','prepared','pending') LIMIT 1"):
        raise ValueError('Outstanding calculations prevent finalization')
    for run in s.rows("SELECT * FROM runs WHERE strategy!='__evaluation__'"):
        run_key = run['repeat'], run['strategy']
        latest = s.rows('SELECT * FROM rounds WHERE repeat=? AND strategy=? ORDER BY round DESC LIMIT 1', run_key)[0]
        if not s.rows('SELECT 1 FROM checkpoints WHERE repeat=? AND strategy=? AND round=?', (*run_key, latest['round'])):
            raise ValueError('Latest terminal round has no saved checkpoint; run/select first')
        count = len(s.labels(*run_key))
        attempts = s.db.execute('SELECT COUNT(*) FROM attempts WHERE repeat=? AND strategy=?', run_key).fetchone()[0]
        pool = s.db.execute("SELECT COUNT(*) FROM partitions p WHERE p.repeat=? AND p.origin='pool' AND NOT EXISTS (SELECT 1 FROM selections q WHERE q.repeat=p.repeat AND q.strategy=? AND q.id=p.id)", run_key).fetchone()[0]
        b = config['budgets']
        if latest['round'] < b['rounds'] and count < b['max_labels'] and attempts < b['max_attempts'] and pool:
            raise ValueError('Scheduled acquisitions incomplete; final-test values cannot stop acquisition')


def _shard_identity(s: Store, cp: dict) -> dict:
    repeat, strategy, round_number = checkpoint_key(cp)
    _, model_hash = s.verified_artifact(cp['path'], 'model')
    ids = s.rows("SELECT id FROM partitions WHERE repeat=? AND origin='final' ORDER BY id", (repeat,))
    return {'repeat': repeat, 'strategy': strategy, 'round': round_number,
            'path': f'final/{repeat}/{strategy}/{round_number}.predictions.json',
            'checkpoint_sha256': hashed(cp), 'model_sha256': model_hash,
            'evaluators': list(FINAL_EVALUATORS), 'row_count': len(ids) * len(FINAL_EVALUATORS)}


def _verify_shards(s: Store, checkpoints: list[dict], shards: list[dict], completed: bool) -> None:
    matched = set()
    by_key = {checkpoint_key(cp): cp for cp in checkpoints}
    for shard in shards:
        key = checkpoint_key(shard)
        if key in matched or key not in by_key:
            raise ValueError('Final prediction manifest has duplicate or unknown checkpoints')
        expected = _shard_identity(s, by_key[key])
        if shard != {**expected, 'sha256': shard.get('sha256')} or not shard.get('sha256'):
            raise ValueError('Final prediction manifest checkpoint identity differs')
        s.verified_artifact(shard['path'], 'final_checkpoint_predictions', shard['sha256'])
        matched.add(key)
    if completed and matched != set(by_key):
        raise ValueError('Final prediction manifest does not cover the full checkpoint set')
    saved_metrics = {(r['repeat'], r['strategy'], r['round'], r['evaluator']) for r in s.rows(
        "SELECT repeat,strategy,round,evaluator FROM metrics WHERE partition='final'")}
    if saved_metrics != {(*key, evaluator) for key in matched for evaluator in FINAL_EVALUATORS}:
        raise ValueError('Final metric membership differs from the completed checkpoints')


def verified_final_shards(s: Store, checkpoints: list[dict]) -> list[dict] | None:
    """Verify and return published shards, or None for a completed legacy run."""
    existing = s.meta('finalization', {})
    if existing.get('status') != 'completed':
        raise ValueError('Final evaluation has not completed')
    contract = _contract(s, checkpoints)
    if any(existing.get(key) != value for key, value in contract.items()):
        raise ValueError('Frozen finalization contract changed')
    if 'version' not in existing:
        s.verified_artifact('final/predictions.json', 'final_predictions', existing['predictions_sha256'])
        s.verified_artifact('final/metrics.json', 'final_metrics')
        return None
    if existing['version'] != FINAL_VERSION:
        raise ValueError('Unsupported final prediction manifest version')
    path, _ = s.verified_artifact('final/manifest.json', 'final_manifest', existing['manifest_sha256'])
    manifest = json.loads(path.read_text())
    if not isinstance(manifest, dict) or not isinstance(manifest.get('checkpoints'), list):
        raise ValueError('Invalid final prediction manifest')
    shards = manifest['checkpoints']
    metrics_hash = manifest.get('metrics_sha256')
    if not isinstance(metrics_hash, str):
        raise ValueError('Final prediction manifest is missing the metrics digest')
    if manifest != {'version': FINAL_VERSION, **contract, 'checkpoints': shards, 'metrics_sha256': metrics_hash}:
        raise ValueError('Final prediction manifest contract differs')
    _verify_shards(s, checkpoints, shards, completed=True)
    metrics_path, _ = s.verified_artifact('final/metrics.json', 'final_metrics', metrics_hash)
    if json.loads(metrics_path.read_text()) != _metrics_manifest(s):
        raise ValueError('Final saved metrics differ from SQLite metrics')
    return shards


def _metrics_manifest(s: Store) -> list[dict]:
    rows = s.rows("SELECT * FROM metrics WHERE partition='final' ORDER BY repeat,strategy,round,evaluator")
    return [{**{key: value for key,value in row.items() if key != 'data'}, **json.loads(row['data'])} for row in rows]


def finalize(s: Store, failpoint: str | None = None) -> dict:
    """Freeze the final contract and recover verified progress without reevaluation."""
    config = s.meta('config')
    if config.get('development', {}).get('validation_only'):
        raise ValueError('Finalization is forbidden for validation-only development runs')
    existing = s.meta('finalization')
    checkpoints = s.rows('SELECT * FROM checkpoints ORDER BY repeat,strategy,round')
    if not checkpoints:
        raise ValueError('No checkpoints available')
    contract = _contract(s, checkpoints)
    if existing:
        if any(existing.get(key) != value for key, value in contract.items()):
            raise ValueError('Frozen finalization contract changed')
        if existing['status'] == 'completed':
            verified_final_shards(s, checkpoints)
            return existing
        if existing['status'] != 'started' or existing.get('version', FINAL_VERSION) != FINAL_VERSION:
            raise ValueError('Unsupported finalization progress')
    else:
        _check_ready(s, config)
        with s.transaction():
            s.set_meta('finalization', {**contract, 'version': FINAL_VERSION, 'status': 'started', 'shards': []})
    crash('after_finalization_freeze', failpoint)
    shards = existing.get('shards', []) if existing else []
    _verify_shards(s, checkpoints, shards, completed=False)
    finished = {checkpoint_key(shard) for shard in shards}
    pending = [cp for cp in checkpoints if checkpoint_key(cp) not in finished]
    if pending:
        features = read_features(s)
    current_repeat = None
    for cp in pending:
        repeat, strategy, round_number = checkpoint_key(cp)
        if repeat != current_repeat:
            ids = [r['id'] for r in s.rows("SELECT id FROM partitions WHERE repeat=? AND origin='final' ORDER BY id", (repeat,))]
            oracle_path, _ = s.verified_artifact(f'repeat_{repeat}/oracle_final.json', 'isolated_oracle_final')
            table = EvaluationOracle(oracle_path, ids).read(ids)
            current_repeat = repeat
        shard = _shard_identity(s, cp)
        model_hash = shard['model_sha256']
        bundle = models.load(s.root / cp['path'], model_hash, config, features.settings_hash)
        predictions = models.predict(bundle, features, ids, config['acquisition']['chunk_size'])
        meta = json.loads(cp['metadata'])
        rows = prediction_rows(s, repeat, strategy, round_number, model_hash, ids, table, predictions,
                               meta['label_count'], meta['attempt_count'], 'final')
        if len(rows) != shard['row_count']:
            raise ValueError('Final prediction row count differs from checkpoint membership')
        observed = [table[ident]['gap_ev'] for ident in ids]
        with s.transaction(failpoint):
            shard['sha256'] = s.artifact(shard['path'], canonical(rows).encode(), 'final_checkpoint_predictions', failpoint)
            for evaluator in FINAL_EVALUATORS:
                result = metrics(observed, predictions[evaluator], predictions['uncertainty'] if evaluator == 'committee' else None)
                s.db.execute('INSERT INTO metrics VALUES (?,?,?,?,?,?)', (*checkpoint_key(cp), evaluator, 'final', canonical(result)))
            shards.append(shard)
            s.set_meta('finalization', {**contract, 'version': FINAL_VERSION, 'status': 'started', 'shards': shards})
        crash('after_final_checkpoint', failpoint)
    _verify_shards(s, checkpoints, shards, completed=True)
    with s.transaction(failpoint):
        metrics_hash = s.artifact('final/metrics.json', canonical(_metrics_manifest(s)).encode(), 'final_metrics', failpoint)
        manifest = {**contract, 'version': FINAL_VERSION, 'checkpoints': shards, 'metrics_sha256': metrics_hash}
        manifest_hash = s.artifact('final/manifest.json', canonical(manifest).encode(), 'final_manifest', failpoint)
        result = {**contract, 'version': FINAL_VERSION, 'status': 'completed', 'manifest_sha256': manifest_hash}
        s.set_meta('finalization', result)
        s.db.execute('UPDATE runs SET finalized=1')
        s.event('finalized', result)
    return result
