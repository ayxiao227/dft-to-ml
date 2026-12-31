"""Read registered prediction arrays with bounded memory, including legacy runs."""
from collections import Counter
from collections.abc import Iterator
import json
from pathlib import Path

from .finalization import FINAL_EVALUATORS, checkpoint_key, verified_final_shards
from .state import Store

PREDICTION_FIELDS = tuple(sorted((
    'repeat', 'strategy', 'round', 'partition', 'label_count', 'attempt_count',
    'source_record_id', 'input_structure_key', 'input_smiles', 'checkpoint_hash', 'evaluator',
    'observed_gap_ev', 'predicted_gap_ev', 'residual_ev', 'absolute_error_ev', 'uncertainty_ev', 'units',
)))


def json_rows(path: Path, chunk_size: int = 64 * 1024) -> Iterator[dict]:
    """Decode objects in a JSON array without reading the complete array."""
    decoder = json.JSONDecoder()
    with path.open() as stream:
        buffer = ''
        cursor = 0

        def refill() -> bool:
            nonlocal buffer, cursor
            chunk = stream.read(chunk_size)
            buffer = buffer[cursor:] + chunk
            cursor = 0
            return bool(chunk)

        def peek() -> str:
            nonlocal cursor
            while True:
                while cursor < len(buffer) and buffer[cursor].isspace():
                    cursor += 1
                if cursor < len(buffer):
                    return buffer[cursor]
                if not refill():
                    return ''

        if peek() != '[':
            raise ValueError(f'Expected a prediction array: {path.name}')
        cursor += 1
        if peek() != ']':
            while True:
                if peek() != '{':
                    raise ValueError(f'Expected a prediction object: {path.name}')
                while True:
                    try:
                        row, end = decoder.raw_decode(buffer, cursor)
                    except json.JSONDecodeError as exc:
                        if len(buffer) - cursor > 1024 * 1024 or not refill():
                            raise ValueError(f'Malformed prediction array: {path.name}') from exc
                    else:
                        cursor = end
                        break
                yield row
                separator = peek()
                if separator == ']':
                    break
                if separator != ',':
                    raise ValueError(f'Malformed prediction separator: {path.name}')
                cursor += 1
        cursor += 1
        if peek():
            raise ValueError(f'Trailing data in prediction array: {path.name}')


def saved_predictions(s: Store, checkpoints: list[dict], finalized: bool) -> Iterator[dict]:
    """Verify checkpoint references, membership and registered row counts while streaming."""
    models = {checkpoint_key(cp): s.verified_artifact(cp['path'], 'model')[1] for cp in checkpoints}
    meta = {checkpoint_key(cp): json.loads(cp['metadata']) for cp in checkpoints}
    members = {
        (repeat, partition): {row['source_record_id']: row['input_structure_key'] for row in manifest['rows']
                              if row['origin'] == partition}
        for repeat, manifest in enumerate(s.meta('partitions')) for partition in ('validation', 'final')
    }

    def check(path: Path, partition: str, keys: set[tuple[int, str, int]]) -> Iterator[dict]:
        expected = Counter({(*key, evaluator): len(members[key[0], partition])
                            for key in keys for evaluator in FINAL_EVALUATORS})
        observed = Counter()
        previous = None
        ids = set()
        for row in json_rows(path):
            if set(row) != set(PREDICTION_FIELDS):
                raise ValueError('Unexpected saved prediction columns')
            key = checkpoint_key(row)
            ident = row['source_record_id']
            identity = members.get((key[0], partition), {}).get(ident)
            if (key not in keys or row['partition'] != partition or row['checkpoint_hash'] != models[key]
                    or not identity or row['input_structure_key'] != identity or row['units'] != 'eV'
                    or row['label_count'] != meta[key]['label_count'] or row['attempt_count'] != meta[key]['attempt_count']):
                raise ValueError('Saved predictions differ from the registered checkpoint or partition')
            group = (*key, row['evaluator'])
            if group != previous:
                if observed[group]:
                    raise ValueError('Noncontiguous prediction evaluator rows')
                previous, ids = group, set()
            if ident in ids:
                raise ValueError('Duplicate prediction for a source record')
            ids.add(ident)
            observed[group] += 1
            yield row
        if observed != expected:
            raise ValueError('Saved prediction row counts differ from checkpoint membership')

    for cp in checkpoints:
        path, _ = s.verified_artifact(cp['predictions'], 'validation_predictions')
        yield from check(path, 'validation', {checkpoint_key(cp)})
    if finalized:
        shards = verified_final_shards(s, checkpoints)
        if shards is None:
            path, _ = s.verified_artifact('final/predictions.json', 'final_predictions')
            yield from check(path, 'final', set(models))
        else:
            for shard in shards:
                path, _ = s.verified_artifact(shard['path'], 'final_checkpoint_predictions', shard['sha256'])
                yield from check(path, 'final', {checkpoint_key(shard)})
