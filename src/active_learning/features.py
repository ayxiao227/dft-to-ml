"""Allowlisted pre-calculation features; IDs, labels, relaxed data never enter X."""

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from rdkit import rdBase
from rdkit.Chem import rdFingerprintGenerator

from src.active_learning.config import canonical, hashed
from src.descriptors import FeatureError, input_features, input_features_v3
from src.feature_registry import INPUT_SCHEMAS, registry

from .artifacts import atomic_write


@dataclass(frozen=True)
class CandidateFeatures:
    ids: tuple[str, ...]
    smiles: tuple[str, ...]
    names: tuple[str, ...]
    x: np.ndarray
    binary: np.ndarray
    settings_hash: str
    version: str = "input_2d_v2"

    baseline_gap_ev: dict | None = None
    baseline_hash: str | None = None

    def offsets(self, ids):
        if self.baseline_gap_ev is None:
            raise FeatureError("Missing input-only baseline artifact for delta_xtb")
        offsets = np.asarray([self.baseline_gap_ev[s] for s in self.input_smiles(ids)])
        if not np.isfinite(offsets).all():
            raise FeatureError("Nonfinite baseline gap")
        return offsets

    def __post_init__(self):
        if (
            len(self.smiles) != len(self.ids)
            or len(set(self.names)) != len(self.names)
            or self.binary.ndim != 2
            or len(set(self.ids)) != len(self.ids)
            or self.x.shape != (len(self.ids), len(self.names))
            or self.binary.shape[0] != len(self.ids)
        ):
            raise FeatureError("Feature ID/order/shape mismatch")
        chunk = max(
            1, min(4096, 1024**2 // max(1, len(self.names), self.binary.shape[1]))
        )
        for start in range(0, len(self.ids), chunk):
            if (
                not np.isfinite(self.x[start : start + chunk]).all()
                or not np.isin(self.binary[start : start + chunk], [0, 1]).all()
            ):
                raise FeatureError("Nonfinite/nonbinary features")
        if self.version not in INPUT_SCHEMAS:
            raise FeatureError("Unknown input descriptor schema")
        allowed = set(INPUT_SCHEMAS[self.version]) | {
            f"morgan_{i}" for i in range(self.binary.shape[1])
        }
        if set(self.names) - allowed:
            raise FeatureError("Feature allowlist violated")

    @cached_property
    def positions(self):
        return {ident: i for i, ident in enumerate(self.ids)}

    def input_smiles(self, ids):
        return [self.smiles[self.positions[i]] for i in ids]

    def fingerprints(self, ids):
        return FingerprintRows(
            self.binary, np.asarray([self.positions[i] for i in ids], dtype=np.intp)
        )

    def rows(self, ids, binary=False):
        return (self.binary if binary else self.x)[[self.positions[i] for i in ids]]


class FingerprintRows:
    """Lazy row view: diversity reads only a fingerprint chunk, never all N×bits."""

    def __init__(self, matrix, indices):
        self.matrix = matrix
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, key):
        return self.matrix[self.indices[key]]

    def reordered(self, order):
        return FingerprintRows(self.matrix, self.indices[order])


def metadata(settings):
    return {
        "settings": settings,
        "schema": settings["version"],
        "standardization": "none_v1",
        "identity": "canonical_isomeric_v1",
        "rdkit": rdBase.rdkitVersion,
        "registry": registry(INPUT_SCHEMAS[settings["version"]], settings["version"]),
        "fingerprint": "Morgan; numeric bit order; diversity always binary Tanimoto",
    }


def featurize(records, settings, cache=None, array_dir=None):
    meta = metadata(settings)
    mh = hashed(meta)
    names = tuple(
        INPUT_SCHEMAS[settings["version"]]
        + [f"morgan_{i}" for i in range(settings["bits"])]
    )
    describe = (
        input_features_v3 if settings["version"] == "input_2d_v3" else input_features
    )
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=settings["radius"],
        fpSize=settings["bits"],
        includeChirality=settings["chirality"],
    )
    values, fps, accepted, rejected = [], [], [], []
    if array_dir:
        directory = Path(array_dir)
        directory.mkdir(parents=True, exist_ok=True)
        values = np.lib.format.open_memmap(
            directory / "features_work.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(records), len(names)),
        )
        fps = np.lib.format.open_memmap(
            directory / "binary_work.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(len(records), settings["bits"]),
        )
    for record in sorted(records, key=lambda r: r.source_record_id):
        try:
            key = hashed([record.input_smiles, meta])
            path = Path(cache) / f"{key}.json" if cache else None
            if path and path.exists():
                entry = json.loads(path.read_text())
                if entry["key"] != key or entry["hash"] != hashed(
                    [entry["values"], entry["binary"]]
                ):
                    raise FeatureError("Feature cache corrupted")
                x, binary = entry["values"], entry["binary"]
            else:
                desc, mol = describe(record.input_smiles)
                binary = generator.GetFingerprintAsNumPy(mol).tolist()
                fp = (
                    binary
                    if settings["kind"] == "bit"
                    else generator.GetCountFingerprintAsNumPy(mol).tolist()
                )
                x = list(desc.values()) + fp
                del mol
                if path:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    # Cache is advisory; authoritative experiment arrays are immutable artifacts.
                    atomic_write(
                        path,
                        canonical(
                            {
                                "key": key,
                                "values": x,
                                "binary": binary,
                                "hash": hashed([x, binary]),
                            }
                        ).encode(),
                    )
            if (
                len(x) != len(names)
                or len(binary) != settings["bits"]
                or not np.isfinite(x).all()
                or any(v not in (0, 1) for v in binary)
            ):
                raise FeatureError("Malformed cached/descriptor shape")
            if array_dir:
                values[len(accepted)] = x
                fps[len(accepted)] = binary
            else:
                values.append(x)
                fps.append(binary)
            accepted.append(record)
        except (FeatureError, ValueError, RuntimeError) as exc:
            rejected.append(
                {
                    "source_record_id": record.source_record_id,
                    "reason": str(exc),
                    "stage": "input_features",
                }
            )
    if not accepted:
        raise FeatureError("No usable input features")
    if array_dir:
        values.flush()
        fps.flush()
    result = CandidateFeatures(
        tuple(r.source_record_id for r in accepted),
        tuple(r.input_smiles for r in accepted),
        names,
        values[: len(accepted)] if array_dir else np.asarray(values, dtype=np.float32),
        fps[: len(accepted)] if array_dir else np.asarray(fps, dtype=np.uint8),
        mh,
        settings["version"],
    )
    return result, accepted, rejected
