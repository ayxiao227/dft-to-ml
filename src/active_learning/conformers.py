"""Deterministic, input-only conformers with immutable, bounded process caching."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

from .config import hashed, seed_for


class ConformerError(ValueError):
    """The declared input conformer policy failed."""


POLICY = {
    "embedding": "ETKDGv3",
    "force_field": "MMFF94_else_UFF",
    "max_iters": 1000,
    "seed": 42,
    "rdkit": rdBase.rdkitVersion,
}
POLICY_HASH = hashed(POLICY)


@dataclass(frozen=True)
class Conformer:
    z: tuple
    pos: tuple  # Angstrom, same atom order as z, including hydrogen.
    charge: int
    unpaired: int


@lru_cache(maxsize=1024)
def conformer(input_smiles, policy_hash=POLICY_HASH):
    if policy_hash != POLICY_HASH:
        raise ConformerError("Unknown conformer policy hash")
    try:
        mol = Chem.MolFromSmiles(input_smiles)
        if mol is None or not mol.GetNumAtoms() or len(Chem.GetMolFrags(mol)) != 1:
            raise ConformerError("Expected one connected input molecule")
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = seed_for(POLICY["seed"], 0, 0, [input_smiles, policy_hash])
        params.numThreads = 1
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise ConformerError("ETKDG embedding failed")
        if AllChem.MMFFHasAllMoleculeParams(mol):
            status = AllChem.MMFFOptimizeMolecule(mol, maxIters=POLICY["max_iters"])
        elif AllChem.UFFHasAllMoleculeParams(mol):
            status = AllChem.UFFOptimizeMolecule(mol, maxIters=POLICY["max_iters"])
        else:
            raise ConformerError("No MMFF94/UFF parameters for input graph")
        pos = mol.GetConformer().GetPositions()
        if status != 0 or not np.isfinite(pos).all():
            raise ConformerError("Input force-field optimization failed")
        return Conformer(
            tuple(a.GetAtomicNum() for a in mol.GetAtoms()),
            tuple(map(tuple, pos.tolist())),
            Chem.GetFormalCharge(mol),
            sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms()),
        )
    except ConformerError:
        raise
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ConformerError(f"Invalid input conformer: {exc}") from exc
