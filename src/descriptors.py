import argparse
import math
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.rdPartialCharges import ComputeGasteigerCharges

from src.feature_registry import INPUT_FEATURES, INPUT_FEATURES_V3
from src.schema import normalize_molecules


def has_isolated_h(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    return any(a.GetAtomicNum() == 1 and a.GetDegree() == 0 for a in mol.GetAtoms())


def calculate_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return _base_from_mol(mol)


def _base_from_mol(mol):
    if mol is None:
        return {}  # becomes NaN row after apply(pd.Series)

    return {
        "MolWt": Descriptors.MolWt(mol),
        "HeavyAtomCount": mol.GetNumHeavyAtoms(),
        "NumC": sum(a.GetAtomicNum() == 6 for a in mol.GetAtoms()),
        "NumN": sum(a.GetAtomicNum() == 7 for a in mol.GetAtoms()),
        "NumO": sum(a.GetAtomicNum() == 8 for a in mol.GetAtoms()),
        "RingCount": rdMolDescriptors.CalcNumRings(mol),
        "AromaticRingCount": rdMolDescriptors.CalcNumAromaticRings(mol),
        "RotatableBondCount": Lipinski.NumRotatableBonds(mol),
        "HBD": Lipinski.NumHDonors(mol),
        "HBA": Lipinski.NumHAcceptors(mol),
        "TPSA": rdMolDescriptors.CalcTPSA(mol),
        "FractionCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
        "DoubleBondCount": sum(
            b.GetBondType() == Chem.BondType.DOUBLE for b in mol.GetBonds()
        ),
        "TripleBondCount": sum(
            b.GetBondType() == Chem.BondType.TRIPLE for b in mol.GetBonds()
        ),
    }


_PATTERNS = {
    "n_carbonyl": "[CX3]=[OX1]",
    "n_conj_carbonyl": "[OX1]=[CX3]-[#6,#7]=,#[#6,#7,#8]",  # C=O adjacent to another pi bond
    "n_conj_diene": "[#6]=[#6]-[#6]=[#6]",
    "n_ene_yne": "[#6]=[#6]-[#6]#[#6]",
    "n_nitroso_noxide": "[#7]=[#8,#7]",
}
_PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in _PATTERNS.items()}
_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


def extra_features(smi, include_fp=True):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return {}
    n_bonds = max(m.GetNumBonds(), 1)
    n_conj = sum(b.GetIsConjugated() for b in m.GetBonds())
    feats = {"n_conj_bonds": n_conj, "frac_conj_bonds": n_conj / n_bonds}
    for name, patt in _PATTERNS.items():
        feats[name] = len(m.GetSubstructMatches(patt))
    if include_fp:
        fp = _gen.GetFingerprintAsNumPy(m)
        feats.update({f"morgan_{i}": int(v) for i, v in enumerate(fp)})
    return feats


def get_all_features(smi):
    desc = calculate_descriptors(smi)
    extra = extra_features(smi, include_fp=True)
    return {**desc, **extra}


def build_descriptors(input_path, output_path):
    df = normalize_molecules(pd.read_csv(input_path))
    if (
        "optimized_smiles" not in df
        or "protocol_id" not in df
        or df.protocol_id.nunique() != 1
        or df.protocol_id.isna().any()
    ):
        raise ValueError(
            "Descriptors require accepted optimized identities and one verified protocol"
        )
    if "accepted" not in df or not df.accepted.eq(True).all():
        raise ValueError("Unaccepted records cannot become descriptors")
    df["SMILES"] = df["optimized_smiles"]
    features = df["SMILES"].apply(get_all_features).apply(pd.Series)
    if features.empty or "MolWt" not in features or features["MolWt"].isna().any():
        raise ValueError("Invalid or empty molecular dataset")
    overlap = set(df.columns) & set(features.columns)
    df = pd.concat([df.drop(columns=list(overlap)), features], axis=1)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build graph-based molecular descriptors"
    )
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    build_descriptors(args.input, args.output)


class FeatureError(ValueError):
    """Input graph or descriptor failure; never a valid all-zero molecule."""


def input_features(smiles):
    """v2 input-only chemistry; parse once. Legacy extra_features stays v1."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or not mol.GetNumAtoms():
        raise FeatureError("Invalid or empty input graph")
    values = _base_from_mol(mol)
    for element in ("S", "P", "F", "Cl"):
        values["Num" + element] = sum(a.GetSymbol() == element for a in mol.GetAtoms())
    values["NumH"] = sum(a.GetAtomicNum() == 1 for a in Chem.AddHs(mol).GetAtoms())
    values["n_conj_bonds"] = sum(b.GetIsConjugated() for b in mol.GetBonds())
    values["frac_conj_bonds"] = values["n_conj_bonds"] / max(1, mol.GetNumBonds())
    for name in ("n_carbonyl", "n_conj_diene", "n_ene_yne"):
        values[name] = len(mol.GetSubstructMatches(_PATTERNS[name]))
    nitroso, noxide, azo, conjugated = set(), set(), set(), set()
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 7:
            oxygens = [a for a in atom.GetNeighbors() if a.GetAtomicNum() == 8]
            if (
                atom.GetFormalCharge() == 0
                and len(oxygens) == 1
                and mol.GetBondBetweenAtoms(
                    atom.GetIdx(), oxygens[0].GetIdx()
                ).GetBondType()
                == Chem.BondType.DOUBLE
            ):
                nitroso.add(atom.GetIdx())
            if atom.GetFormalCharge() == 1 and any(
                a.GetFormalCharge() == -1
                and mol.GetBondBetweenAtoms(atom.GetIdx(), a.GetIdx()).GetBondType()
                == Chem.BondType.SINGLE
                for a in oxygens
            ):
                if (
                    atom.GetIsAromatic()
                    or sum(a.GetAtomicNum() != 8 for a in atom.GetNeighbors()) == 3
                ):
                    noxide.add(atom.GetIdx())
        if atom.GetAtomicNum() == 6 and any(
            b.GetBondType() == Chem.BondType.DOUBLE
            and b.GetOtherAtom(atom).GetAtomicNum() == 8
            for b in atom.GetBonds()
        ):
            for bond in atom.GetBonds():
                neighbor = bond.GetOtherAtom(atom)
                if (
                    bond.GetBondType() != Chem.BondType.SINGLE
                    or neighbor.GetAtomicNum() != 6
                ):
                    continue
                if neighbor.GetIsAromatic() or any(
                    b.GetOtherAtom(neighbor).GetIdx() != atom.GetIdx()
                    and b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)
                    and b.GetOtherAtom(neighbor).GetAtomicNum() in (6, 7)
                    for b in neighbor.GetBonds()
                ):
                    conjugated.add(atom.GetIdx())
    for bond in mol.GetBonds():
        if bond.GetBondType() == Chem.BondType.DOUBLE and all(
            a.GetAtomicNum() == 7 and a.GetFormalCharge() == 0
            for a in (bond.GetBeginAtom(), bond.GetEndAtom())
        ):
            azo.add(bond.GetIdx())
    values.update(
        n_nitroso=len(nitroso),
        n_amine_noxide=len(noxide),
        n_azo=len(azo),
        n_conj_carbonyl_v2=len(conjugated),
    )
    if not all(math.isfinite(values[n]) for n in INPUT_FEATURES):
        raise FeatureError("Nonfinite input descriptors")
    return {name: values[name] for name in INPUT_FEATURES}, mol


def _largest_conjugated_component(mol):
    adjacency = {}
    for bond in mol.GetBonds():
        if bond.GetIsConjugated():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            adjacency.setdefault(i, []).append(j)
            adjacency.setdefault(j, []).append(i)
    largest = 0
    while adjacency:
        stack = [next(iter(adjacency))]
        size = 0
        while stack:
            i = stack.pop()
            if i in adjacency:
                size += 1
                stack.extend(adjacency.pop(i))
        largest = max(largest, size)
    return largest


def input_features_v3(smiles):
    """Extend the frozen v2 graph descriptors, rejecting undefined atom charges."""
    try:
        values, mol = input_features(smiles)
        ComputeGasteigerCharges(mol, throwOnParamFailure=True)
        charges = [a.GetDoubleProp("_GasteigerCharge") for a in mol.GetAtoms()]
        if not all(map(math.isfinite, charges)):
            raise FeatureError("Nonfinite Gasteiger charge")
        values.update(
            max_conj_component_atoms=_largest_conjugated_component(mol),
            MaxPartialCharge=max(charges),
            MinPartialCharge=min(charges),
            MaxAbsPartialCharge=max(map(abs, charges)),
        )
        for name in INPUT_FEATURES_V3:
            if name not in values:
                values[name] = getattr(Descriptors, name)(mol)
        if not all(map(math.isfinite, values.values())):
            raise FeatureError("Nonfinite v3 input descriptor")
    except FeatureError:
        raise
    except Exception as exc:
        raise FeatureError(f"RDKit input descriptor failed: {exc}") from exc
    return {name: values[name] for name in INPUT_FEATURES_V3}, mol
