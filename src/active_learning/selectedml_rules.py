"""QM9 rules v1 from b3rn4rdm/SelectedML, data_preprocessing/frequency_analysis.py
and generate_qml_data.py (get_labels_qm9_gap). See UPSTREAM for the exact revision.
"""
from rdkit import Chem

UPSTREAM = '88455549f53809e733ec5ea98851c000cada3c1a'
CARBONYL = Chem.MolFromSmarts('[#6]=[#8]')
CARBOXYLATE = Chem.MolFromSmarts('[#8-][#6](=[#8])')
POSITIVE_N = Chem.MolFromSmarts('[#7+]')
O_CARBONYL = Chem.MolFromSmarts('[#8][#6]=[#8]')
N_CARBONYL = Chem.MolFromSmarts('[#7][#6]=[#8]')
UNSATURATED = (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)


def _class_id(mol: Chem.Mol, unsaturated: int) -> int:
    """Preserve the authors' hybridization test and carbonyl exception order."""
    for atom in mol.GetAtoms():
        symbol, state = atom.GetSymbol(), atom.GetHybridization()
        if symbol == 'H' and state != Chem.HybridizationType.S:
            break
        if symbol in ('C', 'N', 'O', 'S') and state != Chem.HybridizationType.SP3:
            break
    else:
        return 2

    aromatic = bool(mol.GetAromaticAtoms())
    matches = mol.HasSubstructMatch
    if matches(CARBONYL):
        # These motifs may be anywhere in the molecule. Do not infer protonation.
        if matches(CARBOXYLATE) and matches(POSITIVE_N):
            return 1
        if aromatic:
            return 0
        if unsaturated == 1 and (matches(O_CARBONYL) or matches(N_CARBONYL)):
            return 1
        return 0
    return 0 if aromatic else 1


def classify(smiles: str) -> dict:
    """Route one input graph. Diagnostic tags do not enter fitting or routing."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError('Invalid or empty SelectedML input graph')
    # Each unsaturated bond counts once, including a triple bond.
    unsaturated = sum(b.GetBondType() in UNSATURATED for b in mol.GetBonds())
    atoms = [a.GetAtomicNum() for a in mol.GetAtoms()]
    return {'class_id': _class_id(mol, unsaturated), 'fluorine': 9 in atoms,
            'n_rich_unsaturated': atoms.count(7) >= 2 and unsaturated > 0}
