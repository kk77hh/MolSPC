"""Discrete, sanitized molecular edits and shared representations for space repair.

An edit is a structural proposal, not a claimed synthesis reaction. No spectra,
atom matching between parent molecules, or label interpolation are used here.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Descriptors, QED, rdMolDescriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
import torch
from torch_geometric.data import Data
from ogb.utils.features import atom_to_feature_vector, bond_to_feature_vector

PROPERTIES = ("QED", "LogP", "MW", "HBA", "HBD", "TPSA", "RB")
PROPERTY_NAMES = PROPERTIES
FAMILIES = ("append_carbon", "append_polar", "append_halogen", "replace_terminal",
            "aromatic_nitrogen", "remove_terminal", "append_fragment")
_FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)


@lru_cache(maxsize=100000)
def canonical(smiles: str) -> str | None:
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None or not mol.GetNumAtoms():
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


@lru_cache(maxsize=100000)
def properties(smiles: str) -> tuple[float, ...]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return (QED.qed(mol), Descriptors.MolLogP(mol), Descriptors.MolWt(mol),
            float(rdMolDescriptors.CalcNumHBA(mol)), float(rdMolDescriptors.CalcNumHBD(mol)),
            rdMolDescriptors.CalcTPSA(mol), float(rdMolDescriptors.CalcNumRotatableBonds(mol)))


@lru_cache(maxsize=100000)
def fingerprint(smiles: str):
    return _FP.GetFingerprint(Chem.MolFromSmiles(smiles))


def calculate_molecular_properties(smiles):
    """Return MolSPC descriptors, or None for an invalid structure."""
    smi = canonical(smiles)
    return dict(zip(PROPERTIES, properties(smi))) if smi is not None else None


def features(smiles) -> np.ndarray:
    result = []
    for smi in smiles:
        fp = np.zeros(512, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fingerprint(smi), fp)
        result.append(np.r_[fp, properties(smi)])
    return np.asarray(result, dtype=np.float32).reshape(-1, 512 + len(PROPERTIES))


@lru_cache(maxsize=100000)
def scaffold(smiles: str) -> str:
    return MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles) or "acyclic"


def nearest_similarity(query, reference):
    refs = [fingerprint(s) for s in reference]
    if not refs:
        return np.zeros(len(query))
    return np.asarray([max(DataStructs.BulkTanimotoSimilarity(fingerprint(s), refs)) for s in query])


@lru_cache(maxsize=30000)
def molecular_graph(smiles: str) -> Data:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError(f"Invalid graph: {smiles}")
    nodes = [atom_to_feature_vector(a) for a in mol.GetAtoms()]
    edges, attrs = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        edges += [(i, j), (j, i)]
        attrs += [bond_to_feature_vector(b)] * 2
    return Data(x=torch.tensor(nodes, dtype=torch.float32),
                edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).t().contiguous(),
                edge_attr=torch.tensor(attrs, dtype=torch.float32).reshape(-1, 3))


def _finish(edit: Chem.RWMol, source: str) -> str | None:
    try:
        mol = edit.GetMol()
        with rdBase.BlockLogs():
            Chem.SanitizeMol(mol)
        if not 2 <= mol.GetNumHeavyAtoms() <= 80 or len(Chem.GetMolFrags(mol)) != 1:
            return None
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        smi = Chem.MolToSmiles(mol, isomericSmiles=True)
        return smi if smi != source else None
    except (ValueError, RuntimeError):
        return None


def enumerate_edits(smiles: str, rng: np.random.Generator, limit: int = 16):
    """Balanced proposals across executable edit families, with exact provenance."""
    source = canonical(smiles)
    mol = Chem.MolFromSmiles(source) if source else None
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return []
    actions = []
    for atom in mol.GetAtoms():
        i, z = atom.GetIdx(), atom.GetAtomicNum()
        if atom.GetFormalCharge() != 0:
            continue
        if atom.GetTotalNumHs() > 0 and z in (6, 7, 8, 16):
            for new_z, family in [(6, 0), (7, 1), (8, 1), (9, 2), (17, 2)]:
                actions.append((family, "append", i, new_z))
            if z in (6, 7):
                for fragment in ("C#N", "C(=O)N", "OC"):
                    actions.append((6, "fragment", i, fragment))
        if atom.GetDegree() == 1 and not atom.IsInRing():
            bond = atom.GetBonds()[0]
            if bond.GetBondType() == Chem.BondType.SINGLE and z in (6, 7, 8, 9, 17, 35):
                for new_z in (6, 7, 8, 9, 17):
                    if new_z != z:
                        actions.append((3, "replace", i, new_z))
                if mol.GetNumHeavyAtoms() > 3:
                    actions.append((5, "remove", i, 0))
        if atom.GetIsAromatic() and atom.GetDegree() == 2:
            if z == 6 and atom.GetTotalNumHs() == 1:
                actions.append((4, "replace", i, 7))
            elif z == 7 and atom.GetTotalNumHs() == 0:
                actions.append((4, "replace", i, 6))
    rng.shuffle(actions)
    # Round robin the shuffled action families, preventing append-carbon dominance.
    queues = [[a for a in actions if a[0] == k] for k in range(len(FAMILIES))]
    family_order = rng.permutation(len(FAMILIES))
    balanced = [queues[k][j] for j in range(max(map(len, queues), default=0))
                for k in family_order if j < len(queues[k])]
    seen, records = set(), []
    for family, operation, i, value in balanced:
        edit = Chem.RWMol(mol)
        if operation == "append":
            j = edit.AddAtom(Chem.Atom(value))
            edit.AddBond(i, j, Chem.BondType.SINGLE)
        elif operation == "fragment":
            fragment = Chem.MolFromSmiles(value)
            edit = Chem.RWMol(Chem.CombineMols(mol, fragment))
            edit.AddBond(i, mol.GetNumAtoms(), Chem.BondType.SINGLE)
        elif operation == "remove":
            edit.RemoveAtom(i)
        else:
            atom = edit.GetAtomWithIdx(i)
            atom.SetAtomicNum(value)
            atom.SetNumExplicitHs(0)
            atom.SetNoImplicit(False)
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        candidate = _finish(edit, source)
        if candidate and candidate not in seen:
            seen.add(candidate)
            records.append(dict(source_smiles=source, augmented_smiles=candidate,
                                action=FAMILIES[family], family=family,
                                edit_path=f"{operation}:{i}:{value}", edit_steps=1))
        if len(records) >= limit:
            break
    return records


def propose(smiles, seed=42, per_source=10, max_sources=200, two_step_fraction=.25):
    """Create a candidate pool; selection policy controls region/direction/scale."""
    rng = np.random.default_rng(seed)
    known = set(smiles)
    indices = rng.permutation(len(smiles))[:max_sources]
    seen, records = set(known), []
    for i in indices:
        first = enumerate_edits(smiles[i], rng, per_source)
        candidates = list(first)
        if first and rng.random() < two_step_fraction:
            parent = first[int(rng.integers(len(first)))]
            for second in enumerate_edits(parent['augmented_smiles'], rng, max(2, per_source // 3)):
                second.update(source_smiles=parent['source_smiles'], edit_steps=2,
                              edit_path=parent['edit_path'] + ";" + second['edit_path'])
                candidates.append(second)
        for row in candidates:
            if row['augmented_smiles'] not in seen:
                seen.add(row['augmented_smiles'])
                row.update(dict(zip(PROPERTIES, properties(row['augmented_smiles']))))
                records.append(row)
    return records
