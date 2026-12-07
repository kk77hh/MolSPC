"""Export repaired molecules to MolSPC's graph/text fine-tuning layout safely."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.data import Data
from .repair_chemistry import PROPERTIES, canonical, properties


def molspc_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    chiralities = [Chem.ChiralType.CHI_UNSPECIFIED, Chem.ChiralType.CHI_TETRAHEDRAL_CW,
                  Chem.ChiralType.CHI_TETRAHEDRAL_CCW, Chem.ChiralType.CHI_OTHER]
    bonds = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
    directions = [Chem.BondDir.NONE, Chem.BondDir.ENDUPRIGHT, Chem.BondDir.ENDDOWNRIGHT]
    x = [[atom.GetAtomicNum() - 1, chiralities.index(atom.GetChiralTag())] for atom in mol.GetAtoms()]
    edges, attributes = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges += [(i, j), (j, i)]
        attributes += [[bonds.index(bond.GetBondType()), directions.index(bond.GetBondDir())]] * 2
    return Data(x=torch.tensor(x, dtype=torch.long),
                edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).t().contiguous(),
                edge_attr=torch.tensor(attributes, dtype=torch.long).reshape(-1, 2))


def export(frame, output, tasks='QED+MW'):
    columns = tasks.split('+')
    if set(columns) - set(PROPERTIES):
        raise ValueError(f'Unknown tasks: {tasks}')
    if not {'source_smiles', 'augmented_smiles'} <= set(frame.columns):
        raise ValueError('Input requires source_smiles and augmented_smiles')
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite {output}')
    records = []
    for row in frame.itertuples(index=False):
        source, target = canonical(row.source_smiles), canonical(row.augmented_smiles)
        if source is None or target is None:
            raise ValueError('Invalid source or generated molecule')
        records.append((source, target, dict(zip(PROPERTIES, properties(target)))))
    # All validation precedes creation of the external training layout.
    output.mkdir(parents=True, exist_ok=True)
    for i, (source, target, prop) in enumerate(records):
        for directory in ('graph1', 'graph2', 'smiles1', 'smiles2', 'text', 'value'):
            (output / directory / str(i)).mkdir(parents=True, exist_ok=False)
        torch.save(molspc_graph(source), output / 'graph1' / str(i) / 'graph_data.pt')
        torch.save(molspc_graph(target), output / 'graph2' / str(i) / 'graph_data.pt')
        (output / 'smiles1' / str(i) / 'text.txt').write_text(source)
        (output / 'smiles2' / str(i) / 'text.txt').write_text(target)
        (output / 'text' / str(i) / 'text.txt').write_text(f'[START_I_SMILES]{target}[END_I_SMILES].\n')
        value = '; '.join(f'[{p}: {prop[p]:.2f}]' for p in columns)
        (output / 'value' / str(i) / 'text.txt').write_text(tasks + ' ' + value)
    frame.to_csv(output / 'provenance.csv', index=False)
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tasks', default='QED+MW')
    args = parser.parse_args()
    count = export(pd.read_csv(args.input), args.output, args.tasks)
    print(f'Exported {count} MolSPC training examples to {args.output}')


if __name__ == '__main__':
    main()
