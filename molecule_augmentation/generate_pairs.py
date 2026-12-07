#!/usr/bin/env python
"""Generate molecular augmentation data using learned chemical-space repair."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from molecule_augmentation.space_repair import ChemicalSpaceRepair, RepairConfig
    from molecule_augmentation.repair_chemistry import PROPERTIES, properties
else:
    from .space_repair import ChemicalSpaceRepair, RepairConfig
    from .repair_chemistry import PROPERTIES, properties


def augment_molecular_dataset(dataframe, property_name, percentage=0.10, seed=42,
                              *, config=None, excluded_smiles=()):
    """Fit training-only repair and return generated rows (no interpolated labels).

    The budget is rounded from the number of unique canonical training identities.
    Use ChemicalSpaceRepair directly to retain the fitted model and audit records.
    """
    if not math.isfinite(percentage) or percentage < 0:
        raise ValueError("percentage must be finite and non-negative")
    repair = ChemicalSpaceRepair(config or RepairConfig(seed=seed)).fit(dataframe, property_name)
    return repair.generate(round(len(repair.frame) * percentage), excluded_smiles)


def molopt_pairs(augmented):
    """Pair table with seven descriptors recomputed from the actual structures."""
    pairs = augmented.rename(columns={'source_smiles': 'src_smi', 'augmented_smiles': 'tgt_smi'}).copy()
    for i, prop in enumerate(PROPERTIES):
        pairs['opt_pred_' + prop] = [properties(s)[i] for s in pairs.tgt_smi]
        pairs['origin_pred_' + prop] = [properties(s)[i] for s in pairs.src_smi]
        pairs['change_' + prop] = pairs['opt_pred_' + prop] - pairs['origin_pred_' + prop]
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Training-only CSV with smiles')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--property', required=True, help='Target column; created in explicit oracle mode')
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument('--percentage', '--perc', type=float, default=0.10)
    budget.add_argument('--count', type=int, help='Requested number of new molecules')
    parser.add_argument('--oracle-property', choices=PROPERTIES)
    parser.add_argument('--task-type', choices=['regression', 'classification'], default='regression')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--episodes', type=int, default=8)
    parser.add_argument('--graph-epochs', type=int, default=10)
    parser.add_argument('--policy', choices=['meta', 'uniform', 'density', 'error'], default='meta')
    parser.add_argument('--exclude', type=Path, help='Heldout CSV with smiles; only identities are read')
    args = parser.parse_args()
    if args.count is not None and args.count < 0:
        parser.error('--count must be non-negative')
    if not math.isfinite(args.percentage) or args.percentage < 0:
        parser.error('--percentage must be finite and non-negative')
    audit = args.output.with_suffix('.audit')
    pair_output = args.output.with_name(args.output.stem + '_molopt.csv')
    for path in (args.output, audit, pair_output):
        if path.exists():
            parser.error(f'Refusing to overwrite {path}')
    config = RepairConfig(seed=args.seed, episodes=args.episodes, graph_epochs=args.graph_epochs,
                          policy=args.policy, oracle_property=args.oracle_property, task_type=args.task_type)
    try:
        config.validate()
    except ValueError as error:
        parser.error(str(error))
    excluded = pd.read_csv(args.exclude, usecols=['smiles']).smiles.tolist() if args.exclude else ()
    import torch
    torch.set_num_threads(1)
    repair = ChemicalSpaceRepair(config).fit(pd.read_csv(args.input), args.property)
    count = args.count if args.count is not None else round(len(repair.frame) * args.percentage)
    augmented = repair.generate(count, excluded_smiles=excluded)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    augmented.to_csv(args.output, index=False)
    molopt_pairs(augmented).to_csv(pair_output, index=False)
    repair.save(audit)
    print(f'Generated {len(augmented)}/{count} molecules; '
          f'{int(augmented.target_mask.sum())} target-supervised. Output: {args.output}')


if __name__ == '__main__':
    main()
