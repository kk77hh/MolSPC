"""Compatibility imports for callers migrating to chemical-space repair.

The submitted implementation lives in space_repair.py and repair_chemistry.py.
Pairwise interpolation has been retired; fitting repair requires a training set.
"""
from .repair_chemistry import PROPERTY_NAMES, calculate_molecular_properties
from .generate_pairs import augment_molecular_dataset


def interpolate_smiles(*args, **kwargs):
    raise NotImplementedError(
        "Pairwise interpolation has been replaced by chemical-space repair. "
        "Use ChemicalSpaceRepair(RepairConfig(...)).fit(train_df, target).generate(count)."
    )
