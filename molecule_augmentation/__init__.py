"""MolSPC molecular augmentation by learned chemical-space repair."""

__all__ = ["ChemicalSpaceRepair", "RepairConfig", "augment_molecular_dataset",
           "PROPERTY_NAMES", "calculate_molecular_properties"]


def __getattr__(name):
    if name in {"ChemicalSpaceRepair", "RepairConfig"}:
        from . import space_repair
        return getattr(space_repair, name)
    if name == "augment_molecular_dataset":
        from .generate_pairs import augment_molecular_dataset
        return augment_molecular_dataset
    if name in {"PROPERTY_NAMES", "calculate_molecular_properties"}:
        from . import repair_chemistry
        return getattr(repair_chemistry, name)
    raise AttributeError(name)
