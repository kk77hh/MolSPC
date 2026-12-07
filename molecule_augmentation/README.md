# Learned chemical-space repair

This package augments a molecular training set with valid structures selected for
expected learning value. It proposes discrete edits to individual training molecules and exports source–product pairs for MolSPC.

The algorithm masks regions inside the training split, fits a graph context
encoder, calibrated teacher, and prediction probe on visible molecules, and
measures the improvement on the hidden region after adding candidate batches.
An acquisition model learns which region, edit family, edit length, and
supervision mode to select. The full procedure is documented in
[`ALGORITHM.md`](ALGORITHM.md).

## Quick start

Run these commands from the repository root and choose a new output filename for each run. The input must contain a `smiles`
column and a numeric target column. At least 16 unique valid molecules are
required after canonicalization. The ESOL paths in the first command refer to your own training and held-out splits. Omit `--exclude` if you do not supply a held-out SMILES file.

```bash
python -m molecule_augmentation.generate_pairs \
  --input data/esol_train.csv \
  --property 'measured log solubility in mols per litre' \
  --percentage 0.10 \
  --exclude data/esol_heldout.csv \
  --output data_aug/esol_repair.csv \
  --seed 42
```

`--exclude` reads only the `smiles` column and removes matching canonical
identities from the generated output. Do not pass validation or test labels to
`fit`. Use `--count` for a fixed budget or `--percentage` for a fraction of unique training identities. The actual yield can be smaller than the requested budget.

RDKit-computable targets require explicit oracle mode. The input target column
can be absent in this case.

```bash
python -m molecule_augmentation.space_repair \
  --input molecule_augmentation/examples/esol_train_example.csv \
  --property QED \
  --oracle-property QED \
  --count 24 \
  --output data_aug/qed_repair.csv \
  --seed 42
```

Both command-line entry points accept `--episodes`, `--graph-epochs`,
`--policy meta|uniform|density|error`, and
`--task-type regression|classification`. The `meta` policy learns from measured
hidden-region gains. The other policies are useful for controlled comparisons.
Classification targets must be 0 or 1 and must not conflict for one canonical
identity. Each classification episode needs both classes in its hidden set and at least three visible molecules per class. Oracle labeling supports regression.

The bundled property tables use the following target columns. Split these tables by molecule before fitting repair for an evaluation.

| Dataset | Target column |
| --- | --- |
| [ESOL](datasets/esol/esol.csv) | `measured log solubility in mols per litre` |
| [FreeSolv](datasets/freesolv/freesolv.csv) | `expt` |
| [Lipophilicity](datasets/lipo/lipo.csv) | `y` |
| [TPSA](datasets/tpsa/tpsa.csv) | `tpsa` |

## Output files

A run with output stem `NAME` creates the following files.

| Path | Description |
| --- | --- |
| `NAME.csv` | Generated structures, edit paths, supervision fields, and descriptors |
| `NAME_molopt.csv` | Source and target SMILES with recomputed descriptor changes |
| `NAME.audit/episodes.csv` | Masking episodes and held-region losses |
| `NAME.audit/episode_membership.csv` | Visible and hidden molecule identities |
| `NAME.audit/trials.csv` | Matched control and augmented trial losses |
| `NAME.audit/rounds.csv` | Candidate and selected counts by round |
| `NAME.audit/audit.json` | Configuration, hashes, and teacher calibration metadata |
| `NAME.audit/repair.joblib` | Serialized fitted repair state |

The command refuses to overwrite an existing output. For `meta`, audit records
contain the policy-learning trials. Other policies do not fit a gain model and
may leave the trial table empty. `policy_score` ranks candidate batches and is
not an experimental measurement.

## Target supervision

| Condition | `augmented_y` | `target_weight` |
| --- | --- | ---: |
| Explicit `--oracle-property` | Recomputed from the generated structure | 1 |
| Calibrated teacher accepts target supervision | Calibrated prediction, or a soft probability for classification | At most 0.5 |
| Teacher rejects the target or policy selects auxiliary supervision | Missing | 0 |

A missing target is represented by `target_mask=False` and an empty CSV value.
The seven RDKit descriptors remain available for auxiliary supervision. RDKit LogP must
not be used as a substitute for experimental logD or other experimental targets.

## MolSPC export

```bash
python -m molecule_augmentation.export_repair_molopt \
  --input data_aug/qed_repair.csv \
  --output data/repair/train \
  --tasks QED+MW
```

The exporter writes `graph1`, `graph2`, `smiles1`, `smiles2`, `text`, `value`, and
`provenance.csv`. Descriptor values are recomputed from the target structure.
The export contains generated pairs only. Combine them with original training
pairs according to the experiment protocol and prepare validation independently.

## Python API

```python
from molecule_augmentation import ChemicalSpaceRepair, RepairConfig

repair = ChemicalSpaceRepair(RepairConfig(seed=42, episodes=8))
repair.fit(train_df, target="measured log solubility in mols per litre")
augmented = repair.generate(100, excluded_smiles=heldout_smiles)
repair.save("data_aug/esol_repair.audit")
```

`augment_molecular_dataset` remains available as a convenience wrapper. Use
`ChemicalSpaceRepair` when audit records or a fitted state are required.

## Demonstration and tests

The 80-molecule example uses the target column `measured_log_solubility`. The subset was sampled from ESOL after averaging repeated measurements per canonical SMILES in first-occurrence order (pandas `groupby(..., sort=False)` followed by `sample(n=80, random_state=42)`). The demonstration runs three episodes with up to four trials each and two graph-encoder epochs. [Example input](examples/esol_train_example.csv)

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m molecule_augmentation.examples.run_examples \
  --output data_aug/repair_examples
```

Open `data_aug/repair_examples/REPORT.md` to inspect the molecule drawings and labels. Run the repair and export tests with the command below.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m unittest discover -s molecule_augmentation/tests -v
```

The prediction probe includes the seven computed descriptors. For an oracle task,
the target descriptor is therefore present in the probe features. Use independent
MolSPC training and evaluation to assess downstream performance.
