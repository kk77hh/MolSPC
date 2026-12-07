# MolSPC

**Molecular Foundation Modeling with Learned Chemical-Space Repair**

MolSPC combines molecular graphs and language modeling for de novo generation and multi-objective lead optimization. A conditioning task specifies one or more of QED, LogP, molecular weight (MW), hydrogen-bond acceptors (HBA), hydrogen-bond donors (HBD), topological polar surface area (TPSA), and rotatable bonds (RB). For example, `QED+MW` requests both QED and molecular weight.

## Installation

Run the commands from the directory containing `stage2.py`. The supplied Linux environment specifies Python 3.8, PyTorch 2.0, PyTorch Geometric 2.3, and CUDA 11.7. [Conda environment](environment.yml)

```bash
conda env create -f environment.yml
conda activate molspc
```

## Run the CPU example

The example uses 80 ESOL molecules to illustrate how repair selects structural edits and assigns target labels. It runs independently of the MolSPC checkpoints. Choose a fresh output directory.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m molecule_augmentation.examples.run_examples --output data_aug/repair_examples
```

Open `data_aug/repair_examples/REPORT.md` to inspect source and generated structures, QED values, and ESOL target masks. The example uses only an internal training split. For other datasets, the guide covers training-only inputs, output fields, tests, and export to MolSPC. [Augmentation guide](molecule_augmentation/README.md) · [Repair algorithm](molecule_augmentation/ALGORITHM.md)

## Prepare the model and data

Stages 1 and 2 follow the MolCA approach. The stage 3 workflow below starts from a stage 2 checkpoint. The model also loads a SciBERT tokenizer, configuration, and weights from `bert_pretrained/`, a graph encoder from `gin_pretrained/graphcl_80.pth`, and the Galactica language model. Paths are relative to the repository root. [MolCA implementation](https://github.com/acharkq/MolCA) · [MolSPC data and checkpoints](https://huggingface.co/kk77hh/MolSPC/tree/main)

Both preparation scripts read the included optimization pairs in `datasets/dataset_train.csv` and `datasets/dataset_test.csv`. Run each script once in a fresh output location. They create numbered directories for each molecular pair.

| Workflow | Preparation command | Training directory | Validation directory |
| --- | --- | --- | --- |
| Stage 3 pretraining | `python data_pretrain_stage3.py` | `data/compare/train/` | `data/compare/valid/` |
| Lead optimization | `python data_finetune_molopt.py` | `data/opt/train/` | `data/opt/valid/` |

The scripts use the training CSV for training and sample 2,000 and 1,000 rows, respectively, from the test CSV for validation (`random_state=42`). They then shuffle row order with an unseeded NumPy permutation. The paired data loaders use the validation directories shown above. Keep the trailing slash on the training path and the supplied `graph_data.pt` in the repository root for the pretraining loader.

## Train and evaluate

The commands use two GPUs. Set `--init_checkpoint` to the checkpoint for the corresponding stage. Evaluation runs the validation loader and writes predictions and targets to `valid_result/`.

### Pretraining

```bash
python stage2.py \
  --root data/compare/train/ \
  --devices 0,1 \
  --filename stage3_pretrain \
  --stage2_path all_checkpoints/pretrain_stage2.ckpt \
  --init_checkpoint all_checkpoints/pretrain_stage2.ckpt \
  --opt_model facebook/galactica-1.3b \
  --mode pretrain \
  --prompt '[START_I_SMILES]{}[END_I_SMILES]' \
  --tune_gnn --llm_tune lora --double True \
  --max_epochs 20 --batch_size 8 --inference_batch_size 2
```

### Fine-tuning

```bash
python stage2.py \
  --root data/opt/train/ \
  --devices 0,1 \
  --filename molopt \
  --stage2_path all_checkpoints/pretrain_stage3.ckpt \
  --init_checkpoint all_checkpoints/pretrain_stage3.ckpt \
  --opt_model facebook/galactica-1.3b \
  --mode ft \
  --prompt '[START_I_SMILES]{}[END_I_SMILES]' \
  --tune_gnn --llm_tune lora --double True \
  --max_epochs 8 --batch_size 16 --inference_batch_size 2
```

### Evaluation

```bash
python stage2.py \
  --root data/opt/train/ \
  --devices 0,1 \
  --filename molopt \
  --stage2_path all_checkpoints/molopt/last.ckpt \
  --init_checkpoint all_checkpoints/molopt/last.ckpt \
  --opt_model facebook/galactica-1.3b \
  --mode eval \
  --prompt '[START_I_SMILES]{}[END_I_SMILES]' \
  --tune_gnn --llm_tune lora --double True --batch_size 1
```

## Validation and reproducibility

Run the repair test suite after activating the supplied environment.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m unittest discover -s molecule_augmentation/tests -v
```

Record the checkpoint version, random seed, data split identities, repair policy,
actual generated count, supervision mode, and audit directory for each experiment.
Apply repair to the outer training split only. RDKit validity checks do not
establish synthetic accessibility, and teacher risk estimates do not guarantee
out-of-distribution calibration. For oracle tasks, the probe receives the
corresponding computed descriptor. Evaluate downstream MolSPC performance with a
separate training and validation experiment.

Generated data, checkpoints, and prediction files are intentionally written to
experiment-specific directories and are not part of this source submission.

## Citation

Please cite the MolSPC paper and report the checkpoint version, repair policy,
random seed, target supervision mode, and actual augmentation count used in each
experiment.
