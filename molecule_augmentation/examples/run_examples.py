"""Reproduce inspectable edit, oracle-label and experimental-label repair examples."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import Draw

from molecule_augmentation import ChemicalSpaceRepair, RepairConfig
from molecule_augmentation.repair_chemistry import FAMILIES, PROPERTIES, properties, propose

HERE = Path(__file__).resolve().parent


def draw_pairs(frame, output, legends):
    molecules = []
    for row in frame.itertuples(index=False):
        molecules.extend([Chem.MolFromSmiles(row.source_smiles), Chem.MolFromSmiles(row.augmented_smiles)])
    svg = Draw.MolsToGridImage(molecules, molsPerRow=2, subImgSize=(430, 220),
                              legends=legends, useSVG=True)
    output.write_text(svg, encoding='utf-8')


def draw_repair(frame, output):
    rows = frame.head(6)
    legends = []
    for i, row in enumerate(rows.itertuples(index=False), 1):
        label = f'y={row.augmented_y:.3f}' if row.target_mask else 'y=missing (auxiliary only)'
        legends.extend([f'{i}. Source', f'{row.action}; {label}\nw={row.target_weight:.3f}; steps={row.edit_steps}'])
    draw_pairs(rows, output, legends)


def example_edits(output, seed):
    sources = ['CCOc1ccccc1', 'CC(=O)Nc1ccccc1', 'CCCO', 'c1ccncc1']
    pool = pd.DataFrame(propose(sources, seed=seed, per_source=32, max_sources=4, two_step_fraction=1.))
    chosen = []
    for family in FAMILIES:
        chosen.append(pool[(pool.action == family) & (pool.edit_steps == 1)].iloc[0])
    chosen.append(pool[pool.edit_steps == 2].iloc[0])
    edits = pd.DataFrame(chosen).reset_index(drop=True)
    legends = []
    for i, row in enumerate(edits.itertuples(index=False), 1):
        original = dict(zip(PROPERTIES, properties(row.source_smiles)))
        for prop in PROPERTIES:
            edits.loc[i - 1, 'source_' + prop] = original[prop]
            edits.loc[i - 1, 'delta_' + prop] = getattr(row, prop) - original[prop]
        legends.extend([f'{i}. Source', f'{row.action}; steps={row.edit_steps}\n{row.edit_path}'])
    edits.to_csv(output / 'edit_examples.csv', index=False)
    draw_pairs(edits, output / 'edit_examples.svg', legends)
    return edits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'output')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f'Refusing to overwrite {args.output}; choose a new directory')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    train = pd.read_csv(HERE / 'esol_train_example.csv')
    edits = example_edits(args.output, args.seed)
    # Small, explicitly documented demonstration budget, covering all three mask kinds.
    common = dict(seed=args.seed, episodes=3, trials_per_episode=4, graph_epochs=2,
                  teacher_trees=16, probe_steps=20, trial_steps=5, batch_size=4,
                  max_sources=60, candidates_per_source=8, rounds=3)
    summary = {}
    for name, target, oracle in [('qed', 'QED', 'QED'), ('esol', 'measured_log_solubility', None)]:
        repair = ChemicalSpaceRepair(RepairConfig(**common, oracle_property=oracle)).fit(train, target)
        if name == 'esol':
            # Inspect the first-round teacher gate before the policy chooses supervision.
            pool, *_ = repair.state.candidates(args.seed + 7919)
            pool = pool.copy()
            pool.loc[~pool.target_mask, 'augmented_y'] = np.nan
            pool.to_csv(args.output / 'esol_candidate_labels.csv', index=False)
            inspected = pd.concat([pool[pool.target_mask].head(3), pool[~pool.target_mask].head(3)])
            draw_repair(inspected, args.output / 'esol_candidate_labels.svg')
            summary['esol_teacher_gate'] = dict(candidates=len(pool),
                eligible=int(pool.target_mask.sum()), masked=int((~pool.target_mask).sum()))
        augmented = repair.generate(24)
        augmented.to_csv(args.output / f'{name}_repair.csv', index=False)
        repair.save(args.output / f'{name}.audit')
        draw_repair(augmented, args.output / f'{name}_repair.svg')
        summary[name] = dict(requested=24, generated=len(augmented),
            target_supervised=int(augmented.target_mask.sum()),
            target_masked=int((~augmented.target_mask).sum()),
            label_sources=augmented.label_source.value_counts().to_dict(),
            supervision=augmented.supervision.value_counts().to_dict(),
            action_counts=augmented.action.value_counts().to_dict(),
            config=asdict(repair.config), trials=len(repair.trial_records),
            positive_trials=sum(t['normalized_gain'] > 0 for t in repair.trial_records))
        print(f'{name}: {len(augmented)} generated, {summary[name]["target_supervised"]} target-supervised', flush=True)
    summary['input_sha256'] = hashlib.sha256((HERE / 'esol_train_example.csv').read_bytes()).hexdigest()
    summary['python'] = platform.python_version()
    summary['versions'] = {p: importlib.metadata.version(p) for p in
                           ['numpy', 'pandas', 'scipy', 'scikit-learn', 'rdkit', 'torch', 'torch-geometric', 'ogb']}
    summary['code_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(HERE.parent.glob('*.py'))}
    summary['runner_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    lines = ['# Chemical-space repair on the ESOL example', '',
        'This report was generated by `python -m molecule_augmentation.examples.run_examples`.',
        'The fixed 80-molecule ESOL subset is used only for demonstration. It has no outer test split and its small budget is not a downstream performance evaluation.', '',
        '## 1. Discrete edit candidates', '',
        'The table shows a one-step edit from each of the seven families and one two-step edit before policy selection.',
        'Atom indices in `edit_path` are zero-based and refer to the canonical SMILES at that step. Semicolons separate sequential operations.',
        'For a two-step edit, `action` and `family` identify the final edit family. Use `edit_path` for the complete sequence.', '',
        '![Seven edit families and one two-step edit](edit_examples.svg)', '',
        '| Final edit | Steps | Source SMILES | Generated SMILES | ΔQED | ΔMW |', '| --- | ---: | --- | --- | ---: | ---: |']
    for row in edits.itertuples(index=False):
        lines.append(f'| {row.action} | {row.edit_steps} | `{row.source_smiles}` | `{row.augmented_smiles}` | {row.delta_QED:.4f} | {row.delta_MW:.3f} |')
    for number, name, title in [(2, 'qed', 'QED from generated structures'), (3, 'esol', 'ESOL teacher labels and target masking')]:
        s = summary[name]
        lines.extend(['', f'## {number}. {title}', '',
            f'{s["requested"]} requested, {s["generated"]} generated, {s["target_supervised"]} target-supervised, and {s["target_masked"]} target-masked.',
            f'{s["trials"]} trials were run across three training-only masking episodes. {s["positive_trials"]} trials had positive gains. All gains are stored in `{name}.audit/trials.csv`.', '',
            f'![First six selected molecules]({name}_repair.svg)', '',
            f'Full structures, edit paths, rounds, policy scores, and label metadata are in [{name}_repair.csv]({name}_repair.csv).'])
    gate = summary['esol_teacher_gate']
    lines.extend(['', '## 4. ESOL teacher gating and policy selection', '',
        f'In the first round, the teacher accepted target pseudo-labels for {gate["eligible"]} of {gate["candidates"]} candidates and masked {gate["masked"]}.',
        'Up to three teacher-accepted and teacher-masked candidates are shown before policy selection. The policy can still select a masked candidate for auxiliary supervision.', '',
        '![Teacher-gated candidate examples](esol_candidate_labels.svg)', '',
        'Candidate labels are in [esol_candidate_labels.csv](esol_candidate_labels.csv), and final selections are in `esol_repair.csv`.',
        f'The selected supervision modes in this small demonstration are `{summary["esol"]["supervision"]}`. Auxiliary supervision remains distinct from target pseudo-label augmentation.'])
    lines.extend(['', '## How to inspect the output', '',
        '- Compare `source_smiles` and `augmented_smiles` and use `edit_path` and `edit_steps` to explain structural changes. A generated molecule does not necessarily improve QED or lie between observed property values.',
        '- QED is recomputed from the generated structure with `target_weight=1`. ESOL uses a training-fitted teacher with pseudo-label weights at most 0.5.',
        '- When `target_mask=False`, `augmented_y` is empty and the target weight is zero. The molecule still carries all seven descriptors for auxiliary learning.',
        '- `supervision=auxiliary` means that the policy selected auxiliary supervision only. `supervision=calibrated` can still be masked by teacher gating.',
        '- `teacher_mean` is a model prediction. `policy_score` combines predicted batch gain with a coverage tie-breaker. Neither is an experimental measurement or a downstream result.',
        '- Use `episode_membership.csv` to inspect visible and hidden identities and `rounds.csv` to inspect candidate and selected counts.',
        '- Passing the RDKit checks indicates structural validity under the implemented filters. It does not validate a synthetic route.',
        '- The QED demonstration gives the probe the QED descriptor, which creates a target shortcut. Its gains do not establish an improvement in the graph model or MolSPC.', '',
        'Input and source hashes, dependency versions, and the demonstration configuration are recorded in [summary.json](summary.json).', ''])
    (args.output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
