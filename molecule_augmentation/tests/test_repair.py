"""Behavioral checks for submitted repair, labels and MolSPC integration."""
import copy
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
import torch

from molecule_augmentation import ChemicalSpaceRepair, RepairConfig, augment_molecular_dataset
from molecule_augmentation.export_repair_molopt import export
from molecule_augmentation.generate_pairs import molopt_pairs
from molecule_augmentation.repair_chemistry import PROPERTIES, canonical, properties, propose
from molecule_augmentation.repair_models import Probe, fit_probe
from molecule_augmentation.space_repair import clean_training, make_episode

INPUT = Path(__file__).resolve().parents[1] / 'examples/esol_train_example.csv'


def small_config(**overrides):
    config = dict(seed=42, episodes=3, trials_per_episode=4, graph_epochs=1,
                  teacher_trees=8, probe_steps=8, trial_steps=3, batch_size=4,
                  max_sources=20, candidates_per_source=6, rounds=2)
    config.update(overrides)
    return RepairConfig(**config)


class RepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.frame = pd.read_csv(INPUT).head(40)
        cls.oracle = ChemicalSpaceRepair(small_config(oracle_property='QED')).fit(cls.frame, 'QED')

    def test_episode_identity_isolation_and_rewards(self):
        for episode in range(3):
            members = [r for r in self.oracle.membership if r['episode'] == episode]
            visible = {r['smiles'] for r in members if r['role'] == 'visible'}
            hidden = {r['smiles'] for r in members if r['role'] == 'hidden_evaluation_only'}
            self.assertFalse(visible & hidden)
            self.assertEqual(visible | hidden, self.oracle.fit_smiles)
        self.assertEqual(len(self.oracle.trial_records), 12)
        for trial in self.oracle.trial_records:
            self.assertAlmostEqual(trial['normalized_gain'], trial['control_loss'] - trial['augmented_loss'])

    def test_exact_labels_unique_valid_structures_and_exclusions(self):
        original = copy.deepcopy(self.oracle).generate(8)
        # Noncanonical spelling of an excluded identity must also be filtered.
        blocked = Chem.MolToSmiles(Chem.MolFromSmiles(original.augmented_smiles.iloc[0]), canonical=False)
        result = copy.deepcopy(self.oracle).generate(8, excluded_smiles=[blocked])
        self.assertGreater(len(result), 0)
        self.assertTrue(result.augmented_smiles.is_unique)
        self.assertFalse(set(result.augmented_smiles) & (self.oracle.fit_smiles | {canonical(blocked)}))
        self.assertTrue(result.target_mask.all())
        np.testing.assert_allclose(result.target_weight, 1)
        for row in result.itertuples(index=False):
            mol = Chem.MolFromSmiles(row.augmented_smiles)
            self.assertIsNotNone(mol)
            self.assertEqual(len(Chem.GetMolFrags(mol)), 1)
            np.testing.assert_allclose([getattr(row, p) for p in PROPERTIES], properties(row.augmented_smiles))
            self.assertAlmostEqual(row.augmented_y, properties(row.augmented_smiles)[0])

    def test_experimental_labels_mask_and_auxiliary_properties(self):
        repair = ChemicalSpaceRepair(small_config()).fit(self.frame, 'measured_log_solubility')
        result = repair.generate(12)
        masked = ~result.target_mask
        self.assertTrue(result.loc[masked, 'augmented_y'].isna().all())
        self.assertTrue((result.loc[masked, 'target_weight'] == 0).all())
        self.assertTrue(result.loc[~masked, 'target_weight'].between(0, .5, inclusive='right').all())
        np.testing.assert_allclose(result.loc[~masked, 'augmented_y'], result.loc[~masked, 'teacher_mean'])
        self.assertTrue(np.isfinite(result[list(PROPERTIES)]).all().all())

    def test_no_information_augmentation_has_zero_effect(self):
        torch.manual_seed(12)
        x, y = torch.randn(12, 6), torch.randn(12, 8)
        weights = torch.ones_like(y)
        control = Probe(6)
        augmented = copy.deepcopy(control)
        fit_probe(control, x, y, weights, steps=3, seed=9)
        fit_probe(augmented, x, y, weights, steps=3, seed=9,
                  augmentation=(x[:4], y[:4], torch.zeros_like(y[:4])))
        for a, b in zip(control.parameters(), augmented.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_save_reload_and_repeat_fit_are_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.oracle.save(tmp)
            loaded = joblib.load(Path(tmp) / 'repair.joblib')
            expected = copy.deepcopy(self.oracle).generate(6)
            pd.testing.assert_frame_equal(expected, loaded.generate(6))
            repeated = ChemicalSpaceRepair(small_config(oracle_property='QED')).fit(self.frame, 'QED')
            pd.testing.assert_frame_equal(expected, repeated.generate(6))

    def test_public_api_uses_repair(self):
        result = augment_molecular_dataset(self.frame, 'QED', percentage=.1,
            config=small_config(policy='uniform', oracle_property='QED'))
        self.assertEqual(len(result), 4)
        self.assertIn('edit_path', result)
        self.assertNotIn('interpolated_with_smiles', result)
        from molecule_augmentation.virtual_intermediates import interpolate_smiles
        with self.assertRaisesRegex(NotImplementedError, 'ChemicalSpaceRepair'):
            interpolate_smiles('CCO', 'CCN')

    def test_classification_soft_labels_and_validation(self):
        frame = self.frame.copy()
        frame['binary'] = (frame.measured_log_solubility > frame.measured_log_solubility.median()).astype(int)
        cleaned = clean_training(frame, 'binary', task_type='classification')
        for kind in ['neighborhood', 'property_band', 'scaffold']:
            visible, hidden = make_episode(cleaned, kind, seed=42, task_type='classification')
            self.assertEqual(cleaned.iloc[visible].target.nunique(), 2)
            self.assertEqual(cleaned.iloc[hidden].target.nunique(), 2)
        repair = ChemicalSpaceRepair(small_config(task_type='classification')).fit(frame, 'binary')
        result = repair.generate(8)
        self.assertTrue(result.teacher_mean.between(0, 1).all())
        self.assertTrue(result.loc[result.target_mask, 'augmented_y'].between(0, 1).all())
        self.assertTrue(all(r['reward_metric'] == 'log_loss' for r in repair.trial_records))
        conflicting = pd.concat([frame, frame.iloc[:1].assign(binary=1-frame.binary.iloc[0])])
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            clean_training(conflicting, 'binary', 'classification')

    def test_empty_output_and_export_roundtrip(self):
        empty = copy.deepcopy(self.oracle).generate(0)
        self.assertTrue(empty.empty)
        self.assertIn('opt_pred_QED', molopt_pairs(empty))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(export(empty, Path(tmp) / 'empty'), 0)
            result = copy.deepcopy(self.oracle).generate(2)
            dest = Path(tmp) / 'train'
            self.assertEqual(export(result, dest, tasks='QED+MW'), 2)
            for i, row in enumerate(result.itertuples(index=False)):
                graph = torch.load(dest / 'graph2' / str(i) / 'graph_data.pt', weights_only=False)
                self.assertEqual(graph.num_nodes, Chem.MolFromSmiles(row.augmented_smiles).GetNumAtoms())
                self.assertEqual(graph.x.shape[1], 2)
                self.assertEqual(graph.edge_attr.shape[1], 2)
                value = (dest / 'value' / str(i) / 'text.txt').read_text()
                self.assertEqual(value, f'QED+MW [QED: {row.QED:.2f}]; [MW: {row.MW:.2f}]')
            with self.assertRaises(FileExistsError):
                export(result, dest)
            invalid = result.copy()
            invalid.loc[invalid.index[0], 'augmented_smiles'] = 'invalid'
            with self.assertRaises(ValueError):
                export(invalid, Path(tmp) / 'invalid')
            self.assertFalse((Path(tmp) / 'invalid').exists())

    def test_duplicate_identities_and_input_errors(self):
        frame = pd.DataFrame({'smiles': ['CCO', 'OCC'], 'target': [1., 3.]})
        cleaned = clean_training(frame, 'target')
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.target.iloc[0], 2.)
        for value in [-.1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                augment_molecular_dataset(frame, 'target', percentage=value)
        with self.assertRaises(ValueError):
            ChemicalSpaceRepair(small_config()).fit(frame)
        with self.assertRaises(ValueError):
            copy.deepcopy(self.oracle).generate(-1)


if __name__ == '__main__':
    unittest.main()
