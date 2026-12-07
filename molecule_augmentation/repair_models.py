"""Training-only graph contexts, calibrated teachers, and episodic probe learners."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GINConv, global_mean_pool
from torch_geometric.loader import DataLoader
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from scipy.optimize import nnls

from .repair_chemistry import PROPERTIES, features, molecular_graph, nearest_similarity


class ContextEncoder(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.input = nn.Linear(9, hidden)
        self.layers = nn.ModuleList([GINConv(nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(),
                                                          nn.Linear(hidden, hidden))) for _ in range(2)])
        self.head = nn.Linear(hidden, len(PROPERTIES) + 1)

    def forward(self, batch):
        x = self.input(batch.x / 10.)
        for layer in self.layers:
            x = torch.nn.functional.silu(layer(x, batch.edge_index))
        z = global_mean_pool(x, batch.batch)
        return self.head(z), z


class GraphContext:
    """Each episode fits its own encoder using only that episode's visible set."""
    def __init__(self, smiles, y, seed=42, epochs=10, hidden=32, task_type='regression'):
        torch.manual_seed(seed)
        self.model = ContextEncoder(hidden)
        desc = features(smiles)[:, -len(PROPERTIES):]
        targets = np.column_stack([y, desc]).astype(np.float32)
        self.target_scaler = StandardScaler().fit(targets)
        if task_type == 'classification':
            self.target_scaler.mean_[0], self.target_scaler.scale_[0] = 0., 1.
        targets = self.target_scaler.transform(targets)
        graphs = []
        for smi, target in zip(smiles, targets):
            graph = molecular_graph(smi).clone()
            graph.targets = torch.tensor(target[None], dtype=torch.float32)
            graphs.append(graph)
        loader = DataLoader(graphs, batch_size=128, shuffle=True)
        opt = torch.optim.Adam(self.model.parameters(), lr=.003)
        for _ in range(epochs):
            for batch in loader:
                pred, _ = self.model(batch)
                loss = torch.nn.functional.smooth_l1_loss(pred, batch.targets)
                if task_type == 'classification':
                    loss = (torch.nn.functional.binary_cross_entropy_with_logits(pred[:, 0], batch.targets[:, 0])
                            + torch.nn.functional.smooth_l1_loss(pred[:, 1:], batch.targets[:, 1:]))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.)
                opt.step()
        self.model.eval()
        self.z_scaler = StandardScaler().fit(self.raw(smiles))

    @torch.no_grad()
    def raw(self, smiles):
        loader = DataLoader([molecular_graph(s).clone() for s in smiles], batch_size=256)
        return torch.cat([self.model(batch)[1] for batch in loader]).numpy()

    def transform(self, smiles):
        return self.z_scaler.transform(self.raw(smiles)).astype(np.float32)


class CalibratedTeacher:
    """OOF residual calibration, never fitted on validation or test labels.

    The risk estimate is an empirical error predictor, not a conformal guarantee
    for adaptively generated or out-of-distribution molecules.
    """
    def __init__(self, smiles, y, seed=42, trees=64):
        self.smiles = list(smiles)
        self.y = np.asarray(y, dtype=float)
        self.scale = max(float(np.std(y)), 1e-6)
        self.seed, self.trees = seed, trees
        x = features(smiles)
        oof, uncertainty, similarity = np.zeros((3, len(y)))
        for k, (train, valid) in enumerate(KFold(min(3, len(y)), shuffle=True, random_state=seed).split(x)):
            model = self._new(seed + k).fit(x[train], self.y[train])
            predictions = np.asarray([tree.predict(x[valid]) for tree in model.estimators_])
            oof[valid], uncertainty[valid] = predictions.mean(0), predictions.std(0)
            similarity[valid] = nearest_similarity([smiles[i] for i in valid], [smiles[i] for i in train])
        self.residuals = np.abs(self.y - oof)
        design = np.column_stack([np.ones(len(y)), uncertainty / self.scale, 1 - similarity])
        self.risk_coefficients = nnls(design, self.residuals / self.scale)[0]
        self.threshold = max(float(np.quantile(self.residuals, .8)), self.scale * .1)
        self.model = self._new(seed + 100).fit(x, self.y)
        self.oof_predictions = oof
        self.calibration = dict(oof_mae=float(self.residuals.mean()), threshold=self.threshold,
                                risk_coefficients=self.risk_coefficients.tolist(),
                                calibration_scope='training_only_3fold_oof', guarantee='empirical_only')

    def _new(self, seed):
        return ExtraTreesRegressor(n_estimators=self.trees, min_samples_leaf=2,
                                   max_features=.8, random_state=seed, n_jobs=1)

    def predict(self, smiles):
        x = features(smiles)
        predictions = np.asarray([tree.predict(x) for tree in self.model.estimators_])
        similarity = nearest_similarity(smiles, self.smiles)
        uncertainty = predictions.std(0)
        risk = np.column_stack([np.ones(len(x)), uncertainty / self.scale, 1 - similarity]) @ self.risk_coefficients
        risk *= self.scale
        mask = (risk <= self.threshold) & (similarity >= .3)
        weight = .5 / (1 + (risk / max(self.scale * .5, 1e-6)) ** 2)
        return dict(mean=predictions.mean(0), uncertainty=uncertainty, risk=risk,
                    similarity=similarity, mask=mask, weight=weight * mask)


class CalibratedClassificationTeacher:
    """Nested training-only OOF sigmoid calibration and empirical error gating.

    Outer held-out labels never fit their own probability calibrator. The final
    calibrator uses inner OOF probabilities on all supplied training molecules.
    Risk is an empirical probability-error estimate, not an OOD guarantee.
    """
    def __init__(self, smiles, y, seed=42, trees=64):
        self.smiles, self.y = list(smiles), np.asarray(y, dtype=int)
        self.seed, self.trees, self.scale = seed, trees, 1.
        counts = np.bincount(self.y, minlength=2)
        if counts.min() < 3:
            raise ValueError('Classification teacher requires at least 3 molecules per class')
        x = features(smiles)
        oof, uncertainty, similarity = np.zeros((3, len(y)))
        cv = StratifiedKFold(min(3, int(counts.min())), shuffle=True, random_state=seed)
        for k, (train, valid) in enumerate(cv.split(x, self.y)):
            model = self._fit(x[train], self.y[train], seed + k)
            oof[valid] = model.predict_proba(x[valid])[:, 1]
            uncertainty[valid] = self._uncertainty(model, x[valid])
            similarity[valid] = nearest_similarity([smiles[i] for i in valid], [smiles[i] for i in train])
        self.residuals = np.abs(self.y - oof)
        design = np.column_stack([np.ones(len(y)), uncertainty, 1 - similarity])
        self.risk_coefficients = nnls(design, self.residuals)[0]
        self.threshold = max(float(np.quantile(self.residuals, .8)), .1)
        self.oof_predictions = oof
        self.model = self._fit(x, self.y, seed + 100)
        self.calibration = dict(oof_brier=float(np.mean((oof - self.y) ** 2)),
            oof_mae=float(self.residuals.mean()), threshold=self.threshold,
            risk_coefficients=self.risk_coefficients.tolist(),
            calibration_scope='training_only_nested_stratified_oof_sigmoid', guarantee='empirical_only')

    def _fit(self, x, y, seed):
        estimator = ExtraTreesClassifier(n_estimators=self.trees, min_samples_leaf=2,
                                        max_features=.8, random_state=seed, n_jobs=1)
        cv = StratifiedKFold(min(3, int(np.bincount(y, minlength=2).min())),
                            shuffle=True, random_state=seed)
        return CalibratedClassifierCV(estimator, method='sigmoid', cv=cv, ensemble=False).fit(x, y)

    @staticmethod
    def _uncertainty(model, x):
        calibrated = model.calibrated_classifiers_[0]
        # scikit-learn 1.2 (the supplied environment) used base_estimator.
        forest = getattr(calibrated, 'estimator', None)
        if forest is None:
            forest = calibrated.base_estimator
        return np.std([tree.predict_proba(x)[:, 1] for tree in forest.estimators_], axis=0)

    def predict(self, smiles):
        x = features(smiles)
        mean = self.model.predict_proba(x)[:, 1]
        uncertainty = self._uncertainty(self.model, x)
        similarity = nearest_similarity(smiles, self.smiles)
        risk = np.maximum(0, np.column_stack([np.ones(len(x)), uncertainty, 1 - similarity]) @ self.risk_coefficients)
        mask = (risk <= self.threshold) & (similarity >= .3)
        weight = .5 / (1 + (risk / .5) ** 2)
        return dict(mean=mean, uncertainty=uncertainty, risk=risk,
                    similarity=similarity, mask=mask, weight=weight * mask)


def supervised_errors(pred, target, task_type='regression'):
    """Elementwise main-target plus descriptor losses; probabilities stay unscaled."""
    errors = (pred - target).square()
    if task_type == 'classification':
        errors = torch.cat([torch.nn.functional.binary_cross_entropy_with_logits(
            pred[:, :1], target[:, :1], reduction='none'), errors[:, 1:]], dim=1)
    return errors


class Probe(nn.Module):
    """Cheap shared nonlinear learner used for genuine held-region gain trials."""
    def __init__(self, width, outputs=8, task_type='regression'):
        super().__init__()
        self.task_type = task_type
        self.net = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, outputs))

    def forward(self, x):
        return self.net(x)


def fit_probe(model, x, y, weights, steps=35, seed=42, batch_size=128, augmentation=None):
    rng = np.random.default_rng(seed)
    aug_rng = np.random.default_rng(seed + 127)
    opt = torch.optim.Adam(model.parameters(), lr=.005)
    model.train()
    for _ in range(steps):
        ids = rng.choice(len(x), min(len(x), batch_size), replace=False)
        pred = model(x[ids])
        loss = (supervised_errors(pred, y[ids], model.task_type) * weights[ids]).sum() / weights[ids].sum().clamp_min(1.)
        if augmentation is not None:
            ax, ay, aw = augmentation
            aids = aug_rng.choice(len(ax), min(len(ax), 32), replace=False)
            apred = model(ax[aids])
            # Keep the original minibatches identical to the no-augmentation
            # control and preserve absolute pseudo-label confidence weights.
            loss = loss + .25 * (supervised_errors(apred, ay[aids], model.task_type) * aw[aids]).sum() / len(aids)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step()
    model.eval()
    return model
