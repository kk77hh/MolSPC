"""Learn to repair missing chemical regions with discrete directional edits.

The policy learns from actual hidden-region improvement in training-only episodes.
Hidden structures/targets are used for scoring the probe, never for proposal,
teacher fitting, graph-encoder fitting, or pseudo-label assignment. The final
controller is refitted on the complete outer training fold only.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

from .repair_chemistry import (PROPERTIES, FAMILIES, canonical, features, properties,
                               propose, scaffold, nearest_similarity)
from .repair_models import CalibratedTeacher, CalibratedClassificationTeacher, GraphContext, Probe, fit_probe


@dataclass
class RepairConfig:
    seed: int = 42
    episodes: int = 8
    trials_per_episode: int = 8
    graph_epochs: int = 10
    teacher_trees: int = 64
    probe_steps: int = 60
    trial_steps: int = 15
    batch_size: int = 8
    max_sources: int = 180
    candidates_per_source: int = 10
    rounds: int = 3
    policy: str = "meta"
    oracle_property: str | None = None
    task_type: str = 'regression'

    def validate(self):
        if self.task_type not in ('regression', 'classification'):
            raise ValueError('task_type must be regression or classification')
        if self.task_type == 'classification' and self.oracle_property:
            raise ValueError('RDKit oracle properties are regression targets')
        for key in ('episodes', 'trials_per_episode', 'graph_epochs', 'teacher_trees',
                    'probe_steps', 'trial_steps', 'batch_size', 'max_sources',
                    'candidates_per_source', 'rounds'):
            if getattr(self, key) < 1:
                raise ValueError(f'{key} must be positive')
        if self.policy not in ('meta', 'uniform', 'density', 'error'):
            raise ValueError('policy must be meta, uniform, density, or error')
        if self.oracle_property is not None and self.oracle_property not in PROPERTIES:
            raise ValueError(f'oracle_property must be one of {PROPERTIES}')


def _identity_hash(smiles):
    return hashlib.sha256('\n'.join(sorted(smiles)).encode()).hexdigest()


def clean_training(frame, target, task_type='regression'):
    if 'smiles' not in frame or target not in frame:
        raise ValueError(f'Input requires smiles and {target}')
    result = pd.DataFrame({'smiles': frame.smiles.map(canonical),
                           'target': pd.to_numeric(frame[target], errors='coerce')})
    if result.smiles.isna().any() or not np.isfinite(result.target).all():
        raise ValueError('Invalid structures or target values in training data')
    if task_type == 'classification':
        if not result.target.isin([0, 1]).all():
            raise ValueError('Classification requires binary 0/1 observed labels')
        if (result.groupby('smiles').target.nunique() > 1).any():
            raise ValueError('Conflicting classification labels for the same molecular identity')
    # A molecular identity is indivisible across episodes; repeated measurements
    # are averaged and the original row count is recorded by the caller.
    return result.groupby('smiles', sort=False, as_index=False).target.mean()


def make_episode(frame, kind, seed, task_type='regression'):
    """Build a missing-region task. Only this task builder sees the full train set."""
    if task_type == 'classification':
        from sklearn.model_selection import train_test_split
        for attempt in range(100):
            if kind == 'property_band':
                visible, hidden = train_test_split(np.arange(len(frame)), test_size=.2,
                    random_state=seed + attempt, stratify=frame.target)
            else:
                visible, hidden = make_episode(frame, kind, seed + attempt)
            counts = np.bincount(frame.iloc[visible].target.to_numpy(dtype=int), minlength=2)
            if counts.min() >= 3 and frame.iloc[hidden].target.nunique() == 2:
                return np.asarray(visible), np.asarray(hidden)
        raise ValueError(f'Cannot construct a two-class {kind} episode without breaking its groups')
    rng = np.random.default_rng(seed)
    n = len(frame)
    count = max(4, min(n // 4, int(round(n * .2))))
    if kind == 'neighborhood':
        x = features(frame.smiles.tolist())[:, :512]
        center = int(rng.integers(n))
        numerator = x @ x[center]
        similarity = numerator / np.maximum(x.sum(1) + x[center].sum() - numerator, 1)
        hidden = np.argsort(-similarity, kind='stable')[:count]
    elif kind == 'property_band':
        order = np.argsort(frame.target.to_numpy(), kind='stable')
        start = int(rng.integers(n - count + 1))
        hidden = order[start:start + count]
    elif kind == 'scaffold':
        groups = {}
        for i, s in enumerate(frame.smiles):
            groups.setdefault(scaffold(s), []).append(i)
        usable = [ids for ids in groups.values() if 2 <= len(ids) <= n // 3]
        if not usable:
            return make_episode(frame, 'neighborhood', seed)
        rng.shuffle(usable)
        hidden = []
        for ids in usable:
            if len(hidden) + len(ids) <= n // 3:
                hidden.extend(ids)
            if len(hidden) >= count:
                break
        hidden = np.asarray(hidden, dtype=int)
    else:
        raise ValueError(kind)
    visible = np.setdiff1d(np.arange(n), hidden)
    return visible, np.asarray(hidden, dtype=int)


class RepairState:
    """Everything in this state is fitted on its explicitly supplied visible data."""
    def __init__(self, frame, config, seed):
        self.frame, self.config, self.seed = frame.reset_index(drop=True), config, seed
        self.smiles = self.frame.smiles.tolist()
        self.y = self.frame.target.to_numpy()
        self.index = {s: i for i, s in enumerate(self.smiles)}
        teacher = CalibratedClassificationTeacher if config.task_type == 'classification' else CalibratedTeacher
        self.teacher = teacher(self.smiles, self.y, seed, config.teacher_trees)
        self.encoder = GraphContext(self.smiles, self.y, seed, config.graph_epochs, task_type=config.task_type)
        self.z = self.encoder.transform(self.smiles)
        self.desc = features(self.smiles)[:, -7:]
        self.desc_scaler = StandardScaler().fit(self.desc)
        self.zdesc = self.desc_scaler.transform(self.desc)
        self.regions = MiniBatchKMeans(n_clusters=min(12, max(2, len(frame) // 30)),
                                      random_state=seed, n_init=3, batch_size=128).fit_predict(self.z)
        distances = cdist(self.z, self.z)
        np.fill_diagonal(distances, np.inf)
        self.neighbors = np.argsort(distances, axis=1)[:, :min(8, len(frame) - 1)]
        self.density_gap = np.take_along_axis(distances, self.neighbors, axis=1).mean(1)
        self.density_gap /= max(float(np.median(self.density_gap)), 1e-6)
        self.response = np.zeros((len(frame), 7))
        for i, neighbors in enumerate(self.neighbors):
            dx = self.zdesc[neighbors] - self.zdesc[i]
            dy = (self.y[neighbors] - self.y[i]) / self.teacher.scale
            self.response[i] = np.linalg.solve(dx.T @ dx + np.eye(7), dx.T @ dy)
        # Stable, data-independent fingerprint projection plus learned graph context.
        self.projection = np.random.default_rng(1729).normal(size=(512, 24)).astype(np.float32) / np.sqrt(512)
        raw_x = self._raw_probe_features(self.smiles)
        self.probe_scaler = StandardScaler().fit(raw_x)
        self.x = torch.tensor(self.probe_scaler.transform(raw_x), dtype=torch.float32)
        self.target_scaler = StandardScaler().fit(np.column_stack([self.y, self.desc]))
        if config.task_type == 'classification':
            self.target_scaler.mean_[0], self.target_scaler.scale_[0] = 0., 1.
        self.targets = torch.tensor(self.target_scaler.transform(np.column_stack([self.y, self.desc])), dtype=torch.float32)
        self.weights = torch.ones_like(self.targets)
        self.weights[:, 1:] *= .1
        if config.oracle_property:
            self.weights[:, 1 + PROPERTIES.index(config.oracle_property)] = 0
        torch.manual_seed(seed)
        self.probe = Probe(self.x.shape[1], task_type=config.task_type)
        fit_probe(self.probe, self.x, self.targets, self.weights, config.probe_steps, seed)

    def _raw_probe_features(self, smiles):
        fp = features(smiles)
        return np.column_stack([self.encoder.transform(smiles), fp[:, :512] @ self.projection, fp[:, -7:]])

    def probe_features(self, smiles):
        return torch.tensor(self.probe_scaler.transform(self._raw_probe_features(smiles)), dtype=torch.float32)

    def candidates(self, seed):
        records = propose(self.smiles, seed, self.config.candidates_per_source, self.config.max_sources)
        if not records:
            return pd.DataFrame(), None, None, None
        pool = pd.DataFrame(records)
        prediction = self.teacher.predict(pool.augmented_smiles.tolist())
        if self.config.oracle_property:
            pool['augmented_y'] = pool[self.config.oracle_property]
            pool['target_mask'], pool['target_weight'] = True, 1.
            pool['label_source'] = 'rdkit:' + self.config.oracle_property
        else:
            pool['augmented_y'] = prediction['mean']
            pool['target_mask'], pool['target_weight'] = prediction['mask'], prediction['weight']
            pool['label_source'] = np.where(prediction['mask'], 'calibrated_teacher', 'unlabeled_target')
        pool['teacher_mean'] = prediction['mean']
        pool['estimated_error'] = prediction['risk']
        pool['teacher_std'] = prediction['uncertainty']
        pool['train_similarity'] = prediction['similarity']
        pool['confidence'] = prediction['weight'] * 2
        pool['source_y'] = [self.y[self.index[s]] for s in pool.source_smiles]
        pool['region'] = [self.regions[self.index[s]] for s in pool.source_smiles]
        x = self.probe_features(pool.augmented_smiles.tolist())
        target = torch.tensor(self.target_scaler.transform(np.column_stack([pool.augmented_y, pool[list(PROPERTIES)]])), dtype=torch.float32)
        weights = torch.full_like(target, .1)
        weights[:, 0] = torch.tensor(pool.target_weight.to_numpy(), dtype=torch.float32)
        if self.config.oracle_property:
            weights[:, 1 + PROPERTIES.index(self.config.oracle_property)] = 0
        return pool, x, target, weights

    @torch.no_grad()
    def acquisition_features(self, pool, x, selected):
        sources = np.asarray([self.index[s] for s in pool.source_smiles])
        delta = self.desc_scaler.transform(pool[list(PROPERTIES)].to_numpy()) - self.zdesc[sources]
        local_change = (delta * self.response[sources]).sum(1)
        teacher_change = (pool.teacher_mean.to_numpy() - self.y[sources]) / self.teacher.scale
        pred = self.probe(x)[:, 0]
        if self.config.task_type == 'classification':
            pred = pred.sigmoid()
        pred = pred.numpy()
        target_mean = (pool.augmented_y.to_numpy() - self.target_scaler.mean_[0]) / self.target_scaler.scale_[0]
        coverage = 1 - nearest_similarity(pool.augmented_smiles.tolist(), selected) if selected else np.ones(len(pool))
        base = np.column_stack([
            self.teacher.residuals[sources] / self.teacher.scale,
            self.teacher.residuals[self.neighbors[sources]].mean(1) / self.teacher.scale,
            np.minimum(self.density_gap[sources], 10),
            1 - pool.train_similarity.to_numpy(),
            pool.estimated_error.to_numpy() / self.teacher.scale,
            pool.teacher_std.to_numpy() / self.teacher.scale,
            pool.target_weight.to_numpy(), pool.edit_steps.to_numpy(),
            local_change, teacher_change - local_change, np.abs(pred - target_mean), coverage,
            [float(scaffold(a) != scaffold(b)) for a, b in zip(pool.source_smiles, pool.augmented_smiles)]])
        return np.column_stack([base, np.clip(delta, -10, 10),
                                np.eye(len(FAMILIES))[pool.family.to_numpy()]]).astype(np.float32)


def batch_features(acquisition, ids, mode):
    part = acquisition[ids]
    return np.r_[part.mean(0), part.std(0), float(mode == 'auxiliary'), len(ids) / 8].astype(np.float32)


def candidate_batches(pool, available, size, seed, max_batches=48):
    rng = np.random.default_rng(seed)
    available = np.asarray(available, dtype=int)
    batches = []
    groups = pool.iloc[available].groupby(['region', 'family', 'edit_steps'], sort=True).groups
    group_values = list(groups.values())
    rng.shuffle(group_values)
    for ids in group_values[:max_batches]:
        ids = np.asarray(ids, dtype=int)
        batches.append(rng.choice(ids, min(size, len(ids)), replace=False))
    for _ in range(min(8, len(available))):
        batches.append(rng.choice(available, min(size, len(available)), replace=False))
    return batches


class ChemicalSpaceRepair:
    def __init__(self, config=None):
        self.config = config or RepairConfig()
        self.config.validate()
        self.episode_records, self.trial_records, self.membership, self.history = [], [], [], []
        self.policy_model = None

    def fit(self, frame, target='target'):
        self.original_rows = len(frame)
        if self.config.oracle_property:
            frame = frame.copy()
            k = PROPERTIES.index(self.config.oracle_property)
            frame[target] = [properties(s)[k] for s in frame.smiles]
        self.frame = clean_training(frame, target, self.config.task_type)
        if len(self.frame) < 16:
            raise ValueError('Space repair requires at least 16 unique labeled training molecules')
        policy_x, policy_y = [], []
        if self.config.policy == 'meta':
            for ep in range(self.config.episodes):
                seed = self.config.seed + 1009 * (ep + 1)
                kind = ('neighborhood', 'property_band', 'scaffold')[ep % 3]
                visible, hidden = make_episode(self.frame, kind, seed, self.config.task_type)
                train, holdout = self.frame.iloc[visible], self.frame.iloc[hidden]
                if set(train.smiles) & set(holdout.smiles):
                    raise AssertionError('Episode identity leakage')
                state = RepairState(train, self.config, seed)
                pool, cx, cy, cw = state.candidates(seed)
                if pool.empty:
                    continue
                hx = state.probe_features(holdout.smiles.tolist())
                hy = torch.tensor((holdout.target.to_numpy() - state.target_scaler.mean_[0]) /
                                  state.target_scaler.scale_[0], dtype=torch.float32)
                # A matched extra-training control separates augmentation benefit
                # from simply taking more optimization steps.
                control = copy.deepcopy(state.probe)
                fit_probe(control, state.x, state.targets, state.weights, self.config.trial_steps, seed)
                with torch.no_grad():
                    baseline = self._reward_loss(control(hx)[:, 0], hy)
                acquisition = state.acquisition_features(pool, cx, [])
                batches = candidate_batches(pool, np.arange(len(pool)), self.config.batch_size, seed)
                rng = np.random.default_rng(seed)
                chosen = rng.choice(len(batches), min(len(batches), self.config.trials_per_episode), replace=False)
                for trial, b in enumerate(chosen):
                    ids = batches[b]
                    mode = 'auxiliary' if trial % 3 == 0 and not self.config.oracle_property else 'calibrated'
                    w = cw[ids].clone()
                    if mode == 'auxiliary':
                        w[:, 0] = 0
                    probe = copy.deepcopy(state.probe)
                    fit_probe(probe, state.x, state.targets, state.weights,
                              self.config.trial_steps, seed, augmentation=(cx[ids], cy[ids], w))
                    with torch.no_grad():
                        after = self._reward_loss(probe(hx)[:, 0], hy)
                    gain = baseline - after
                    policy_x.append(batch_features(acquisition, ids, mode))
                    policy_y.append(gain)
                    self.trial_records.append(dict(episode=ep, trial=trial, mask_kind=kind,
                        supervision=mode, batch_size=len(ids),
                        control_mae=baseline if self.config.task_type == 'regression' else None,
                        augmented_mae=after if self.config.task_type == 'regression' else None,
                        normalized_gain=gain, reward_metric=('log_loss' if self.config.task_type == 'classification' else 'standardized_mae'),
                        control_loss=baseline, augmented_loss=after, target_supervised=int((w[:, 0] > 0).sum()),
                        generated_smiles='|'.join(pool.iloc[ids].augmented_smiles)))
                self.episode_records.append(dict(episode=ep, requested_mask_kind=kind, visible=len(train),
                    hidden=len(holdout), visible_hash=_identity_hash(train.smiles), hidden_hash=_identity_hash(holdout.smiles),
                    candidates=len(pool), control_loss=baseline,
                    control_mae=baseline if self.config.task_type == 'regression' else None,
                    teacher_oof_mae=state.teacher.calibration['oof_mae']))
                self.membership.extend(dict(episode=ep, smiles=s, role=role) for role, part in
                                       [('visible', train), ('hidden_evaluation_only', holdout)] for s in part.smiles)
            if len(policy_y) < 4:
                raise RuntimeError('Too few valid repair trials to learn an acquisition policy')
            self.policy_model = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=2,
                max_features=.8, random_state=self.config.seed, n_jobs=1).fit(np.asarray(policy_x), policy_y)
        self.state = RepairState(self.frame, self.config, self.config.seed)
        self.fit_smiles = set(self.frame.smiles)
        return self

    def _reward_loss(self, prediction, target):
        if self.config.task_type == 'classification':
            return float(torch.nn.functional.binary_cross_entropy_with_logits(prediction, target))
        return float((prediction - target).abs().mean())

    def generate(self, count, excluded_smiles=()):
        if count < 0:
            raise ValueError('count must be non-negative')
        if not hasattr(self, 'state'):
            raise RuntimeError('Call fit before generate')
        excluded = {canonical(s) for s in excluded_smiles} | self.fit_smiles
        records, selected = [], []
        accumulated_x, accumulated_y, accumulated_w = [], [], []
        for round_id in range(self.config.rounds):
            if len(records) >= count:
                break
            seed = self.config.seed + 7919 * (round_id + 1)
            pool, cx, cy, cw = self.state.candidates(seed)
            if pool.empty:
                continue
            available = np.flatnonzero(~pool.augmented_smiles.isin(excluded | set(selected)).to_numpy())
            round_budget = min(count - len(records), int(np.ceil(count / self.config.rounds)))
            taken = 0
            while taken < round_budget and len(available):
                acquisition = self.state.acquisition_features(pool, cx, selected)
                size = min(self.config.batch_size, round_budget - taken)
                batches = candidate_batches(pool, available, size, seed + taken)
                mode, score = 'calibrated', 0.
                if self.config.policy == 'meta':
                    modes = ['calibrated'] if self.config.oracle_property else ['calibrated', 'auxiliary']
                    choices = [(ids, m) for ids in batches for m in modes]
                    scores = self.policy_model.predict(np.asarray([batch_features(acquisition, ids, m) for ids, m in choices]))
                    # Coverage is a small tie-breaker; the main score is learned
                    # from measured held-region gains, not a hand-written error sum.
                    scores += .001 * np.asarray([acquisition[ids, 11].mean() for ids, _ in choices])
                    best = int(np.argmax(scores))
                    ids, mode = choices[best]
                    score = float(scores[best])
                elif self.config.policy == 'uniform':
                    rng = np.random.default_rng(seed + taken)
                    ids = rng.choice(available, min(size, len(available)), replace=False)
                else:
                    column = 2 if self.config.policy == 'density' else 0
                    best = int(np.argmax([acquisition[ids, column].mean() for ids in batches]))
                    ids = batches[best]
                w = cw[ids].clone()
                if mode == 'auxiliary':
                    w[:, 0] = 0
                for j, idx in enumerate(ids):
                    row = pool.iloc[idx].to_dict()
                    row.update(round=round_id, policy=self.config.policy, supervision=mode,
                               policy_score=score, target_weight=float(w[j, 0]), target_mask=bool(w[j, 0] > 0))
                    if not row['target_mask']:
                        row.update(augmented_y=np.nan, label_source='unlabeled_target')
                    records.append(row)
                    selected.append(row['augmented_smiles'])
                accumulated_x.append(cx[ids])
                accumulated_y.append(cy[ids])
                accumulated_w.append(w)
                taken += len(ids)
                available = available[~np.isin(available, ids)]
            if accumulated_x:
                fit_probe(self.state.probe, self.state.x, self.state.targets,
                          self.state.weights, self.config.trial_steps, seed,
                          augmentation=(torch.cat(accumulated_x), torch.cat(accumulated_y),
                                        torch.cat(accumulated_w)))
            self.history.append(dict(round=round_id, proposed=len(pool), selected=taken, cumulative=len(records),
                                     target_supervised=sum(r['target_mask'] for r in records)))
        columns = ['source_smiles', 'augmented_smiles', 'augmented_y', 'target_mask', 'target_weight',
                   'label_source', 'action', 'edit_steps', *PROPERTIES]
        return pd.DataFrame(records) if records else pd.DataFrame(columns=columns)

    def save(self, directory):
        import joblib
        output = Path(directory)
        output.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.episode_records).to_csv(output / 'episodes.csv', index=False)
        pd.DataFrame(self.trial_records).to_csv(output / 'trials.csv', index=False)
        pd.DataFrame(self.membership).to_csv(output / 'episode_membership.csv', index=False)
        pd.DataFrame(self.history).to_csv(output / 'rounds.csv', index=False)
        audit = dict(config=asdict(self.config), original_rows=self.original_rows, unique_training=len(self.frame),
                     training_identity_hash=_identity_hash(self.frame.smiles),
                     teacher=self.state.teacher.calibration, trials=len(self.trial_records),
                     algorithm='training-only missing-region meta-repair with discrete edit proposals',
                     generator='learned region/action/scale/batch acquisition over sanitized edits',
                     reward=('matched-extra-training hidden-region probe log-loss reduction'
                             if self.config.task_type == 'classification' else
                             'matched-extra-training hidden-region probe MAE reduction'),
                     guarantee='No claim of experimental labels or guaranteed OOD calibration')
        (output / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
        joblib.dump(self, output / 'repair.joblib', compress=3)


def main():
    from .generate_pairs import main as generate_main
    generate_main()


if __name__ == '__main__':
    main()
