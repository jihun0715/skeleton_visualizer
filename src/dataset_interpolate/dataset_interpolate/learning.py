"""Train the offline nine-IMU estimator and merge its overlapping predictions."""

import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .model import NineIMUModel
from .schema import metadata, read_trial
from .windows import ACC_DIVISOR, CHANNELS, augmented, contract, features, labels, window_starts


CHECKPOINT_FORMAT = 'dataset_interpolate.9imu_pose_trunk.v1'


def _paths(paths):
    if isinstance(paths, (str, Path)):
        paths = [paths]
    result = set()
    for item in paths:
        path = Path(item).expanduser().resolve()
        matches = sorted(path.rglob('*.npz')) if path.is_dir() else [path]
        if not matches or any(not p.is_file() for p in matches):
            raise ValueError(f'No trial files at {path}')
        result.update(matches)
    return sorted(result)


def _compatible(actual, expected):
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f'Incompatible {key}: expected {value!r}, got {actual.get(key)!r}')


class _Windows(Dataset):
    def __init__(self, paths, mode, width, stride, expected, rng, augmentation,
                 orientation_weight, trunk_weight):
        self.width = width
        self.layout = expected
        self.rng = rng
        self.augmentation = augmentation
        self.trials = []
        self.starts = []
        self.bag_counts = {}
        self.subjects = set()
        for path in paths:
            data = read_trial(path)
            actual = contract(data)
            if self.layout is None:
                self.layout = actual
            _compatible(actual, self.layout)
            if self.width is None:
                self.width = round(actual['sample_rate_hz'])
            info = metadata(data)
            bag = str(info['bag_id'])
            if bag in self.bag_counts:
                raise ValueError(f'Duplicate original bag in split: {bag}')
            if info.get('subject_id'):
                self.subjects.add(str(info['subject_id']))
            x, usable = features(data, mode)
            targets, observed = labels(data, actual['segment_names'])
            if orientation_weight:
                observed &= targets['rot_ok'].all(axis=1)
            if trunk_weight:
                observed &= targets['trunk_ok'].all(axis=1)
            starts = window_starts(usable & observed, self.width, stride)
            self.trials.append({'x': x, **targets})
            self.starts.append(starts)
            self.bag_counts[bag] = len(starts)
        self.ends = np.cumsum([len(starts) for starts in self.starts])
        if not len(self):
            raise ValueError('No clean windows: need contiguous selected IMUs, original/aligned positions, '
                             'heading, and every active rotation and trunk target')

    def __len__(self):
        return int(self.ends[-1]) if self.ends.size else 0

    def __getitem__(self, index):
        trial_id = int(np.searchsorted(self.ends, index, side='right'))
        previous = int(self.ends[trial_id - 1]) if trial_id else 0
        start = self.starts[trial_id][index - previous]
        take = slice(start, start + self.width)
        row = {key: value[take] for key, value in self.trials[trial_id].items()}
        if any(self.augmentation):
            row['x'] = augmented(row['x'], self.rng, *self.augmentation)
        return row


def _epoch(model, loader, device, orientation_weight, trunk_weight, *,
           sample_rate_hz, velocity_weight, optimizer=None):
    """Training and validation metrics are weighted by valid labels across batches."""
    model.train(optimizer is not None)
    loss_keys = ('position_mse', 'rotation_mse', 'height_mse', 'velocity_mse', 'pose_velocity_mse')
    loss_weights = (1., orientation_weight, trunk_weight, trunk_weight, velocity_weight)
    keys = (*loss_keys, 'mpjpe_mm', 'rotation_deg', 'height_mae_m', 'velocity_mae_mps')
    numerators = np.zeros(len(keys))
    denominators = np.zeros(len(keys))
    with torch.set_grad_enabled(optimizer is not None):
        for row in loader:
            row = {key: value.to(device) for key, value in row.items()}
            pred = model(row['x'])
            diff = (pred['pose'] - row['pose']).index_select(2, model.nonroot)
            a, b = pred['rotation'][row['rot_ok']], row['rotation'][row['rot_ok']]
            hmask, vmask = row['trunk_ok'][..., 0], row['trunk_ok'][..., 1:]
            h = (pred['trunk'][..., 0] - row['trunk'][..., 0])[hmask]
            v = (pred['trunk'][..., 1:] - row['trunk'][..., 1:])[vmask]
            values = [diff.square(), (a - b).square(), h.square(), v.square()]
            # Difference within each window: predicted minus labelled joint velocity in m/s.
            if velocity_weight:
                values.append((diff.diff(dim=1) * sample_rate_hz).square())
            else:
                values.append(diff.new_empty((0,)))
            loss = sum(weight * value.mean() for weight, value in zip(loss_weights, values)
                       if weight and value.numel())
            if not torch.isfinite(loss).item():
                raise ValueError('Non-finite loss on a supervised window')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            with torch.no_grad():
                cosine = ((a * b).sum(dim=(-2, -1)) - 1.) * 0.5
                values += [torch.linalg.vector_norm(diff, dim=-1) * 1000.,
                           torch.rad2deg(torch.acos(cosine.clamp(-1., 1.))), h.abs(), v.abs()]
                numerators += torch.stack([x.detach().sum() for x in values]).cpu().numpy()
                denominators += [x.numel() for x in values]
    stats = {key: float(n / d) if d else None for key, n, d in zip(keys, numerators, denominators)}
    stats['loss'] = sum(weight * stats[key] for key, weight in zip(loss_keys, loss_weights)
                        if weight and stats[key] is not None)
    return stats


def _save_checkpoint(path, checkpoint, first):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            torch.save(checkpoint, tmp)
            tmp.close()
            if first:
                os.link(tmp.name, path)  # Fails if another run has claimed the same output.
            else:
                os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def train_model(train_paths, val_paths, output, *, epochs=100, batch_size=64, hidden_size=512,
                embedding_size=512, num_layers=2, mode='none', device='cpu', window_frames=None,
                train_stride=1, learning_rate=3e-4, mount_degrees=0., acc_noise=0., gyro_noise=0.,
                seed=42, dropout=0.2, orientation_weight=0.01, trunk_weight=0.01,
                weight_decay=0., velocity_weight=0.):
    """Fit from explicit trial splits. Output is a new best-checkpoint file."""
    if mode not in CHANNELS:
        raise ValueError("mode must be 'none' or 'no_yaw'")
    for key, value in dict(epochs=epochs, batch_size=batch_size, hidden_size=hidden_size,
                           embedding_size=embedding_size, num_layers=num_layers, train_stride=train_stride).items():
        if type(value) is not int or value < 1:
            raise ValueError(f'{key} must be a positive integer')
    if window_frames is not None and (type(window_frames) is not int or window_frames < 2):
        raise ValueError('window_frames must be an integer >= 2')
    if not math.isfinite(learning_rate) or learning_rate <= 0 or not 0 <= dropout < 1:
        raise ValueError('Expected learning_rate > 0 and dropout in [0,1)')
    if not 0 <= mount_degrees <= 180:
        raise ValueError('mount_degrees must be in [0,180]')
    for name, value in dict(acc_noise=acc_noise, gyro_noise=gyro_noise, weight_decay=weight_decay,
                            orientation_weight=orientation_weight, trunk_weight=trunk_weight,
                            velocity_weight=velocity_weight).items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    path = Path(output)
    if path.exists():
        raise FileExistsError(f'Choose a new checkpoint path: {path}')
    train_files, val_files = _paths(train_paths), _paths(val_paths or [])
    if set(train_files) & set(val_files):
        raise ValueError('Training and validation contain the same trial path')
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    train = _Windows(train_files, mode, window_frames, train_stride, None, rng,
                     (mount_degrees, acc_noise, gyro_noise), orientation_weight, trunk_weight)
    val = (_Windows(val_files, mode, train.width, 1, train.layout, rng,
                    (0., 0., 0.), orientation_weight, trunk_weight) if val_files else None)
    if val is not None:
        duplicate = set(train.bag_counts) & set(val.bag_counts)
        if duplicate or train.subjects & val.subjects:
            raise ValueError(f'Train/validation overlap: bags {sorted(duplicate)}, subjects {sorted(train.subjects & val.subjects)}')
    splits = {'train_bag_ids': sorted(train.bag_counts), 'val_bag_ids': sorted(val.bag_counts) if val else [],
              'train_subject_ids': sorted(train.subjects), 'val_subject_ids': sorted(val.subjects) if val else []}
    arch = dict(input_dim=9 * CHANNELS[mode], segment_count=len(train.layout['segment_names']),
                pelvis_index=train.layout['segment_names'].index('Pelvis'), embedding_size=embedding_size,
                hidden_size=hidden_size, num_layers=num_layers, dropout=dropout)
    model = NineIMUModel(**arch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=batch_size) if val else None
    history = []
    best_epoch, best_loss = 0, math.inf
    epoch_options = dict(orientation_weight=orientation_weight, trunk_weight=trunk_weight,
                         velocity_weight=velocity_weight, sample_rate_hz=train.layout['sample_rate_hz'])
    for epoch in range(1, epochs + 1):
        stats = _epoch(model, train_loader, device, optimizer=optimizer, **epoch_options)
        valid = _epoch(model, val_loader, device, **epoch_options) if val else None
        history.append({'epoch': epoch, 'train': stats, 'val': valid})
        print(json.dumps(history[-1], allow_nan=False), file=sys.stderr, flush=True)
        score = (valid or stats)['loss']
        if score < best_loss:
            _save_checkpoint(path, {
                'format': CHECKPOINT_FORMAT, 'model': model.state_dict(), 'architecture': arch,
                'layout': train.layout, 'mode': mode, 'acc_divisor': ACC_DIVISOR,
                'window_frames': train.width, 'best_epoch': epoch, 'best_loss': score, **splits,
                'selection_split': 'validation' if val else 'training',
                'rotation_supervised': [orientation_weight > 0] * arch['segment_count'],
                'trunk_supervised': [trunk_weight > 0] * 4,
            }, first=best_epoch == 0)
            best_epoch, best_loss = epoch, score
    return {'checkpoint': str(path), 'epochs': epochs, 'best_epoch': best_epoch, 'best_loss': best_loss,
            'selection_split': 'validation' if val else 'training', 'history': history,
            'train_windows': len(train), 'val_windows': len(val) if val else 0,
            'windows_by_bag': {**train.bag_counts, **(val.bag_counts if val else {})}, **splits}


def _load_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get('format') != CHECKPOINT_FORMAT:
        raise ValueError(f'Expected {CHECKPOINT_FORMAT} checkpoint')
    mode = checkpoint.get('mode')
    if mode not in CHANNELS or checkpoint.get('acc_divisor') != ACC_DIVISOR:
        raise ValueError('Unsupported checkpoint input preprocessing')
    arch, layout = checkpoint['architecture'], checkpoint['layout']
    segments = layout['segment_names']
    if (arch['input_dim'] != 9 * CHANNELS[mode] or arch['segment_count'] != len(segments)
            or arch['pelvis_index'] != segments.index('Pelvis') or checkpoint['window_frames'] < 2
            or len(checkpoint['rotation_supervised']) != len(segments) or len(checkpoint['trunk_supervised']) != 4):
        raise ValueError('Inconsistent checkpoint architecture or supervision masks')
    return checkpoint


def checkpoint_splits(path):
    checkpoint = _load_checkpoint(path)
    return {key: checkpoint[key] for key in ('train_bag_ids', 'val_bag_ids', 'train_subject_ids', 'val_subject_ids')}


def predict_trial(data, checkpoint, *, device='cpu', batch_size=64):
    """IMU-only inference at every covered timestamp, without any pose/trunk target access."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    saved = _load_checkpoint(checkpoint)
    layout = contract(data)
    _compatible(layout, saved['layout'])
    x, good = features(data, saved['mode'])
    width = saved['window_frames']
    starts = window_starts(good, width)
    n, j = len(x), len(layout['segment_names'])
    totals = {key: np.zeros(shape, dtype=np.float64) for key, shape in
              [('pose', (n, j, 3)), ('rotation', (n, j, 3, 3)), ('trunk', (n, 4))]}
    count = np.zeros(n, dtype=np.int64)
    model = NineIMUModel(**saved['architecture']).to(device)
    model.load_state_dict(saved['model'])
    model.eval()
    with torch.inference_mode():
        for first in range(0, len(starts), batch_size):
            batch = starts[first:first + batch_size]
            inputs = np.stack([x[i:i + width] for i in batch])
            result = {key: value.cpu().numpy() for key, value in
                      model(torch.from_numpy(inputs).to(device)).items()}
            if any(not np.isfinite(value).all() for value in result.values()):
                raise ValueError('Checkpoint produced a non-finite prediction on valid IMUs')
            for row, start in enumerate(batch):
                span = slice(start, start + width)
                count[span] += 1
                for key in totals:
                    totals[key][span] += result[key][row]
    covered = count > 0
    for key, values in totals.items():
        divisor = count[covered].reshape((-1,) + (1,) * (values.ndim - 1))
        values[covered] /= divisor
        values[~covered] = np.nan
    if covered.any():
        u, _, vt = np.linalg.svd(totals['rotation'][covered])
        u[..., :, -1] *= np.linalg.det(u @ vt)[..., None]
        totals['rotation'][covered] = u @ vt
    totals['rotation'][:, ~np.asarray(saved['rotation_supervised'])] = np.nan
    totals['trunk'][:, ~np.asarray(saved['trunk_supervised'])] = np.nan
    return {**{k: v.astype(np.float32) for k, v in totals.items()}, 'valid': covered, 'window_count': count}
