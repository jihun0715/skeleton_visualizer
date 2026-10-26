"""Shared train/test execution, metrics, and portable checkpoint IO."""

import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .metrics import PoseMetrics
from .model import ModelConfig, PoseEstimator
from .noise import NoiseConfig, apply_window_noise
from .transforms import TARGET_TRANSFORM, randomize_imu_rotations


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Check NVIDIA drivers/container --gpus or set device to cpu in the config.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {device.index} is unavailable inside this container")
    elif device.type == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("MPS is unavailable")
    elif device.type != "cpu":
        raise ValueError("Supported devices: auto, cpu, cuda, cuda:N, mps")
    return device


def make_loader(dataset, *, batch_size: int, workers: int, shuffle: bool,
                device: torch.device, generator=None):
    if batch_size < 1 or workers < 0:
        raise ValueError("batch_size must be positive and num_workers nonnegative")
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        pin_memory=device.type == "cuda", persistent_workers=workers > 0,
        generator=generator, drop_last=False,
    )


def run_epoch(model, loader, criterion, device, *, optimizer=None, grad_clip=1.0,
              description="Test", callback=None, rotation_randomize=False,
              rotation_max_degrees=20.0, rotation_seed=0, noise_config=None, noise_seed=0):
    training = optimizer is not None
    model.train(training)
    metrics = PoseMetrics(loader.dataset.schema["segment_names"], loader.dataset.schema["root_index"])
    noise_config = noise_config if noise_config is not None else NoiseConfig()
    noisy_metrics = PoseMetrics(metrics.names, metrics.root_index) if noise_config.mocap_noise else None
    totals = {"total": 0.0, "position": 0.0, "velocity": 0.0}
    count = 0
    with torch.set_grad_enabled(training):
        progress = tqdm(loader, desc=description, unit="batch", dynamic_ncols=True)
        for batch in progress:
            inputs = batch["x"]
            loss_target = batch["y"]
            if rotation_randomize:
                # Seed by window index, independently of shuffle order, batch size,
                # or worker count. Training supplies a new seed for each epoch.
                augmented = np.stack([
                    randomize_imu_rotations(window, rotation_max_degrees,
                                            np.random.default_rng([rotation_seed, int(index)]))
                    for window, index in zip(inputs.numpy(), batch["index"].tolist())
                ])
                inputs = torch.from_numpy(augmented)
            if noise_config.mocap_noise or noise_config.imu_noise:
                schema = loader.dataset.schema
                features = schema["feature_config"]
                augmented = [
                    apply_window_noise(window, pose, noise_config,
                                       root_index=schema["root_index"],
                                       acc_divisor=features["feature_acc_divisor"],
                                       gravity_vector=features["gravity_vector"],
                                       seed=noise_seed, sample_index=int(index))
                    for window, pose, index in zip(inputs.numpy(), batch["y"].numpy(),
                                                   batch["index"].tolist())
                ]
                inputs = torch.from_numpy(np.stack([item[0] for item in augmented]))
                loss_target = torch.from_numpy(np.stack([item[1] for item in augmented]))
            inputs = inputs.to(device, non_blocking=True)
            target = batch["y"].to(device, non_blocking=True)
            supervision = loss_target.to(device, non_blocking=True) if noise_config.mocap_noise else target
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(inputs)
            losses = criterion(prediction, supervision)
            if not torch.isfinite(losses["total"]).item():
                raise ValueError("Non-finite loss; check input values and learning rate")
            if training:
                losses["total"].backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
                optimizer.step()
            size = inputs.shape[0]
            count += size
            for key in totals:
                totals[key] += losses[key].detach().item() * size
            metrics.update(prediction, target)
            if noisy_metrics is not None:
                noisy_metrics.update(prediction, supervision)
            progress.set_postfix(loss=f"{totals['total'] / count:.6f}",
                                 mm=f"{metrics.compute()['mpjpe_mm']:.1f}")
            if callback is not None:
                # Preserve clean GT for timestamp merging and visual comparison.
                # Expose the actual loss target separately for optional export.
                callback_batch = {**batch, "noisy_target": loss_target} if noise_config.mocap_noise else batch
                callback(callback_batch, prediction.detach().cpu().numpy())
    result = metrics.compute()
    result.update({f"loss_{key}": value / count for key, value in totals.items()})
    result["target_transform"] = loader.dataset.schema["target_transform"]
    result["rotation_augmentation"] = {
        "rotation_randomize": rotation_randomize,
        "rotation_max_degrees": rotation_max_degrees,
        "seed": rotation_seed if rotation_randomize else None,
    }
    result["noise_augmentation"] = noise_config.metadata(noise_seed)
    result["metrics_target"] = "clean GT"
    result["loss_target"] = "Gaussian-perturbed GT" if noise_config.mocap_noise else "clean GT"
    if noisy_metrics is not None:
        result["noisy_target_metrics"] = noisy_metrics.compute()
        result["noisy_target_metrics"]["target"] = "Gaussian-perturbed yaw-normalized segment origins"
    return result


def write_json(path: Path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".json-", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(path: Path, state: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="checkpoint-", suffix=".pt", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path: Path):
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    required = {"format_version", "model_config", "model_state", "schema", "train_config", "epoch"}
    if not isinstance(checkpoint, dict) or required - checkpoint.keys():
        raise ValueError("Not a posture_estimator checkpoint")
    if checkpoint["format_version"] != 1:
        raise ValueError("Unsupported checkpoint format version")
    if checkpoint["schema"].get("target_transform") != TARGET_TRANSFORM:
        raise ValueError(
            "Checkpoint targets are not compatible with pelvis/thigh yaw normalization. "
            "Old world-axis checkpoints cannot be resumed or evaluated as yaw-normalized models; "
            "start a new training run with resume=null and an empty output directory."
        )
    model = PoseEstimator(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return checkpoint, model
