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
from .rotations import OrientationMetrics
from .trunk import TrunkMetrics, TRUNK_DEFINITION
from .imu import EULER_CONVENTION, INPUT_LAYOUT, input_columns
from .alignment import MODEL_MAX_GAP_NS
from .schema import SCHEMA
from .windows import ACC_DIVISOR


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
    orientation_metrics = OrientationMetrics(metrics.names)
    orientation_sum, orientation_count = 0.0, 0
    trunk_metrics = TrunkMetrics()
    trunk_totals = {"height": 0.0, "velocity": 0.0}
    trunk_counts = {"height": 0, "velocity": 0}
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
            outputs = model(inputs)
            prediction = outputs["pose"]
            if any(not torch.isfinite(value).all().item() for value in outputs.values()):
                raise ValueError("Non-finite model output")
            losses = criterion(outputs, supervision,
                               orientation_target=batch["orientation"].to(device),
                               orientation_valid=batch["orientation_valid"].to(device),
                               trunk_target=batch["trunk_motion"].to(device),
                               trunk_valid=batch["trunk_motion_valid"].to(device))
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
                value = losses["pose"] if key == "total" else losses[key]
                totals[key] += value.detach().item() * size
            trunk_metrics.update(outputs["trunk_motion"].detach().cpu().numpy(),
                                 batch["trunk_motion"].numpy(), batch["trunk_motion_valid"].numpy())
            for key, mask in (("height", batch["trunk_motion_valid"][..., 0]),
                              ("velocity", batch["trunk_motion_valid"][..., 1:])):
                valid_count = int(mask.sum().item())
                trunk_counts[key] += valid_count
                trunk_totals[key] += losses[f"trunk_{key}"].detach().item() * valid_count
            metrics.update(prediction, target)
            orientation_metrics.update(outputs["orientation"].detach().cpu().numpy(),
                                       batch["orientation"].numpy(), batch["orientation_valid"].numpy())
            valid_count = int(batch["orientation_valid"].sum().item())
            orientation_count += valid_count
            orientation_sum += losses["orientation"].detach().item() * valid_count
            if noisy_metrics is not None:
                noisy_metrics.update(prediction, supervision)
            postfix = {"pose_loss": f"{totals['total'] / count:.6f}",
                       "mm": f"{metrics.compute()['mpjpe_mm']:.1f}"}
            angle = orientation_metrics.compute()["orientation_error_deg"]
            if angle is not None:
                postfix["rot_deg"] = f"{angle:.1f}"
            height_error = trunk_metrics.compute()["trunk_height_m_mae"]
            if height_error is not None:
                postfix["height_m"] = f"{height_error:.3f}"
            progress.set_postfix(**postfix)
            if callback is not None:
                # Preserve clean GT for timestamp merging and visual comparison.
                # Expose the actual loss target separately for optional export.
                callback_batch = {**batch, "noisy_target": loss_target} if noise_config.mocap_noise else batch
                if isinstance(outputs, dict) and "orientation" in outputs:
                    callback_batch = {**callback_batch,
                                      "pred_orientation": outputs["orientation"].detach().cpu().numpy()}
                callback_batch = {**callback_batch,
                                  "pred_trunk_motion": outputs["trunk_motion"].detach().cpu().numpy()}
                callback(callback_batch, prediction.detach().cpu().numpy())
    result = metrics.compute()
    result.update(orientation_metrics.compute())
    result.update({f"loss_{key}": value / count for key, value in totals.items()})
    if training and criterion.orientation_weight and not orientation_count:
        raise ValueError("No valid mocap orientation targets in this training epoch. Check mocap_quat/mocap_orientation_valid.")
    result["loss_orientation"] = orientation_sum / orientation_count if orientation_count else None
    result["loss_pose"] = (result["loss_position"] + criterion.velocity_weight * result["loss_velocity"]
                           + criterion.orientation_weight * (result["loss_orientation"] or 0.0))
    result["loss_total"] = criterion.pose_weight * result["loss_pose"]
    result.update(trunk_metrics.compute())
    if training and criterion.trunk_weight and any(not value for value in trunk_counts.values()):
        raise ValueError("Trunk training requires valid world height and body-frame velocity GT. "
                         "Check the Trunk mocap position and orientation in the selected trials.")
    result["loss_trunk"] = 0.0
    for key in trunk_totals:
        value = trunk_totals[key] / trunk_counts[key] if trunk_counts[key] else None
        result[f"loss_trunk_{key}"] = value
        result["loss_trunk"] += value or 0.0
    result["loss_total"] += criterion.trunk_weight * result["loss_trunk"]
    result["target_transform"] = loader.dataset.schema["target_transform"]
    result["imu_orientation"] = loader.dataset.schema.get("imu_orientation")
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
    return decode_checkpoint(checkpoint)


def decode_checkpoint(checkpoint):
    required = {"model_config", "model_state", "schema", "train_config", "epoch", "splits"}
    if (not isinstance(checkpoint, dict) or required - checkpoint.keys()
            or checkpoint.get("format") != "dataset_interpolate.pose_trunk.v2" or checkpoint.get("format_version") != 2):
        raise ValueError("Expected a nine-IMU pose/trunk training checkpoint")
    schema = checkpoint["schema"]
    mode = schema.get("imu_orientation")
    columns = input_columns(mode).tolist()
    config = checkpoint["model_config"]
    segments = schema.get("segment_names", [])
    if (schema.get("input_dim") != len(columns) or config.get("input_dim") != len(columns)
            or schema.get("input_columns") != columns or schema.get("input_layout") != INPUT_LAYOUT
            or schema.get("imu_euler_convention") != EULER_CONVENTION or schema.get("trial_schema") != SCHEMA
            or schema.get("feature_config", {}).get("feature_acc_divisor") != ACC_DIVISOR
            or schema.get("alignment_max_gap_ms") != MODEL_MAX_GAP_NS / 1e6
            or "Pelvis" not in segments or config.get("num_segments") != len(segments)
            or schema.get("root_index") != segments.index("Pelvis") or config.get("root_index") != schema["root_index"]
            or checkpoint["train_config"].get("imu_orientation") != mode
            or schema.get("target_transform") != TARGET_TRANSFORM or schema.get("trunk_definition") != TRUNK_DEFINITION):
        raise ValueError("Incompatible checkpoint input or target definition")
    model = PoseEstimator(ModelConfig(**config))
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return checkpoint, model
