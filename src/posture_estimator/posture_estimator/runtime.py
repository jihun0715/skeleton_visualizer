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
from .task_metrics import TaskMetrics
from .labels import TASK_SCHEMA
from .losses import MultiTaskLoss
from .model import ModelConfig, PoseEstimator
from .noise import NoiseConfig, apply_energy_label_noise, apply_window_noise
from .transforms import TARGET_TRANSFORM, randomize_imu_rotations
from .rotations import OrientationMetrics
from .trunk import TrunkMetrics, TRUNK_DEFINITION
from .imu import INPUT_LAYOUT, EULER_CONVENTION, input_columns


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
              rotation_max_degrees=20.0, rotation_seed=0, noise_config=None, noise_seed=0,
              energy_noise_std=0.0):
    training = optimizer is not None
    model.train(training)
    metrics = PoseMetrics(loader.dataset.schema["segment_names"], loader.dataset.schema["root_index"])
    orientation_metrics = OrientationMetrics(metrics.names)
    orientation_sum, orientation_count = 0.0, 0
    saw_orientation = False
    multitask = isinstance(criterion, MultiTaskLoss)
    task_metrics = TaskMetrics() if multitask else None
    trunk_metrics = TrunkMetrics()
    trunk_totals = {"height": 0.0, "velocity": 0.0}
    trunk_counts = {"height": 0, "velocity": 0}
    noise_config = noise_config if noise_config is not None else NoiseConfig()
    noisy_metrics = PoseMetrics(metrics.names, metrics.root_index) if noise_config.mocap_noise else None
    totals = {"total": 0.0, "position": 0.0, "velocity": 0.0}
    auxiliary_totals = {"balance": 0.0, "energy": 0.0}
    auxiliary_counts = {"balance": 0, "energy": 0}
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
            prediction = outputs["pose"] if isinstance(outputs, dict) else outputs
            if multitask:
                if not isinstance(outputs, dict):
                    raise ValueError("MultiTaskLoss requires pose, balance_logits and energy model outputs")
                if any(not torch.isfinite(value).all().item() for value in outputs.values()):
                    raise ValueError("Non-finite model output")
                clean_energy = batch["energy_target"]
                energy_supervision = clean_energy
                if training and energy_noise_std > 0:
                    energy_supervision = torch.from_numpy(apply_energy_label_noise(
                        clean_energy.numpy(), batch["energy_mask"].numpy(), batch["index"].numpy(),
                        std=energy_noise_std, seed=noise_seed,
                    ))
                losses = criterion(outputs, supervision, batch["balance_target"].to(device),
                                   energy_supervision.to(device), batch["energy_mask"].to(device),
                                   orientation_target=batch["orientation"].to(device),
                                   orientation_valid=batch["orientation_valid"].to(device),
                                   trunk_target=batch["trunk_motion"].to(device),
                                   trunk_valid=batch["trunk_motion_valid"].to(device))
            else:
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
                value = losses["pose"] if multitask and key == "total" else losses[key]
                totals[key] += value.detach().item() * size
            if multitask:
                for key, selected in (("balance", batch["balance_target"] >= 0), ("energy", batch["energy_mask"])):
                    labelled = int(selected.sum().item())
                    auxiliary_counts[key] += labelled
                    auxiliary_totals[key] += losses[key].detach().item() * labelled
                task_metrics.update(outputs["balance_logits"].detach().cpu().numpy(),
                                    outputs["energy"].detach().cpu().numpy(), batch["balance_target"].numpy(),
                                    clean_energy.numpy(), batch["energy_mask"].numpy())
                if "trunk_motion" in outputs:
                    trunk_metrics.update(outputs["trunk_motion"].detach().cpu().numpy(),
                                         batch["trunk_motion"].numpy(), batch["trunk_motion_valid"].numpy())
                    for key, mask in (("height", batch["trunk_motion_valid"][..., 0]),
                                      ("velocity", batch["trunk_motion_valid"][..., 1:])):
                        valid_count = int(mask.sum().item())
                        trunk_counts[key] += valid_count
                        trunk_totals[key] += losses[f"trunk_{key}"].detach().item() * valid_count
            metrics.update(prediction, target)
            if isinstance(outputs, dict) and "orientation" in outputs:
                saw_orientation = True
                orientation_metrics.update(outputs["orientation"].detach().cpu().numpy(),
                                           batch["orientation"].numpy(), batch["orientation_valid"].numpy())
                if multitask:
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
            if multitask:
                task_result = task_metrics.compute()
                if task_result["balance_accuracy"] is not None:
                    postfix["balance_acc"] = f"{task_result['balance_accuracy']:.3f}"
                if task_result["energy_mae"] is not None:
                    postfix["energy_mae"] = f"{task_result['energy_mae']:.2f}"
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
                if multitask:
                    callback_batch = {**callback_batch, "energy_loss_target": energy_supervision,
                                      "head_predictions": {
                                          "balance_logits": outputs["balance_logits"].detach().cpu().numpy(),
                                          "balance_probabilities": outputs["balance_logits"].detach().softmax(-1).cpu().numpy(),
                                          "energy": outputs["energy"].detach().cpu().numpy(),
                                      }}
                    if "trunk_motion" in outputs:
                        callback_batch = {**callback_batch,
                                          "pred_trunk_motion": outputs["trunk_motion"].detach().cpu().numpy()}
                callback(callback_batch, prediction.detach().cpu().numpy())
    result = metrics.compute()
    result.update(orientation_metrics.compute())
    result.update({f"loss_{key}": value / count for key, value in totals.items()})
    if multitask:
        if training and saw_orientation and criterion.orientation_weight and not orientation_count:
            raise ValueError("No valid mocap orientation targets in this training epoch. Check mocap_quat/mocap_orientation_valid.")
        result["loss_orientation"] = orientation_sum / orientation_count if orientation_count else None
        result["loss_pose"] = (result["loss_position"] + criterion.velocity_weight * result["loss_velocity"]
                               + criterion.orientation_weight * (result["loss_orientation"] or 0.0))
        result["loss_total"] = criterion.pose_weight * result["loss_pose"]
        for key in auxiliary_totals:
            value = auxiliary_totals[key] / auxiliary_counts[key] if auxiliary_counts[key] else None
            result[f"loss_{key}"] = value
            result["loss_total"] += getattr(criterion, f"{key}_weight") * (value or 0.0)
        result.update(task_metrics.compute())
        result.update(trunk_metrics.compute())
        if training and criterion.trunk_weight and any(not value for value in trunk_counts.values()):
            raise ValueError("Trunk training requires valid world height and body-frame velocity GT. "
                             "Check the Trunk mocap position/orientation and regenerate schema 3 NPZ files.")
        result["loss_trunk"] = 0.0
        for key in trunk_totals:
            value = trunk_totals[key] / trunk_counts[key] if trunk_counts[key] else None
            result[f"loss_trunk_{key}"] = value
            result["loss_trunk"] += value or 0.0
        result["loss_total"] += criterion.trunk_weight * result["loss_trunk"]
        result["energy_label_noise"] = {"enabled": training and energy_noise_std > 0,
                                        "std": energy_noise_std if training else 0.0,
                                        "seed": noise_seed if training and energy_noise_std > 0 else None,
                                        "clipped": False, "metrics_target": "clean energy labels"}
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
    required = {"format_version", "model_config", "model_state", "schema", "train_config", "epoch"}
    if not isinstance(checkpoint, dict) or required - checkpoint.keys():
        raise ValueError("Not a posture_estimator checkpoint")
    if checkpoint["format_version"] in (1, 2, 3):
        raise ValueError("This is an older 48/60-channel checkpoint. Local IMU inputs and the trunk head need a new training run "
                         "with resume=null and an empty output directory.")
    if checkpoint["format_version"] != 4:
        raise ValueError("Unsupported checkpoint format version")
    schema = checkpoint["schema"]
    columns = input_columns(schema.get("imu_orientation"))
    if (schema.get("input_dim") != len(columns) or checkpoint["model_config"].get("input_dim") != len(columns)
            or schema.get("input_columns") != columns.tolist() or schema.get("stored_input_dim") != 36
            or schema.get("input_layout") != INPUT_LAYOUT or schema.get("imu_euler_convention") != EULER_CONVENTION
            or schema.get("trunk_definition") != TRUNK_DEFINITION or schema.get("schema_version") != 3
            or checkpoint["train_config"].get("imu_orientation") != schema["imu_orientation"]):
        raise ValueError("Checkpoint input columns/mode or trunk target definition is inconsistent")
    if checkpoint["schema"].get("target_transform") != TARGET_TRANSFORM:
        raise ValueError(
            "Checkpoint targets are not compatible with pelvis/thigh yaw normalization. "
            "Old world-axis checkpoints cannot be resumed or evaluated as yaw-normalized models; "
            "start a new training run with resume=null and an empty output directory."
        )
    if checkpoint.get("task_schema") != TASK_SCHEMA:
        raise ValueError("Checkpoint balance class order/energy definition does not match this model")
    model = PoseEstimator(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return checkpoint, model
