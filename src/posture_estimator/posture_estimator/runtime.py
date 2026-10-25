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
              description="Test", callback=None):
    training = optimizer is not None
    model.train(training)
    metrics = PoseMetrics(loader.dataset.schema["segment_names"], loader.dataset.schema["root_index"])
    totals = {"total": 0.0, "position": 0.0, "velocity": 0.0}
    count = 0
    with torch.set_grad_enabled(training):
        progress = tqdm(loader, desc=description, unit="batch", dynamic_ncols=True)
        for batch in progress:
            inputs = batch["x"].to(device, non_blocking=True)
            target = batch["y"].to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(inputs)
            losses = criterion(prediction, target)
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
            progress.set_postfix(loss=f"{totals['total'] / count:.6f}",
                                 mm=f"{metrics.compute()['mpjpe_mm']:.1f}")
            if callback is not None:
                callback(batch, prediction.detach().cpu().numpy())
    result = metrics.compute()
    result.update({f"loss_{key}": value / count for key, value in totals.items()})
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
    model = PoseEstimator(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return checkpoint, model
