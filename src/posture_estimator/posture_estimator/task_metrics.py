"""Window-weighted auxiliary metrics against clean, available labels only."""

import numpy as np

from .labels import BALANCE_CLASSES


class TaskMetrics:
    def __init__(self):
        self.confusion = np.zeros((3, 3), dtype=np.int64)
        self.energy_count = 0
        self.energy_absolute_sum = 0.0
        self.energy_square_sum = 0.0

    def update(self, balance_logits, energy, balance_target, energy_target, energy_mask):
        balance_target = np.asarray(balance_target)
        selected = balance_target >= 0
        predicted = np.asarray(balance_logits).argmax(axis=-1)
        np.add.at(self.confusion, (balance_target[selected], predicted[selected]), 1)
        residual = np.asarray(energy, dtype=np.float64)[energy_mask] - np.asarray(energy_target)[energy_mask]
        self.energy_count += len(residual)
        self.energy_absolute_sum += float(np.abs(residual).sum())
        self.energy_square_sum += float(np.square(residual).sum())

    def compute(self):
        count = int(self.confusion.sum())
        support = self.confusion.sum(axis=1)
        available = support > 0
        return {
            "balance_accuracy": float(np.trace(self.confusion) / count) if count else None,
            "balance_balanced_accuracy": (float((self.confusion.diagonal()[available] / support[available]).mean())
                                           if count else None),
            "balance_windows": count,
            "balance_class_order": list(BALANCE_CLASSES),
            "balance_confusion_matrix": self.confusion.tolist(),
            "balance_confusion_axes": "rows=GT, columns=prediction",
            "energy_mae": self.energy_absolute_sum / self.energy_count if self.energy_count else None,
            "energy_rmse": float(np.sqrt(self.energy_square_sum / self.energy_count)) if self.energy_count else None,
            "energy_windows": self.energy_count,
            "energy_units": "points on the 0–100 label scale",
            "auxiliary_aggregation": "one prediction per NPZ window; overlapping windows counted separately",
        }
