"""Portable scaled dense ranker with a NumPy-only search-time forward pass."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def sigmoid(logits):
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -35, 35)))


@dataclass
class Ranker:
    mean: np.ndarray
    scale: np.ndarray
    layers: list
    calibration: np.ndarray
    quadratic: bool = False

    def design(self, x):
        values = np.clip((x - self.mean) / self.scale, -8, 8)
        return np.concatenate((values, values ** 2), axis=1) if self.quadratic else values

    def raw(self, x):
        values = self.design(x)
        for i, (matrix, offset) in enumerate(self.layers):
            values = values @ matrix + offset
            if i + 1 < len(self.layers):
                values = np.maximum(values, 0)
        return values

    def predict(self, x):
        raw = self.raw(x)
        binary = sigmoid(raw[:, :2] * self.calibration[0] + self.calibration[1])
        # Project the estimated joint probability to the feasible probability.
        joint = np.minimum(binary[:, 0], binary[:, 1])
        positive_h = np.expm1(np.clip(raw[:, 2], 0, 8)) / 60
        return binary[:, 0], joint, positive_h

    def score(self, x):
        _, joint, magnitude = self.predict(x)
        return joint * magnitude

    def save(self, path):
        payload = dict(mean=self.mean, scale=self.scale, calibration=self.calibration,
                       quadratic=self.quadratic, n_layers=len(self.layers))
        for i, (matrix, offset) in enumerate(self.layers):
            payload[f"weight{i}"] = matrix
            payload[f"bias{i}"] = offset
        with Path(path).open("xb") as handle:
            np.savez_compressed(handle, **payload)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            depth = int(data["n_layers"])
            if depth not in (1, 3):
                raise ValueError("unexpected layer count")
            model = cls(data["mean"], data["scale"],
                        [(data[f"weight{i}"], data[f"bias{i}"]) for i in range(depth)],
                        data["calibration"], bool(data["quadratic"]))
            if model.mean.ndim != 1 or model.mean.shape != model.scale.shape or np.any(model.scale <= 0):
                raise ValueError("invalid model scaling")
            raw = model.raw(np.zeros((2, len(model.mean)), dtype=np.float32))
            if raw.shape != (2, 3) or model.calibration.shape != (2, 2):
                raise ValueError("invalid output shape")
            arrays = [model.mean, model.scale, model.calibration, *(a for layer in model.layers for a in layer)]
            if any(not np.isfinite(a).all() for a in arrays):
                raise ValueError("nonfinite checkpoint")
        return model
