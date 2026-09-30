"""Temporal neural network rung: a small 1D-CNN on raw window sequences (Phase 7).

Input: ``(batch, steps, channels)`` sequences from
:mod:`drowsiness.models.sequences`. Architecture (``width`` = w):

    Conv1d(C, w, 5) - ReLU - MaxPool(2)
    Conv1d(w, 2w, 5) - ReLU - MaxPool(2)
    Conv1d(2w, 2w, 5) - ReLU - global average pool - Dropout - Linear(2w, 1)

Training uses class-balanced BCE, Adam, and keeps the epoch with the best
validation ROC-AUC (patience-limited) - model selection on validation only,
like the classical grid search. Everything is seeded and deterministic.

PyTorch is a training-only dependency: :func:`export_arrays` hands the
weights to the numpy runtime used on the device.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

MEASURED_CHANNEL = -1  # the last channel is a 0/1 flag: never standardized


class TemporalCNN(nn.Module):
    """The network (see the module docstring)."""

    def __init__(self, channels: int, width: int, dropout: float) -> None:
        """Build the layers."""
        super().__init__()
        self.conv1 = nn.Conv1d(channels, width, 5, padding=2)
        self.conv2 = nn.Conv1d(width, 2 * width, 5, padding=2)
        self.conv3 = nn.Conv1d(2 * width, 2 * width, 5, padding=2)
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits for ``(batch, steps, channels)`` input."""
        x = x.transpose(1, 2)
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = torch.relu(self.conv3(x)).mean(dim=2)
        return self.head(self.dropout(x)).squeeze(1)


class TemporalClassifier:
    """Trains and applies :class:`TemporalCNN` on window sequences."""

    name = "temporal_cnn"

    def __init__(
        self,
        *,
        width: int = 16,
        dropout: float = 0.2,
        epochs: int = 60,
        patience: int = 15,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 32,
        seed: int = 0,
    ) -> None:
        """Store hyperparameters; the network is built in :meth:`fit`."""
        self.hyperparams = {
            "width": width,
            "dropout": dropout,
            "epochs": epochs,
            "patience": patience,
            "lr": lr,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
        }
        self.seed = seed
        self.network: TemporalCNN | None = None
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.history: list[dict[str, float]] = []
        self.best_epoch: int | None = None

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mean) / self.std
        z[..., MEASURED_CHANNEL] = x[..., MEASURED_CHANNEL]
        return z.astype(np.float32)

    def fit(
        self,
        X_train: np.ndarray,  # noqa: N803
        y_train: np.ndarray,
        X_val: np.ndarray,  # noqa: N803
        y_val: np.ndarray,
    ) -> TemporalClassifier:
        """Train, keeping the epoch with the best validation ROC-AUC.

        Raises:
            ValueError: On mismatched shapes or a split without both classes.
        """
        y_train = np.asarray(y_train, dtype=np.float32)
        y_val = np.asarray(y_val, dtype=np.int64)
        if (
            X_train.ndim != 3
            or len(X_train) != len(y_train)
            or len(X_val) != len(y_val)
        ):
            raise ValueError("Expected (n, steps, channels) sequences matching labels")
        for name, y in (("train", y_train), ("val", y_val)):
            if len(np.unique(y)) < 2:
                raise ValueError(f"The {name} split needs both classes")

        torch.manual_seed(self.seed)
        torch.use_deterministic_algorithms(True)
        generator = torch.Generator().manual_seed(self.seed)
        flat = X_train.reshape(-1, X_train.shape[2]).astype(np.float64)
        self.mean = flat.mean(axis=0)
        self.std = flat.std(axis=0)
        self.std[self.std == 0] = 1.0

        hp = self.hyperparams
        network = TemporalCNN(X_train.shape[2], hp["width"], hp["dropout"])
        optimizer = torch.optim.Adam(
            network.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"]
        )
        positives = float(y_train.sum())
        loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor((len(y_train) - positives) / positives)
        )
        xt = torch.from_numpy(self._standardize(X_train))
        yt = torch.from_numpy(y_train)

        best_auc, best_state, since_best = -np.inf, None, 0
        self.network = network
        for epoch in range(1, hp["epochs"] + 1):
            network.train()
            order = torch.randperm(len(xt), generator=generator)
            total = 0.0
            for start in range(0, len(order), hp["batch_size"]):
                batch = order[start : start + hp["batch_size"]]
                optimizer.zero_grad()
                loss = loss_fn(network(xt[batch]), yt[batch])
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(batch)
            val_auc = float(roc_auc_score(y_val, self.predict_sequences(X_val)))
            self.history.append(
                {"epoch": epoch, "train_loss": total / len(xt), "val_roc_auc": val_auc}
            )
            if val_auc > best_auc:
                best_auc, since_best = val_auc, 0
                best_state = copy.deepcopy(network.state_dict())
                self.best_epoch = epoch
            else:
                since_best += 1
                if since_best >= hp["patience"]:
                    break
        network.load_state_dict(best_state)
        network.eval()
        return self

    def predict_sequences(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        """Drowsiness probability per sequence.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """
        if self.network is None:
            raise RuntimeError("fit() must be called first")
        self.network.eval()
        with torch.no_grad():
            logits = self.network(torch.from_numpy(self._standardize(X)))
        return torch.sigmoid(logits).numpy().astype(np.float64)

    def params(self) -> dict[str, Any]:
        """Hyperparameters and the selected epoch."""
        return {**self.hyperparams, "best_epoch": self.best_epoch}

    def export_arrays(self) -> dict[str, np.ndarray]:
        """Weights and normalization as numpy arrays for the device runtime."""
        if self.network is None:
            raise RuntimeError("fit() must be called first")
        state = {
            k: v.detach().numpy().astype(np.float64)
            for k, v in self.network.state_dict().items()
        }
        return {
            "mean": self.mean,
            "std": self.std,
            **{key.replace(".", "_"): value for key, value in state.items()},
        }
