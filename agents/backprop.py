from __future__ import annotations

import numpy as np

from core.settings import HIDDEN_SIZE


class ImitationDataset:
    """Wrapper around a list of (sensors_np, actions_np) tuples."""

    def __init__(self, records: list[tuple[np.ndarray, np.ndarray]] | None = None):
        self.records: list[tuple[np.ndarray, np.ndarray]] = records or []

    def add(self, sensors: np.ndarray, actions: np.ndarray) -> None:
        self.records.append((sensors.copy(), actions.copy()))

    def __len__(self) -> int:
        return len(self.records)


class ImitationNet:
    """FC→tanh→FC→tanh network trained with numpy SGD to imitate recorded actions."""

    def __init__(self, sensor_count: int):
        self.sensor_count = sensor_count
        # D: Xavier initialisation — prevents tanh saturation at start
        self.w1 = np.random.normal(0.0, np.sqrt(2.0 / sensor_count), (sensor_count, HIDDEN_SIZE))
        self.w2 = np.random.normal(0.0, np.sqrt(2.0 / HIDDEN_SIZE), (HIDDEN_SIZE, 2))

    def think(self, sensors: np.ndarray) -> dict:
        hidden = np.tanh(sensors @ self.w1)
        output = np.tanh(hidden @ self.w2)
        return {"steer": float(output[0]), "gas": float(output[1])}

    def train(self, dataset: ImitationDataset, epochs: int = 1000, lr: float = 0.003,
              batch_size: int = 32) -> list[float]:
        """Mini-batch SGD + MSE over dataset. Returns loss per epoch."""
        if len(dataset) == 0:
            return []

        X = np.stack([s for s, _ in dataset.records])   # (N, sensor_count)
        Y = np.stack([a for _, a in dataset.records])   # (N, 2)
        N = len(X)

        loss_history: list[float] = []

        for _ in range(epochs):
            # B: shuffle indices each epoch for mini-batch SGD
            idx = np.random.permutation(N)
            epoch_loss = 0.0
            num_batches = 0

            for start in range(0, N, batch_size):
                b = idx[start:start + batch_size]
                Xb, Yb = X[b], Y[b]

                # forward
                h = np.tanh(Xb @ self.w1)
                out = np.tanh(h @ self.w2)

                diff = out - Yb
                epoch_loss += float(np.mean(diff ** 2))
                num_batches += 1

                # backward
                d_out = (2.0 / len(b)) * diff * (1.0 - out ** 2)
                grad_w2 = h.T @ d_out

                d_h = (d_out @ self.w2.T) * (1.0 - h ** 2)
                grad_w1 = Xb.T @ d_h

                self.w1 -= lr * grad_w1
                self.w2 -= lr * grad_w2

            loss_history.append(epoch_loss / max(1, num_batches))

        return loss_history
