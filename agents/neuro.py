from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from core.settings import HIDDEN_SIZE, MUTATION_RATE, NUM_CARS

if TYPE_CHECKING:
    from core.car import Car


@dataclass
class BrainWeights:
    w1: np.ndarray
    w2: np.ndarray


class NeuralCar:
    def __init__(self, sensor_count: int = 5, weights: BrainWeights | None = None):
        self.sensor_count = sensor_count
        if weights is None:
            self.w1 = np.random.normal(0.0, 1.0, (sensor_count, HIDDEN_SIZE))
            self.w2 = np.random.normal(0.0, 1.0, (HIDDEN_SIZE, 2))
        else:
            self.w1 = weights.w1.copy()
            self.w2 = weights.w2.copy()

        self.last_hidden = np.zeros(HIDDEN_SIZE, dtype=float)
        self.last_output = np.zeros(2, dtype=float)

    def think(self, sensors: np.ndarray) -> dict[str, float]:
        hidden = np.tanh(sensors @ self.w1)
        output = np.tanh(hidden @ self.w2)
        self.last_hidden = hidden
        self.last_output = output
        return {"steer": float(output[0]), "gas": float(output[1])}

    def mutate(self) -> None:
        self.w1 += np.random.normal(0.0, 1.0, self.w1.shape) * MUTATION_RATE
        self.w2 += np.random.normal(0.0, 1.0, self.w2.shape) * MUTATION_RATE

    def get_weights(self) -> BrainWeights:
        return BrainWeights(w1=self.w1.copy(), w2=self.w2.copy())


class Population:
    def __init__(self, size: int, sensor_count: int):
        self.size = size
        self.sensor_count = sensor_count

    def evolve(self, scored_cars: list[Car]) -> list[NeuralCar]:
        """Return `size` new brains from top 20% of scored_cars, or random if empty."""
        alive = [c for c in scored_cars if hasattr(c, 'brain') and c.brain is not None]
        alive.sort(key=lambda c: c.score, reverse=True)
        top_n = max(1, int(len(alive) * 0.20))
        elites = alive[:top_n]

        new_brains: list[NeuralCar] = []
        if not elites:
            for _ in range(self.size):
                new_brains.append(NeuralCar(self.sensor_count))
        else:
            for i in range(self.size):
                parent = elites[i % len(elites)]
                child = NeuralCar(self.sensor_count, parent.brain.get_weights())
                child.mutate()
                new_brains.append(child)

        return new_brains
