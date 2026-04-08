from __future__ import annotations

import numpy as np

from core.car import Car
from core.collision import check_and_resolve
from core.settings import NUM_CARS
from agents.backprop import ImitationDataset, ImitationNet
from phases.base_phase import Phase

# D: sensor threshold below which we treat the car as "approaching wall"
_DAGGER_WALL_THRESHOLD = 0.2
# retrain every N generations if DAgger has collected new samples
_DAGGER_RETRAIN_EVERY = 2


class BPPhase(Phase):
    def __init__(self, imitation_log: list, collision: bool = False,
                 sensor_count: int = 5, expert_brain=None):
        if not imitation_log:
            raise ValueError("Run Phase 1 or 4 first to collect imitation data")

        self.imitation_log = imitation_log
        self.collision = collision
        self.sensor_count = sensor_count
        # D: neuro expert brain used for DAgger correction labels
        self.expert_brain = expert_brain

        self.track = None
        self.cars: list[Car] = []
        self.net: ImitationNet | None = None
        self.loss_history: list[float] = []
        self.generation: int = 0

        self._gen_timeout: int = 0
        self._timeout_limit: int = 3000

        # D: accumulated (sensor, expert_action) correction pairs
        self._dagger_records: list[tuple] = []

    def reset(self, track) -> None:
        self.track = track

        # initial train on neuro imitation data
        dataset = ImitationDataset(self.imitation_log)
        self.net = ImitationNet(self.sensor_count)
        self.loss_history = self.net.train(dataset, epochs=1000, lr=0.003, batch_size=32)

        self.generation = 0
        self._dagger_records = []
        self._spawn_cars()

    def _spawn_cars(self) -> None:
        if self.collision:
            grid = self.track.get_start_grid(NUM_CARS)
            self.cars = [
                Car(self.track, brain=self.net, team_idx=i,
                    sensor_count=self.sensor_count,
                    start_pos=grid[i][0], start_angle=grid[i][1])
                for i in range(NUM_CARS)
            ]
        else:
            start_pos, start_angle = self.track.get_start_pos()
            self.cars = [
                Car(self.track, brain=self.net, team_idx=i,
                    sensor_count=self.sensor_count,
                    start_pos=start_pos, start_angle=start_angle)
                for i in range(NUM_CARS)
            ]
        self._gen_timeout = 0

    def _collect_dagger(self) -> None:
        """D: for each car approaching a wall, ask the expert what to do instead."""
        if self.expert_brain is None:
            return
        for car in self.cars:
            if car.alive and np.min(car.sensors) < _DAGGER_WALL_THRESHOLD:
                out = self.expert_brain.think(car.sensors)
                action = np.array([out["steer"], out["gas"]])
                self._dagger_records.append((car.sensors.copy(), action))

    def _dagger_retrain(self) -> None:
        """Retrain on original data + all accumulated DAgger corrections."""
        combined = self.imitation_log + self._dagger_records
        dataset = ImitationDataset(combined)
        self.loss_history = self.net.train(dataset, epochs=300, lr=0.003, batch_size=32)

    def step(self) -> dict:
        self._gen_timeout += 1

        for car in self.cars:
            car.update()

        if self.collision:
            check_and_resolve(self.cars)

        # D: collect expert corrections for wall-approaching cars each frame
        self._collect_dagger()

        alive_cars = [c for c in self.cars if c.alive and not c.finished]
        finished_cars = [c for c in self.cars if c.finished]
        best_car = max(self.cars, key=lambda c: c.score, default=None)

        all_done = not alive_cars
        timed_out = self._gen_timeout >= self._timeout_limit

        if all_done or timed_out:
            self.generation += 1

            # D: retrain every N generations if corrections have accumulated
            if (self._dagger_records
                    and self.generation % _DAGGER_RETRAIN_EVERY == 0):
                self._dagger_retrain()

            self._spawn_cars()

        return {
            "alive": len(alive_cars),
            "finished": len(finished_cars),
            "best_car": best_car,
        }

    def draw(self, renderer, screen, cam_x: float, cam_y: float) -> None:
        best_car = max(self.cars, key=lambda c: c.score, default=None)
        for car in self.cars:
            highlight = car is best_car
            renderer.draw_car(car, cam_x, cam_y, highlight=highlight, sensors=highlight)
