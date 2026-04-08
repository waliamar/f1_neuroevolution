from __future__ import annotations

from core.car import Car
from core.collision import check_and_resolve
from core.settings import NUM_CARS
from agents.neuro import Population
from phases.base_phase import Phase


class NeuroPhase(Phase):
    def __init__(self, collision: bool = False, sensor_count: int = 5):
        self.collision = collision
        self.sensor_count = sensor_count

        self.track = None
        self.cars: list[Car] = []
        self.population: Population | None = None
        self.generation: int = 0
        self.imitation_log: list[tuple] = []  # (sensors_np, actions_np) for best car

        self._gen_timeout: int = 0
        self._timeout_limit: int = 3000

        # B: track where each generation's data starts so pre-crash frames can be trimmed
        self._gen_log_start: int = 0
        # D: best brain ever seen (by score), exposed for DAgger in BPPhase
        self._best_brain = None
        self._best_brain_score: float = 0.0

    def reset(self, track) -> None:
        self.track = track
        self.population = Population(NUM_CARS, self.sensor_count)
        self._spawn_cars([])
        self.generation = 0
        self.imitation_log = []
        self._gen_log_start = 0
        self._best_brain = None
        self._best_brain_score = 0.0

    def _spawn_cars(self, brains: list) -> None:
        if not brains:
            brains = [None] * NUM_CARS
            self.population = Population(NUM_CARS, self.sensor_count)
            brains = self.population.evolve([])

        if self.collision:
            grid = self.track.get_start_grid(NUM_CARS)
            self.cars = [
                Car(self.track, brain=brain, team_idx=i,
                    sensor_count=self.sensor_count,
                    start_pos=grid[i][0], start_angle=grid[i][1])
                for i, brain in enumerate(brains)
            ]
        else:
            start_pos, start_angle = self.track.get_start_pos()
            self.cars = [
                Car(self.track, brain=brain, team_idx=i,
                    sensor_count=self.sensor_count,
                    start_pos=start_pos, start_angle=start_angle)
                for i, brain in enumerate(brains)
            ]

        self._gen_timeout = 0

    def step(self) -> dict:
        self._gen_timeout += 1

        for car in self.cars:
            car.update()

        if self.collision:
            check_and_resolve(self.cars)

        alive_cars = [c for c in self.cars if c.alive and not c.finished]
        finished_cars = [c for c in self.cars if c.finished]

        best_car = max(self.cars, key=lambda c: c.score, default=None)

        # A: only collect imitation data once the best car has passed the first corner
        # (total_progress > 30 filters out pre-crash straight-line noise from early gens)
        if (best_car is not None and best_car.alive
                and best_car.brain is not None
                and best_car.total_progress > 30):
            import numpy as np
            sensors = best_car.sensors.copy()
            last_out = best_car.brain.last_output
            actions = last_out.copy() if last_out is not None else np.zeros(2)
            self.imitation_log.append((sensors, actions))

        all_done = not alive_cars
        timed_out = self._gen_timeout >= self._timeout_limit

        if all_done or timed_out:
            # B: crash ending — strip last 30 frames (pre-crash noise)
            if all_done:
                trim = min(30, len(self.imitation_log) - self._gen_log_start)
                if trim > 0:
                    del self.imitation_log[-trim:]

            # D: keep a reference to the best-scoring brain ever seen
            if best_car is not None and best_car.brain is not None:
                if best_car.score > self._best_brain_score:
                    self._best_brain_score = best_car.score
                    self._best_brain = best_car.brain

            self._gen_log_start = len(self.imitation_log)
            self.generation += 1
            new_brains = self.population.evolve(self.cars)
            self._spawn_cars(new_brains)

        return {
            "alive": len(alive_cars),
            "finished": len(finished_cars),
            "best_car": best_car,
        }

    @property
    def best_brain(self):
        return self._best_brain

    def draw(self, renderer, screen, cam_x: float, cam_y: float) -> None:
        best_car = max(self.cars, key=lambda c: c.score, default=None)
        for car in self.cars:
            highlight = car is best_car
            renderer.draw_car(car, cam_x, cam_y, highlight=highlight, sensors=highlight)
