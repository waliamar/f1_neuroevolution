from __future__ import annotations

import numpy as np

from core.car import Car
from core.collision import check_and_resolve
from core.settings import (
    NUM_CARS,
    PPO_UPDATE_STEPS,
    REWARD_LAP,
    REWARD_CRASH_WALL,
    REWARD_CRASH_CAR,
)
from agents.ppo import PPOAgent, RolloutBuffer
from phases.base_phase import Phase

# D: wall-clearance bonus per frame — rewards staying near track centre.
# Scales with min sensor (0=wall, 1=far). Coefficient chosen so the dense
# signal is meaningful but doesn't swamp the sparse progress reward.
_WALL_CLEARANCE_COEF = 0.05


class PPOPhase(Phase):
    def __init__(self, collision: bool = False, sensor_count: int = 5):
        self.collision = collision
        self.sensor_count = sensor_count

        self.track = None
        self.cars: list[Car] = []
        self.agent: PPOAgent | None = None
        self.buffer: RolloutBuffer = RolloutBuffer()
        self.generation: int = 0
        self._total_steps: int = 0
        self.reward_history: list[float] = []   # mean reward per PPO update
        self.loss_history: list[float] = []     # value loss per PPO update

    def reset(self, track) -> None:
        self.track = track
        self.agent = PPOAgent(self.sensor_count)
        self.buffer = RolloutBuffer()
        self._total_steps = 0
        self.generation = 0
        self._spawn_cars()

    def _spawn_cars(self) -> None:
        if self.collision:
            grid = self.track.get_start_grid(NUM_CARS)
            self.cars = [
                Car(self.track, brain=None, team_idx=i,
                    sensor_count=self.sensor_count,
                    start_pos=grid[i][0], start_angle=grid[i][1])
                for i in range(NUM_CARS)
            ]
        else:
            start_pos, start_angle = self.track.get_start_pos()
            self.cars = [
                Car(self.track, brain=None, team_idx=i,
                    sensor_count=self.sensor_count,
                    start_pos=start_pos, start_angle=start_angle)
                for i in range(NUM_CARS)
            ]

    def step(self) -> dict:
        alive_cars = [c for c in self.cars if c.alive and not c.finished]

        if not alive_cars:
            self.generation += 1
            self._spawn_cars()
            return {
                "alive": 0,
                "finished": len([c for c in self.cars if c.finished]),
                "best_car": None,
            }

        # 1. Collect states (sensors from previous tick)
        states = np.stack([c.sensors for c in alive_cars])

        # 2. Get actions + log_probs + values from agent
        actions, log_probs = self.agent.act(states)
        values = self.agent.get_values(states)

        # 3. Save progress before update for reward computation
        prev_progress = np.array([c.total_progress for c in alive_cars])

        # 4. Apply actions to cars
        for i, car in enumerate(alive_cars):
            car.brain_override(float(actions[i, 0]), float(actions[i, 1]))

        # 5. Step physics for all cars
        for car in self.cars:
            car.update()

        # 6. Collision resolution
        if self.collision:
            check_and_resolve(self.cars)

        # 7. Compute per-car rewards
        rewards = np.zeros(len(alive_cars), dtype=np.float32)
        dones   = np.zeros(len(alive_cars), dtype=np.float32)

        for i, car in enumerate(alive_cars):
            progress_delta = car.total_progress - prev_progress[i]
            rewards[i] += max(0.0, progress_delta)

            # D: dense wall-clearance bonus every frame
            rewards[i] += float(np.min(car.sensors)) * _WALL_CLEARANCE_COEF

            if car.finished:
                rewards[i] += REWARD_LAP
                dones[i] = 1.0
            elif not car.alive:
                rewards[i] += REWARD_CRASH_WALL
                dones[i] = 1.0

        # 8. Push to rollout buffer
        self.buffer.push(states, actions, log_probs, rewards, dones, values)
        self._total_steps += len(alive_cars)

        # 9. PPO update every PPO_UPDATE_STEPS total steps
        if self._total_steps >= PPO_UPDATE_STEPS and len(self.buffer) > 0:
            # A: bootstrap value from current alive cars for GAE tail
            if alive_cars:
                alive_states = np.stack([c.sensors for c in alive_cars
                                         if c.alive and not c.finished])
                last_value = float(
                    self.agent.get_values(alive_states).mean()
                ) if len(alive_states) > 0 else 0.0
            else:
                last_value = 0.0

            policy_loss, value_loss = self.agent.update(self.buffer, last_value)
            self.reward_history.append(float(np.mean(rewards)))
            self.loss_history.append(value_loss)
            self._total_steps = 0

        alive_after   = [c for c in self.cars if c.alive and not c.finished]
        finished_after = [c for c in self.cars if c.finished]
        best_car = max(self.cars, key=lambda c: c.score, default=None)

        return {
            "alive":    len(alive_after),
            "finished": len(finished_after),
            "best_car": best_car,
        }

    def draw(self, renderer, screen, cam_x: float, cam_y: float) -> None:
        best_car = max(self.cars, key=lambda c: c.score, default=None)
        for car in self.cars:
            highlight = car is best_car
            renderer.draw_car(car, cam_x, cam_y, highlight=highlight, sensors=highlight)
