from __future__ import annotations

import math
import random
from math import pi

import numpy as np
import pygame

from core.settings import (
    CAR_RADIUS,
    F1_TEAMS,
    SENSOR_LENGTH,
    SPEED_MULT,
)


def _build_sensor_angles(n: int) -> list[float]:
    if n == 5:
        return [-pi / 2.5, -pi / 5, 0, pi / 5, pi / 2.5]
    # n==25: 20 evenly 0..2pi + 5 forward
    step = 2 * pi / 20
    return [i * step for i in range(20)] + [-pi / 2.5, -pi / 5, 0, pi / 5, pi / 2.5]


def _desat(c: tuple, f: float = 0.8) -> tuple:
    avg = sum(c) // 3
    return tuple(int(v * f + avg * (1 - f)) for v in c)


class Car:
    def __init__(
        self,
        track,
        brain=None,
        team_idx: int = 0,
        sensor_count: int = 5,
        start_pos=None,
        start_angle: float = 0.0,
    ):
        self.track = track

        if start_pos is not None:
            self.pos = np.array(start_pos, dtype=float)
            self.angle = float(start_angle)
        else:
            pos, angle = track.get_start_pos()
            self.pos = np.array(pos, dtype=float)
            self.angle = float(angle)

        self.speed = 0.0
        self.alive = True
        self.finished = False
        self.crashed = False

        self.score = 0.0
        self.total_progress = 0.0
        self.stuck_frames = 0
        self.lap_time = 0

        self.sensor_count = sensor_count
        self._sensor_angles = _build_sensor_angles(sensor_count)
        self.sensors = np.zeros(sensor_count, dtype=float)

        self.brain = brain
        self._override: dict | None = None

        self.max_progress = track.get_progress(self.pos[0], self.pos[1])
        self.last_progress = self.max_progress

        self.team = F1_TEAMS[team_idx % len(F1_TEAMS)]

    def update(self, other_cars: list[Car] | None = None) -> None:
        if not self.alive or self.finished:
            return

        self.lap_time += 1

        sensor_vals = []
        for a in self._sensor_angles:
            d = self.track.cast_ray(self.pos[0], self.pos[1], self.angle + a)
            sensor_vals.append(d / SENSOR_LENGTH)

        self.sensors = np.array(sensor_vals, dtype=float)

        if self._override is not None:
            decision = self._override
            self._override = None
        elif self.brain is not None:
            decision = self.brain.think(self.sensors)
        else:
            decision = {"steer": 0.0, "gas": 0.0}

        self.angle += decision["steer"] * 0.08
        self.speed = (3 + (decision["gas"] + 1) * 3) * SPEED_MULT

        self.pos[0] += math.cos(self.angle) * self.speed
        self.pos[1] += math.sin(self.angle) * self.speed

        if not self.track.is_on_track(self.pos[0], self.pos[1]):
            self.alive = False
            self.crashed = True
            return

        progress = self.track.get_progress(self.pos[0], self.pos[1], self.last_progress)
        self.last_progress = progress

        n = len(self.track.points)
        diff = (progress - self.max_progress + n) % n

        if 0 < diff < n * 0.5:
            self.max_progress = progress
            self.total_progress += diff
            self.stuck_frames = 0

            if self.total_progress >= n:
                self.finished = True
                self.score = self.total_progress + (10000 / max(1, self.lap_time))
                return
        else:
            self.stuck_frames += 1
            if self.stuck_frames > 300:
                self.alive = False

        self.score = self.total_progress

    def brain_override(self, steer: float, gas: float) -> None:
        """Bypass brain — directly set steer/gas for this tick (used by PPO phase)."""
        self._override = {"steer": steer, "gas": gas}

    def draw(self, surface, cam_x: float, cam_y: float, draw_sensors: bool = True, highlight: bool = False) -> None:
        if not self.alive and not self.finished:
            return

        main_color = _desat(self.team["main"])
        accent_color = _desat(self.team["accent"])
        mx, my, mz = main_color
        ax, ay, az = accent_color

        x = self.pos[0] - cam_x
        y = self.pos[1] - cam_y

        if draw_sensors:
            for i, a in enumerate(self._sensor_angles):
                d = self.sensors[i] * SENSOR_LENGTH
                ex = x + math.cos(self.angle + a) * d
                ey = y + math.sin(self.angle + a) * d
                pygame.draw.line(surface, (mx, my, mz), (x, y), (ex, ey), 1)
                pygame.draw.circle(surface, (mx, my, mz), (int(ex), int(ey)), 2)

        body = pygame.Surface((CAR_RADIUS * 4, CAR_RADIUS * 3), pygame.SRCALPHA)
        cx = body.get_width() // 2
        cy = body.get_height() // 2

        if highlight:
            pygame.draw.ellipse(body, (*self.team["main"], 45), (8, 8, CAR_RADIUS * 3, CAR_RADIUS * 2))

        pygame.draw.polygon(
            body,
            (mx, my, mz),
            [
                (cx + 18, cy),
                (cx + 6, cy - 8),
                (cx - 14, cy - 10),
                (cx - 22, cy - 7),
                (cx - 22, cy + 7),
                (cx - 14, cy + 10),
                (cx + 6, cy + 8),
            ],
        )
        pygame.draw.ellipse(body, (ax, ay, az), (cx - 8, cy - 6, 16, 12))
        pygame.draw.rect(body, (40, 40, 40), (cx - 18, cy - 12, 8, 4), border_radius=2)
        pygame.draw.rect(body, (40, 40, 40), (cx - 18, cy + 8, 8, 4), border_radius=2)
        pygame.draw.rect(body, (40, 40, 40), (cx + 10, cy - 10, 7, 3), border_radius=1)
        pygame.draw.rect(body, (40, 40, 40), (cx + 10, cy + 7, 7, 3), border_radius=1)

        rotated = pygame.transform.rotate(body, -math.degrees(self.angle))
        rect = rotated.get_rect(center=(int(x), int(y)))
        surface.blit(rotated, rect)
