from __future__ import annotations

from math import pi

import numpy as np

from core.settings import CAR_RADIUS


def check_and_resolve(cars: list) -> None:
    """Detect and resolve car-to-car collisions in place."""
    for i, a in enumerate(cars):
        for b in cars[i + 1 :]:
            if not (a.alive and b.alive):
                continue
            if _circle_overlap(a, b):
                if _is_hard_crash(a, b):
                    _eliminate_slower(a, b)
                else:
                    _elastic_impulse(a, b)


def _circle_overlap(a, b) -> bool:
    return np.linalg.norm(a.pos - b.pos) < CAR_RADIUS * 2


def _is_hard_crash(a, b) -> bool:
    rel_vel = abs(a.speed - b.speed)
    heading_diff = abs(a.angle - b.angle) % (2 * pi)
    return rel_vel > 3.0 and heading_diff > pi * 0.7


def _eliminate_slower(a, b) -> None:
    loser = a if a.speed < b.speed else b
    loser.alive = False
    loser.crashed = True


def _elastic_impulse(a, b) -> None:
    """Push overlapping cars apart and reduce both speeds by ~15%."""
    delta = a.pos - b.pos
    dist = np.linalg.norm(delta)
    if dist == 0:
        delta = np.array([1.0, 0.0])
        dist = 1.0
    overlap = CAR_RADIUS * 2 - dist
    push = delta / dist * (overlap / 2)
    a.pos += push
    b.pos -= push
    a.speed *= 0.85
    b.speed *= 0.85
