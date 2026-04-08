from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import pygame

from core.settings import SENSOR_LENGTH, TRACK_BOUND, TRACK_SCALE
from core.tracks import TRACK_LAYOUTS

Point = Tuple[float, float]


class Track:
    def __init__(self, layout_name: str):
        layout = TRACK_LAYOUTS.get(layout_name, TRACK_LAYOUTS["Monaco"])
        self.width = layout["width"]
        self.points: List[Point] = []
        self.inner_points: List[Point] = []
        self.outer_points: List[Point] = []
        self.build_track(layout["points"])

    def build_track(self, raw_coords: Sequence[Point]) -> None:
        margin = 100
        # TRACK_SCALE=4.0 gives the same 3000×2000 world as the original;
        # lower values shrink the track, higher values enlarge it.
        scale_x = 750 * TRACK_SCALE
        scale_y = 500 * TRACK_SCALE

        raw_points = [(margin + rx * scale_x, margin + ry * scale_y) for rx, ry in raw_coords]

        interpolated: List[Point] = []
        steps_per_seg = 8
        for i in range(len(raw_points)):
            p1 = raw_points[i]
            p2 = raw_points[(i + 1) % len(raw_points)]
            for t in range(steps_per_seg):
                s = t / steps_per_seg
                interpolated.append((
                    p1[0] + (p2[0] - p1[0]) * s,
                    p1[1] + (p2[1] - p1[1]) * s,
                ))

        normals: List[Point] = []
        for i in range(len(interpolated)):
            prev_p = interpolated[(i - 1) % len(interpolated)]
            next_p = interpolated[(i + 1) % len(interpolated)]
            dx = next_p[0] - prev_p[0]
            dy = next_p[1] - prev_p[1]
            length = math.hypot(dx, dy) or 1.0
            normals.append((-dy / length, dx / length))

        self.points = list(interpolated)
        self.inner_points = []
        self.outer_points = []
        for (x, y), (nx, ny) in zip(interpolated, normals):
            self.inner_points.append((x - nx * self.width, y - ny * self.width))
            self.outer_points.append((x + nx * self.width, y + ny * self.width))

        self._build_mask()

    def _build_mask(self) -> None:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]

        pad = self.width + 10
        self.mask_min_x = int(min(xs) - pad)
        self.mask_min_y = int(min(ys) - pad)
        mask_w = int(math.ceil(max(xs) - self.mask_min_x + pad)) + 1
        mask_h = int(math.ceil(max(ys) - self.mask_min_y + pad)) + 1

        self._road_surface = pygame.Surface((mask_w, mask_h), flags=pygame.SRCALPHA)
        shifted_points = [
            (int(round(x - self.mask_min_x)), int(round(y - self.mask_min_y)))
            for x, y in self.points
        ]

        if len(shifted_points) > 2:
            pygame.draw.lines(
                self._road_surface,
                (255, 255, 255, 255),
                True,
                shifted_points,
                self.width * 2,
            )

        self._road_mask = pygame.mask.from_surface(self._road_surface)

    def get_start_pos(self) -> Tuple[Point, float]:
        p = self.points[0]
        p2 = self.points[1]
        angle = math.atan2(p2[1] - p[1], p2[0] - p[0])
        return p, angle

    def get_start_grid(self, n: int) -> list[tuple[tuple[float, float], float]]:
        """Return n staggered 2-wide F1 grid positions [(pos, angle), ...]."""
        result = []
        for i in range(n):
            p1 = self.points[i % len(self.points)]
            p2 = self.points[(i + 1) % len(self.points)]
            angle = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
            # Perpendicular offset: alternate left/right of centreline
            nx = -math.sin(angle)
            ny = math.cos(angle)
            offset = self.width / 4
            sign = 1 if i % 2 == 0 else -1
            pos = (p1[0] + sign * nx * offset, p1[1] + sign * ny * offset)
            result.append((pos, angle))
        return result

    def is_on_track(self, x: float, y: float) -> bool:
        mx = int(round(x - self.mask_min_x))
        my = int(round(y - self.mask_min_y))
        w, h = self._road_mask.get_size()
        if mx < 0 or my < 0 or mx >= w or my >= h:
            return False
        return bool(self._road_mask.get_at((mx, my)))

    def get_progress(self, x: float, y: float, last_progress: int | None = None) -> int:
        n = len(self.points)
        search_range = int(n * 0.15)
        closest_idx = last_progress or 0
        closest_dist = float("inf")

        if last_progress is not None:
            for offset in range(-search_range, search_range + 1):
                i = (last_progress + offset + n) % n
                d = math.dist((x, y), self.points[i])
                if d < closest_dist:
                    closest_idx = i
                    closest_dist = d
        else:
            for i, point in enumerate(self.points):
                d = math.dist((x, y), point)
                if d < closest_dist:
                    closest_idx = i
                    closest_dist = d
        return closest_idx

    def cast_ray(self, x: float, y: float, angle: float) -> float:
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        d = 0
        while d < SENSOR_LENGTH:
            if not self.is_on_track(x + cos_a * d, y + sin_a * d):
                return float(d)
            d += 4
        return float(SENSOR_LENGTH)

    def draw(self, surface: pygame.Surface, cam_x: float, cam_y: float) -> None:
        def scr(point: Point):
            return int(point[0] - cam_x), int(point[1] - cam_y)

        if len(self.points) > 2:
            pygame.draw.lines(surface, TRACK_BOUND, True, [scr(p) for p in self.outer_points], 2)
            pygame.draw.lines(surface, TRACK_BOUND, True, [scr(p) for p in self.inner_points], 2)
