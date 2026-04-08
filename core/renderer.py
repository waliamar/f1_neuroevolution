from __future__ import annotations

import pygame

from core.settings import BG, TRACK_BOUND, WINDOW_WIDTH, WINDOW_HEIGHT


class Renderer:
    def __init__(self, screen: pygame.Surface):
        self._screen = screen

    def begin_frame(self) -> None:
        self._screen.fill(BG)

    def draw_track(self, track, cam_x: float, cam_y: float) -> None:
        def scr(point):
            return int(point[0] - cam_x), int(point[1] - cam_y)

        if len(track.points) < 3:
            return

        outer_pts = [scr(p) for p in track.outer_points]
        inner_pts = [scr(p) for p in track.inner_points]

        # Glow pass — RGBA surface blitted with BLEND_RGBA_ADD
        glow_surf = pygame.Surface(self._screen.get_size(), pygame.SRCALPHA)
        pygame.draw.lines(glow_surf, (180, 220, 255, 40), True, outer_pts, 6)
        pygame.draw.lines(glow_surf, (180, 220, 255, 40), True, inner_pts, 6)
        self._screen.blit(glow_surf, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)

        # Solid white pass
        pygame.draw.lines(self._screen, TRACK_BOUND, True, outer_pts, 1)
        pygame.draw.lines(self._screen, TRACK_BOUND, True, inner_pts, 1)

    def draw_car(
        self,
        car,
        cam_x: float,
        cam_y: float,
        highlight: bool = False,
        sensors: bool = False,
    ) -> None:
        car.draw(self._screen, cam_x, cam_y, draw_sensors=sensors, highlight=highlight)

    def smooth_camera(
        self,
        target_pos,
        cam_x: float,
        cam_y: float,
    ) -> tuple[float, float]:
        new_x = cam_x + (target_pos[0] - WINDOW_WIDTH / 2 - cam_x) * 0.05
        new_y = cam_y + (target_pos[1] - WINDOW_HEIGHT / 2 - cam_y) * 0.05
        return new_x, new_y
