from __future__ import annotations

import pygame

from core.settings import ACCENT, TRACK_BOUND


def _world_to_map(
    pos: tuple[float, float],
    track_bounds: pygame.Rect,
    panel_rect: pygame.Rect,
) -> tuple[int, int]:
    nx = (pos[0] - track_bounds.left) / track_bounds.width
    ny = (pos[1] - track_bounds.top) / track_bounds.height
    return (
        int(panel_rect.x + nx * panel_rect.width),
        int(panel_rect.y + ny * panel_rect.height),
    )


def draw_minimap(
    screen: pygame.Surface,
    track,
    cars: list,
    best_car,
    panel_rect: pygame.Rect,
) -> None:
    all_points = track.inner_points + track.outer_points
    if not all_points:
        return

    xs = [p[0] for p in all_points]
    ys = [p[1] for p in all_points]
    track_bounds = pygame.Rect(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

    if track_bounds.width == 0 or track_bounds.height == 0:
        return

    # Draw dark background for minimap
    pygame.draw.rect(screen, (15, 15, 25), panel_rect)
    pygame.draw.rect(screen, TRACK_BOUND, panel_rect, 1)

    # Draw track outline (inner and outer boundaries)
    if len(track.inner_points) > 1:
        inner_mapped = [_world_to_map(p, track_bounds, panel_rect) for p in track.inner_points]
        pygame.draw.lines(screen, TRACK_BOUND, True, inner_mapped, 1)

    if len(track.outer_points) > 1:
        outer_mapped = [_world_to_map(p, track_bounds, panel_rect) for p in track.outer_points]
        pygame.draw.lines(screen, TRACK_BOUND, True, outer_mapped, 1)

    # Draw each car as a small dot
    for car in cars:
        if not car.alive:
            continue
        pos = _world_to_map((car.pos[0], car.pos[1]), track_bounds, panel_rect)
        color = car.team["main"]
        pygame.draw.circle(screen, color, pos, 3)

    # Draw best car with larger dot and ACCENT ring
    if best_car is not None and best_car.alive:
        pos = _world_to_map((best_car.pos[0], best_car.pos[1]), track_bounds, panel_rect)
        color = best_car.team["main"]
        pygame.draw.circle(screen, color, pos, 5)
        pygame.draw.circle(screen, ACCENT, pos, 7, 2)
