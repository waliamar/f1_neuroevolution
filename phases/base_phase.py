from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.car import Car
    from core.renderer import Renderer
    from core.track import Track


class Phase(ABC):
    collision: bool = False
    sensor_count: int = 5

    @abstractmethod
    def reset(self, track: Track) -> None: ...

    @abstractmethod
    def step(self) -> dict:
        """Returns {"alive": int, "finished": int, "best_car": Car | None}"""
        ...

    @abstractmethod
    def draw(self, renderer: Renderer, screen, cam_x: float, cam_y: float) -> None: ...
