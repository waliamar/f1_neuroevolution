from __future__ import annotations

import pygame

from core.settings import (
    ACCENT, HUD_PRIMARY, HUD_SECONDARY, GOOD, BAD, BG,
)


class Dropdown:
    """Simple pygame dropdown widget."""

    _ITEM_H = 24
    _PAD = 6

    def __init__(self, rect: pygame.Rect, options: list[str], selected: int = 0):
        self.rect = rect
        self.options = options
        self._selected = selected
        self._open = False

    # ------------------------------------------------------------------
    @property
    def value(self) -> str:
        return self.options[self._selected]

    # ------------------------------------------------------------------
    def handle_event(self, event: pygame.event.Event) -> bool:
        """Return True if selected value changed."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mx, my = event.pos
            if self.rect.collidepoint(mx, my):
                self._open = not self._open
                return False
            if self._open:
                for i, item_rect in enumerate(self._item_rects()):
                    if item_rect.collidepoint(mx, my):
                        changed = i != self._selected
                        self._selected = i
                        self._open = False
                        return changed
                self._open = False
        return False

    def close(self):
        self._open = False

    # ------------------------------------------------------------------
    def _item_rects(self) -> list[pygame.Rect]:
        rects = []
        for i in range(len(self.options)):
            r = pygame.Rect(
                self.rect.x,
                self.rect.bottom + i * self._ITEM_H,
                self.rect.width,
                self._ITEM_H,
            )
            rects.append(r)
        return rects

    # ------------------------------------------------------------------
    def draw(self, screen: pygame.Surface, font: pygame.font.Font):
        # Main button
        border_color = ACCENT if self._open else HUD_SECONDARY
        pygame.draw.rect(screen, BG, self.rect)
        pygame.draw.rect(screen, border_color, self.rect, 1)

        label = font.render(self.value, True, HUD_PRIMARY)
        lx = self.rect.x + self._PAD
        ly = self.rect.y + (self.rect.height - label.get_height()) // 2
        screen.blit(label, (lx, ly))

        # Arrow indicator
        arrow = font.render("v" if not self._open else "^", True, HUD_SECONDARY)
        screen.blit(arrow, (self.rect.right - arrow.get_width() - self._PAD, ly))

        if self._open:
            for i, (item_rect, option) in enumerate(zip(self._item_rects(), self.options)):
                bg_color = (30, 30, 40) if i != self._selected else (20, 50, 70)
                pygame.draw.rect(screen, bg_color, item_rect)
                pygame.draw.rect(screen, ACCENT if i == self._selected else HUD_SECONDARY, item_rect, 1)
                text_color = HUD_PRIMARY if i == self._selected else HUD_SECONDARY
                text = font.render(option, True, text_color)
                screen.blit(text, (item_rect.x + self._PAD, item_rect.y + (self._ITEM_H - text.get_height()) // 2))


# ---------------------------------------------------------------------------

def draw_stats_panel(
    screen: pygame.Surface,
    font: pygame.font.Font,
    small_font: pygame.font.Font,
    phase: int,
    gen: int,
    alive: int,
    finished: int,
    best_lap: float,
    overtakes: int,
    speed_label: str,
    panel_rect: pygame.Rect,
):
    """Right sidebar stats panel drawn below the minimap."""
    pygame.draw.rect(screen, (8, 8, 16), panel_rect)
    pygame.draw.rect(screen, HUD_SECONDARY, panel_rect, 1)

    x = panel_rect.x + 10
    y = panel_rect.y + 8
    line_h = small_font.get_height() + 4

    def _row(label: str, value: str, color=HUD_PRIMARY):
        nonlocal y
        lbl = small_font.render(label, True, HUD_SECONDARY)
        val = small_font.render(value, True, color)
        screen.blit(lbl, (x, y))
        screen.blit(val, (panel_rect.right - val.get_width() - 10, y))
        y += line_h

    title = font.render(f"Phase {phase}", True, ACCENT)
    screen.blit(title, (x, y))
    y += font.get_height() + 6

    _row("Generation", str(gen))
    _row("Alive", str(alive), GOOD if alive > 0 else BAD)
    _row("Finished", str(finished), GOOD if finished > 0 else HUD_PRIMARY)

    lap_str = "--" if best_lap == float("inf") else f"{best_lap / 60:.2f}s"
    _row("Best Lap", lap_str, GOOD if best_lap != float("inf") else HUD_SECONDARY)
    _row("Overtakes", str(overtakes))
    _row("Speed", speed_label)


# ---------------------------------------------------------------------------

def draw_top_bar(
    screen: pygame.Surface,
    font: pygame.font.Font,
    label_font: pygame.font.Font,
    dropdowns: dict[str, "Dropdown"],
    bar_rect: pygame.Rect,
):
    """Render five labelled dropdowns in a horizontal row."""
    pygame.draw.rect(screen, (8, 8, 16), bar_rect)
    pygame.draw.line(screen, HUD_SECONDARY, bar_rect.bottomleft, bar_rect.bottomright, 1)

    label_y = bar_rect.y + 4
    dd_y = label_y + label_font.get_height() + 2

    n = len(dropdowns)
    slot_w = bar_rect.width // n
    for i, (name, dd) in enumerate(dropdowns.items()):
        slot_x = bar_rect.x + i * slot_w

        # Update dropdown rect to fit slot
        dd.rect = pygame.Rect(slot_x + 4, dd_y, slot_w - 8, bar_rect.height - label_font.get_height() - 10)

        lbl = label_font.render(name, True, HUD_SECONDARY)
        screen.blit(lbl, (slot_x + 4, label_y))
        dd.draw(screen, font)
