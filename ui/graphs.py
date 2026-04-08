from __future__ import annotations

import pygame

from core.settings import (
    ACCENT, CURVE_LOSS, CURVE_REWARD,
    HUD_PRIMARY, HUD_SECONDARY, GOOD, BAD,
)

_AXIS_COLOR = (80, 100, 130)
_PANEL_BG   = (15, 15, 25)


def _draw_panel(screen: pygame.Surface, rect: pygame.Rect) -> None:
    panel = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
    panel.fill((*_PANEL_BG, 210))
    screen.blit(panel, rect.topleft)
    pygame.draw.rect(screen, (*_AXIS_COLOR, 120), rect, 1, border_radius=6)


def _plot_area(rect: pygame.Rect):
    """Return (plot_x, plot_y, plot_w, plot_h) inside rect with fixed margins."""
    return rect.x + 42, rect.y + 36, rect.width - 56, rect.height - 58


def _draw_axes(screen: pygame.Surface, px, py, pw, ph) -> None:
    pygame.draw.line(screen, _AXIS_COLOR, (px, py), (px, py + ph), 1)
    pygame.draw.line(screen, _AXIS_COLOR, (px, py + ph), (px + pw, py + ph), 1)


def _polyline(screen: pygame.Surface, color, points, width=2) -> None:
    if len(points) < 2:
        return
    pygame.draw.lines(screen, color, False, points, width)
    for p in points:
        pygame.draw.circle(screen, color, p, 3)


def _map_series(data: list[float], px, py, pw, ph):
    """Map a list of floats to screen coordinates within the plot area."""
    if len(data) < 2:
        return []
    lo, hi = min(data), max(data)
    span = max(hi - lo, 1e-6)
    pts = []
    for i, v in enumerate(data):
        x = px + int(i / (len(data) - 1) * pw)
        y = py + ph - int((v - lo) / span * ph)
        pts.append((x, y))
    return pts


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def draw_progress_graph(
    screen: pygame.Surface,
    font,
    tiny_font,
    lap_history: list[dict],
    rect: pygame.Rect,
) -> None:
    """
    Dual-axis graph: avg_progress (white) + best_lap (ACCENT).
    lap_history entries: {"gen": int, "avgProgress": float, "bestLap": float|None}
    Ported from old ui.py draw_lap_graph.
    """
    _draw_panel(screen, rect)

    title = font.render("Progress / Lap Time", True, HUD_PRIMARY)
    screen.blit(title, (rect.x + 16, rect.y + 12))

    if len(lap_history) < 2:
        msg = tiny_font.render("Waiting for data...", True, HUD_SECONDARY)
        screen.blit(msg, (rect.x + rect.width // 2 - 40, rect.y + rect.height // 2))
        return

    px, py, pw, ph = _plot_area(rect)
    _draw_axes(screen, px, py, pw, ph)

    lap_entries = [e for e in lap_history if e.get("bestLap") is not None]

    if lap_entries:
        # best_lap curve (ACCENT)
        min_lap = min(e["bestLap"] for e in lap_entries)
        max_lap = max(e["bestLap"] for e in lap_entries)
        lo = min_lap * 0.95
        hi = max(max_lap * 1.05 - lo, 1)

        pts = []
        for i, entry in enumerate(lap_history):
            if entry.get("bestLap") is None:
                continue
            x = px + int(i / max(1, len(lap_history) - 1) * pw)
            y = py + ph - int((entry["bestLap"] - lo) / hi * ph)
            pts.append((x, y))
        _polyline(screen, ACCENT, pts)

        best_label = tiny_font.render(f"Best: {min_lap / 60:.1f}s", True, ACCENT)
        screen.blit(best_label, (px + 6, py + 4))

        top_lbl = tiny_font.render(f"{max_lap * 1.05 / 60:.1f}s", True, HUD_SECONDARY)
        bot_lbl = tiny_font.render(f"{min_lap * 0.95 / 60:.1f}s", True, HUD_SECONDARY)
        screen.blit(top_lbl, (rect.x + 4, py - 5))
        screen.blit(bot_lbl, (rect.x + 4, py + ph - 7))
    else:
        # avg_progress curve (white)
        max_prog = max((e["avgProgress"] for e in lap_history), default=1)
        max_prog = max(max_prog, 1)
        pts = []
        for i, entry in enumerate(lap_history):
            x = px + int(i / max(1, len(lap_history) - 1) * pw)
            y = py + ph - int(entry["avgProgress"] / max_prog * ph)
            pts.append((x, y))
        _polyline(screen, HUD_PRIMARY, pts)

        lbl = tiny_font.render("Avg Progress", True, HUD_PRIMARY)
        screen.blit(lbl, (px + 6, py + 4))

    if lap_history:
        left  = tiny_font.render(f"G{lap_history[0]['gen']}",  True, HUD_SECONDARY)
        right = tiny_font.render(f"G{lap_history[-1]['gen']}", True, HUD_SECONDARY)
        screen.blit(left,  (px - 4,          py + ph + 4))
        screen.blit(right, (px + pw - 18,    py + ph + 4))


def draw_reward_graph(
    screen: pygame.Surface,
    font,
    tiny_font,
    reward_history: list[float],
    rect: pygame.Rect,
) -> None:
    """Mean reward per PPO update, drawn in CURVE_REWARD (cyan)."""
    _draw_panel(screen, rect)

    title = font.render("PPO Mean Reward", True, HUD_PRIMARY)
    screen.blit(title, (rect.x + 16, rect.y + 12))

    if len(reward_history) < 2:
        msg = tiny_font.render("Waiting for data...", True, HUD_SECONDARY)
        screen.blit(msg, (rect.x + rect.width // 2 - 40, rect.y + rect.height // 2))
        return

    px, py, pw, ph = _plot_area(rect)
    _draw_axes(screen, px, py, pw, ph)

    pts = _map_series(reward_history, px, py, pw, ph)
    _polyline(screen, CURVE_REWARD, pts)

    lo, hi = min(reward_history), max(reward_history)
    top_lbl = tiny_font.render(f"{hi:.1f}", True, HUD_SECONDARY)
    bot_lbl = tiny_font.render(f"{lo:.1f}", True, HUD_SECONDARY)
    screen.blit(top_lbl, (rect.x + 4, py - 5))
    screen.blit(bot_lbl, (rect.x + 4, py + ph - 7))

    upd_lbl = tiny_font.render(f"Updates: {len(reward_history)}", True, CURVE_REWARD)
    screen.blit(upd_lbl, (px + 6, py + 4))


def draw_loss_graph(
    screen: pygame.Surface,
    font,
    tiny_font,
    loss_history: list[float],
    rect: pygame.Rect,
) -> None:
    """Training loss (backprop epoch loss or PPO value loss) in CURVE_LOSS (red)."""
    _draw_panel(screen, rect)

    title = font.render("Training Loss", True, HUD_PRIMARY)
    screen.blit(title, (rect.x + 16, rect.y + 12))

    if len(loss_history) < 2:
        msg = tiny_font.render("Waiting for data...", True, HUD_SECONDARY)
        screen.blit(msg, (rect.x + rect.width // 2 - 40, rect.y + rect.height // 2))
        return

    px, py, pw, ph = _plot_area(rect)
    _draw_axes(screen, px, py, pw, ph)

    pts = _map_series(loss_history, px, py, pw, ph)
    _polyline(screen, CURVE_LOSS, pts)

    lo, hi = min(loss_history), max(loss_history)
    top_lbl = tiny_font.render(f"{hi:.3f}", True, HUD_SECONDARY)
    bot_lbl = tiny_font.render(f"{lo:.3f}", True, HUD_SECONDARY)
    screen.blit(top_lbl, (rect.x + 4, py - 5))
    screen.blit(bot_lbl, (rect.x + 4, py + ph - 7))

    ep_lbl = tiny_font.render(f"Epochs: {len(loss_history)}", True, CURVE_LOSS)
    screen.blit(ep_lbl, (px + 6, py + 4))


def draw_neural_net(
    screen: pygame.Surface,
    font,
    tiny_font,
    brain,
    sensors,
    rect: pygame.Rect,
) -> None:
    """
    Visualise a 2-layer neural network (brain.w1, brain.w2, brain.last_hidden,
    brain.last_output). Ported verbatim from old ui.py, now accepts a pygame.Rect.
    """
    bx, by, bw, bh = rect.x, rect.y, rect.width, rect.height
    _draw_panel(screen, rect)

    title = font.render("Neural Network", True, HUD_PRIMARY)
    screen.blit(title, (bx + 18, by + 12))

    pad_x = 34
    pad_y = 42
    input_x  = bx + pad_x
    hidden_x = bx + bw // 2
    output_x = bx + bw - pad_x

    input_labels  = ["L2", "L1", "C", "R1", "R2"]
    output_labels = ["Steer", "Gas"]

    input_nodes = []
    for i in range(5):
        y = by + pad_y + int(i * ((bh - 85) / 4))
        input_nodes.append((input_x, y))

    hidden_nodes = []
    n_hidden = len(brain.last_hidden)
    for i in range(n_hidden):
        if n_hidden == 1:
            y = by + bh // 2
        else:
            y = by + pad_y + 10 + int(i * ((bh - 105) / (n_hidden - 1)))
        hidden_nodes.append((hidden_x, y))

    output_nodes = []
    for i in range(2):
        y = by + pad_y + 35 + int(i * ((bh - 145) / 1))
        output_nodes.append((output_x, y))

    # weights: input → hidden
    for i, (ix, iy) in enumerate(input_nodes):
        for j, (hx, hy) in enumerate(hidden_nodes):
            w = float(brain.w1[i, j])
            color = GOOD if w >= 0 else BAD
            width = max(1, min(3, int(abs(w) * 1.5)))
            pygame.draw.line(screen, color, (ix, iy), (hx, hy), width)

    # weights: hidden → output
    for i, (hx, hy) in enumerate(hidden_nodes):
        for j, (ox, oy) in enumerate(output_nodes):
            w = float(brain.w2[i, j])
            color = GOOD if w >= 0 else BAD
            width = max(1, min(3, int(abs(w) * 1.5)))
            pygame.draw.line(screen, color, (hx, hy), (ox, oy), width)

    # input nodes
    for i, (x, y) in enumerate(input_nodes):
        val = float(sensors[i]) if sensors is not None else 0.0
        brightness = max(60, min(255, int(80 + val * 175)))
        pygame.draw.circle(screen, (brightness, brightness, 60), (x, y), 7)
        label = tiny_font.render(input_labels[i], True, HUD_SECONDARY)
        screen.blit(label, (x - 22, y - 7))

    # hidden nodes
    for i, (x, y) in enumerate(hidden_nodes):
        val = float(brain.last_hidden[i])
        color = (80 + int(min(175, val * 175)), 255, 140) if val >= 0 \
            else (255, 80 + int(min(175, -val * 175)), 80)
        pygame.draw.circle(screen, color, (x, y), 7)

    # output nodes
    for i, (x, y) in enumerate(output_nodes):
        val = float(brain.last_output[i])
        color = (80 + int(min(175, val * 175)), 255, 140) if val >= 0 \
            else (255, 80 + int(min(175, -val * 175)), 80)
        pygame.draw.circle(screen, color, (x, y), 8)

        label = tiny_font.render(output_labels[i], True, HUD_SECONDARY)
        screen.blit(label, (x + 12, y - 6))

        value_label = tiny_font.render(f"{val:+.2f}", True, HUD_PRIMARY)
        screen.blit(value_label, (x - 12, y + 14))
