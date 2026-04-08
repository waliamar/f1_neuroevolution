from __future__ import annotations

import sys
from statistics import mean

import pygame

import core.settings as S
import core.track as _track_mod
from core.track import Track
from core.renderer import Renderer
from core.logger import Logger
from phases.neuro_phase import NeuroPhase
from phases.bp_phase import BPPhase
from phases.ppo_phase import PPOPhase
from ui.hud import Dropdown, draw_stats_panel, draw_top_bar
from ui.minimap import draw_minimap
from ui.graphs import (
    draw_progress_graph,
    draw_reward_graph,
    draw_loss_graph,
    draw_neural_net,
)


PHASE_LABELS = ["1-Neuro", "2-BackProp", "3-PPO", "4-Neuro+C", "5-BP+C", "6-PPO+C"]
TRACK_NAMES  = ["Monaco", "Suzuka"]
SCALE_OPTIONS = ["1x", "2x", "4x", "8x"]
SPEED_OPTIONS = ["1x", "5x", "20x"]
SENSOR_OPTIONS = ["5-Forward", "25-360°"]

SCALE_MAP = {"1x": 1.0, "2x": 2.0, "4x": 4.0, "8x": 8.0}
SPEED_MAP  = {"1x": 1,  "5x": 5,  "20x": 20}

TOP_BAR_H    = 54
RIGHT_PANEL_W = 260
MINIMAP_H    = 200
STATS_H      = 200
BOTTOM_BAR_H = 220


class Simulator:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("F1 Research Simulator")
        self.screen = pygame.display.set_mode((S.WINDOW_WIDTH, S.WINDOW_HEIGHT))
        self.clock  = pygame.time.Clock()

        self.font       = pygame.font.SysFont("arial", 20, bold=True)
        self.small_font = pygame.font.SysFont("arial", 17)
        self.tiny_font  = pygame.font.SysFont("arial", 13)

        self.renderer = Renderer(self.screen)

        # --- Dropdowns (rects are updated by draw_top_bar each frame) ---
        _ph = pygame.Rect(0, 0, 100, 30)
        self.dropdowns: dict[str, Dropdown] = {
            "Phase":   Dropdown(_ph, PHASE_LABELS,  selected=0),
            "Track":   Dropdown(_ph, TRACK_NAMES,   selected=0),
            "Scale":   Dropdown(_ph, SCALE_OPTIONS, selected=2),  # default 4x
            "Speed":   Dropdown(_ph, SPEED_OPTIONS, selected=0),
            "Sensors": Dropdown(_ph, SENSOR_OPTIONS, selected=0),
        }

        self.sim_steps  = 1
        self.cam_x      = 0.0
        self.cam_y      = 0.0

        # Warning overlay
        self._warn_msg   = ""
        self._warn_timer = 0

        # Phase-advance notification
        self._advance_msg   = ""
        self._advance_shown = False   # reset per phase switch

        # Lap/generation tracking for graphs
        self._last_gen    = -1
        self._lap_history: list[dict] = []
        self._best_lap    = float("inf")
        self._overtakes   = 0

        # --- Build phases (BP phases start as None, created lazily) ---
        self.neuro1 = NeuroPhase(collision=False, sensor_count=S.NUM_SENSORS_BASIC)
        self.neuro4 = NeuroPhase(collision=True,  sensor_count=S.NUM_SENSORS_FULL)
        self.ppo3   = PPOPhase(collision=False, sensor_count=S.NUM_SENSORS_BASIC)
        self.ppo6   = PPOPhase(collision=True,  sensor_count=S.NUM_SENSORS_FULL)
        self.bp2: BPPhase | None = None
        self.bp5: BPPhase | None = None

        self._phase_num = 1
        self._frame_counter = 0

        # --- Track and active phase ---
        self.track  = Track("Monaco")
        self.logger = Logger(1, "Monaco")

        self.active_phase = self.neuro1
        self.active_phase.reset(self.track)

    # ------------------------------------------------------------------
    # Phase helpers
    # ------------------------------------------------------------------

    def _phase_obj(self, num: int):
        return {1: self.neuro1, 2: self.bp2, 3: self.ppo3,
                4: self.neuro4, 5: self.bp5, 6: self.ppo6}.get(num)

    def _switch_phase(self, num: int) -> bool:
        """Switch to phase num. Returns False if not possible."""
        # Lazily build BP phases
        if num == 2:
            log = self.neuro1.imitation_log
            if not log:
                self._warn("Run Phase 1 first to collect imitation data")
                return False
            self.bp2 = BPPhase(log, collision=False, sensor_count=S.NUM_SENSORS_BASIC,
                               expert_brain=self.neuro1.best_brain)
        elif num == 5:
            log = self.neuro4.imitation_log
            if not log:
                self._warn("Run Phase 4 first to collect imitation data")
                return False
            self.bp5 = BPPhase(log, collision=True, sensor_count=S.NUM_SENSORS_FULL,
                               expert_brain=self.neuro4.best_brain)

        phase = self._phase_obj(num)
        if phase is None:
            return False

        self.logger.close_phase(None)
        self.logger = Logger(num, self.dropdowns["Track"].value)
        self._frame_counter = 0

        self._phase_num   = num
        self.active_phase = phase
        self.active_phase.reset(self.track)
        self._reset_tracking()

        # Sensors dropdown reflects phase (read-only indicator)
        self.dropdowns["Sensors"]._selected = 0 if num <= 3 else 1
        return True

    def _rebuild_track(self) -> None:
        track_name = self.dropdowns["Track"].value
        scale      = SCALE_MAP[self.dropdowns["Scale"].value]
        S.TRACK_SCALE = scale
        _track_mod.TRACK_SCALE = scale      # update core.track's local reference
        self.track = Track(track_name)
        self.active_phase.reset(self.track)
        self._reset_tracking()
        self.logger.close_phase(None)
        self.logger = Logger(self._phase_num, track_name)
        self._frame_counter = 0

    def _reset_tracking(self) -> None:
        self._last_gen    = -1
        self._lap_history = []
        self._best_lap    = float("inf")
        self._overtakes   = 0
        self._advance_shown = False
        self._advance_msg   = ""

    def _warn(self, msg: str, frames: int = 300) -> None:
        self._warn_msg   = msg
        self._warn_timer = frames

    # Phase-advance threshold: cars that need to finish to trigger notification
    _ADVANCE_THRESHOLD = {1: 15, 2: 3, 3: 3, 4: 15, 5: 3, 6: 3}
    _NEXT_PHASE_LABEL  = {1: "Phase 2 (BackProp)", 2: "Phase 3 (PPO)",
                          3: "Phase 4 (Neuro+Collision)", 4: "Phase 5 (BP+Collision)",
                          5: "Phase 6 (PPO+Collision)", 6: None}

    def _check_phase_advance(self, finished: int) -> None:
        """Show a persistent banner when enough cars finish to suggest next phase."""
        if self._advance_shown:
            return
        threshold = self._ADVANCE_THRESHOLD.get(self._phase_num, 999)
        next_label = self._NEXT_PHASE_LABEL.get(self._phase_num)
        if next_label is None:
            return
        if finished >= threshold:
            self._advance_msg = (
                f"Phase {self._phase_num} complete! "
                f"{finished} cars finished — switch to {next_label}"
            )
            self._advance_shown = True

    # ------------------------------------------------------------------
    # Dropdown change handler
    # ------------------------------------------------------------------

    def _on_dropdown_change(self, key: str, value: str) -> None:
        if key == "Phase":
            num = PHASE_LABELS.index(value) + 1
            if not self._switch_phase(num):
                # Revert dropdown
                self.dropdowns["Phase"]._selected = self._phase_num - 1
        elif key in ("Track", "Scale"):
            self._rebuild_track()
        elif key == "Speed":
            self.sim_steps = SPEED_MAP[value]
        # "Sensors" is read-only — no action

    # ------------------------------------------------------------------
    # Event handling
    # ------------------------------------------------------------------

    def _handle_events(self) -> bool:
        """Returns False to quit."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                # Keyboard shortcuts (legacy)
                elif event.key == pygame.K_TAB:
                    idx = (SPEED_OPTIONS.index(self.dropdowns["Speed"].value) + 1) % len(SPEED_OPTIONS)
                    self.dropdowns["Speed"]._selected = idx
                    self.sim_steps = SPEED_MAP[self.dropdowns["Speed"].value]

            for name, dd in self.dropdowns.items():
                if name == "Sensors":
                    continue
                changed = dd.handle_event(event)
                if changed:
                    self._on_dropdown_change(name, dd.value)

        return True

    # ------------------------------------------------------------------
    # Lap/generation history for graphs
    # ------------------------------------------------------------------

    def _maybe_record_gen(self) -> None:
        gen = getattr(self.active_phase, "generation", 0)
        if gen == self._last_gen:
            return
        self._last_gen = gen

        cars = getattr(self.active_phase, "cars", [])
        if not cars:
            return

        avg_prog = mean(c.total_progress for c in cars)
        laps = [c.lap_time for c in cars if c.finished]
        best_lap = min(laps) if laps else None

        if best_lap is not None and best_lap < self._best_lap:
            self._best_lap = float(best_lap)

        self._lap_history.append({
            "gen": gen,
            "avgProgress": avg_prog,
            "bestLap": best_lap,
        })
        if len(self._lap_history) > 100:
            self._lap_history.pop(0)

        extra: dict = {}
        if isinstance(self.active_phase, BPPhase) and self.active_phase.loss_history:
            extra["bp_loss"] = self.active_phase.loss_history[-1]
        elif isinstance(self.active_phase, PPOPhase):
            if self.active_phase.reward_history:
                extra["ppo_mean_reward"] = self.active_phase.reward_history[-1]
            if self.active_phase.loss_history:
                extra["ppo_value_loss"] = self.active_phase.loss_history[-1]
        self.logger.log_generation(self._phase_num, gen, cars, extra)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        while True:
            if not self._handle_events():
                self.logger.close_phase(None)
                pygame.quit()
                sys.exit(0)

            result = {"alive": 0, "finished": 0, "best_car": None}
            for _ in range(self.sim_steps):
                result = self.active_phase.step()
                self._frame_counter += 1
                self.logger.log_frame(self._frame_counter, getattr(self.active_phase, "cars", []))

            alive    = result["alive"]
            finished = result["finished"]
            best_car = result["best_car"]

            self._check_phase_advance(finished)
            self._maybe_record_gen()

            if best_car is not None:
                self.cam_x, self.cam_y = self.renderer.smooth_camera(
                    best_car.pos, self.cam_x, self.cam_y
                )

            # --- Drawing ---
            self.renderer.begin_frame()
            self.renderer.draw_track(self.track, self.cam_x, self.cam_y)
            self.active_phase.draw(self.renderer, self.screen, self.cam_x, self.cam_y)

            # Layout rects
            top_bar_rect = pygame.Rect(0, 0, S.WINDOW_WIDTH, TOP_BAR_H)
            minimap_rect = pygame.Rect(
                S.WINDOW_WIDTH - RIGHT_PANEL_W, TOP_BAR_H,
                RIGHT_PANEL_W, MINIMAP_H,
            )
            stats_rect = pygame.Rect(
                S.WINDOW_WIDTH - RIGHT_PANEL_W, TOP_BAR_H + MINIMAP_H,
                RIGHT_PANEL_W, STATS_H,
            )
            content_w = S.WINDOW_WIDTH - RIGHT_PANEL_W
            bottom_y  = S.WINDOW_HEIGHT - BOTTOM_BAR_H

            net_rect    = pygame.Rect(0,           bottom_y, 250,       BOTTOM_BAR_H)
            graph1_rect = pygame.Rect(254,         bottom_y, 300,       BOTTOM_BAR_H)
            graph2_rect = pygame.Rect(558,         bottom_y, 300,       BOTTOM_BAR_H)

            # Top bar
            draw_top_bar(self.screen, self.font, self.tiny_font,
                         self.dropdowns, top_bar_rect)

            # Minimap
            draw_minimap(self.screen, self.track,
                         getattr(self.active_phase, "cars", []),
                         best_car, minimap_rect)

            # Stats panel
            draw_stats_panel(
                self.screen, self.font, self.small_font,
                phase=self._phase_num,
                gen=getattr(self.active_phase, "generation", 0),
                alive=alive,
                finished=finished,
                best_lap=self._best_lap,
                overtakes=self._overtakes,
                speed_label=self.dropdowns["Speed"].value,
                panel_rect=stats_rect,
            )

            # Neural net (phases with a 2-layer brain: neuro + bp)
            if best_car is not None and best_car.brain is not None:
                b = best_car.brain
                if (hasattr(b, "last_output") and b.last_output is not None
                        and hasattr(b, "w1") and hasattr(b, "w2")):
                    sensors_vis = best_car.sensors[:5]
                    draw_neural_net(self.screen, self.small_font, self.tiny_font,
                                    b, sensors_vis, net_rect)

            # Progress graph (always)
            draw_progress_graph(self.screen, self.small_font, self.tiny_font,
                                self._lap_history, graph1_rect)

            # Second graph depends on phase type
            if isinstance(self.active_phase, BPPhase):
                draw_loss_graph(self.screen, self.small_font, self.tiny_font,
                                self.active_phase.loss_history, graph2_rect)
            elif isinstance(self.active_phase, PPOPhase):
                draw_reward_graph(self.screen, self.small_font, self.tiny_font,
                                  self.active_phase.reward_history, graph2_rect)

            # Warning overlay
            if self._warn_timer > 0:
                warn_surf = self.font.render(self._warn_msg, True, (255, 200, 0))
                wx = (S.WINDOW_WIDTH - warn_surf.get_width()) // 2
                wy = TOP_BAR_H + 20
                bg = pygame.Surface((warn_surf.get_width() + 20, warn_surf.get_height() + 10))
                bg.fill((40, 28, 0))
                self.screen.blit(bg, (wx - 10, wy - 5))
                self.screen.blit(warn_surf, (wx, wy))
                self._warn_timer -= 1

            # Phase-advance notification (persistent green banner)
            if self._advance_msg:
                adv_surf = self.font.render(self._advance_msg, True, (30, 255, 100))
                ax = (S.WINDOW_WIDTH - adv_surf.get_width()) // 2
                ay = TOP_BAR_H + 54
                abg = pygame.Surface((adv_surf.get_width() + 24, adv_surf.get_height() + 10))
                abg.set_alpha(220)
                abg.fill((0, 40, 20))
                self.screen.blit(abg, (ax - 12, ay - 5))
                self.screen.blit(adv_surf, (ax, ay))

            pygame.display.flip()
            self.clock.tick(S.FPS)


def main() -> None:
    Simulator().run()


if __name__ == "__main__":
    main()
