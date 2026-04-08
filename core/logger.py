import csv
import json
import os
from datetime import datetime

from core.settings import LOG_SAMPLE_EVERY, NUM_SENSORS_FULL

_FRAME_COLS = (
    ["phase", "gen", "frame", "car_id", "x", "y", "speed", "progress", "alive", "crashed"]
    + [f"s{i}" for i in range(NUM_SENSORS_FULL)]
)

_GEN_COLS = [
    "phase", "gen", "best_score", "avg_score", "best_lap", "avg_lap",
    "finished", "alive_end", "overtakes_done", "overtakes_defended",
    "bp_loss", "ppo_reward", "ppo_vloss",
]

_ALGO_MAP = {1: "neuro", 2: "backprop", 3: "ppo", 4: "neuro", 5: "backprop", 6: "ppo"}
_COLLISION_MAP = {1: False, 2: False, 3: False, 4: True, 5: True, 6: True}


class Logger:
    def __init__(self, phase: int, track: str):
        self._phase = phase
        self._track = track
        self._algorithm = _ALGO_MAP.get(phase, "unknown")
        self._collision = _COLLISION_MAP.get(phase, False)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._log_dir = os.path.join(
            "logs", f"{timestamp}_phase{phase}_{track}"
        )
        os.makedirs(self._log_dir, exist_ok=True)

        self._frames_path = os.path.join(self._log_dir, "frames.csv")
        self._gens_path = os.path.join(self._log_dir, "generations.csv")

        self._frames_file = open(self._frames_path, "w", newline="")
        self._gens_file = open(self._gens_path, "w", newline="")

        self._frames_writer = csv.DictWriter(self._frames_file, fieldnames=_FRAME_COLS)
        self._gens_writer = csv.DictWriter(self._gens_file, fieldnames=_GEN_COLS)

        self._frames_writer.writeheader()
        self._gens_writer.writeheader()

        self._current_gen = 0
        self._total_gens = 0
        self._best_lap: float | None = None

    def log_frame(self, frame: int, cars: list) -> None:
        if frame % LOG_SAMPLE_EVERY != 0:
            return

        for car_id, car in enumerate(cars):
            sensors = list(getattr(car, "sensors", []))
            # Pad sensors to NUM_SENSORS_FULL columns
            sensors += [0.0] * (NUM_SENSORS_FULL - len(sensors))

            row: dict = {
                "phase": self._phase,
                "gen": self._current_gen,
                "frame": frame,
                "car_id": car_id,
                "x": round(float(car.pos[0]), 2),
                "y": round(float(car.pos[1]), 2),
                "speed": round(float(car.speed), 3),
                "progress": round(float(getattr(car, "progress", 0.0)), 4),
                "alive": int(getattr(car, "alive", True)),
                "crashed": int(getattr(car, "crashed", False)),
            }
            for i, v in enumerate(sensors):
                row[f"s{i}"] = round(float(v), 3)

            self._frames_writer.writerow(row)
        if frame % (LOG_SAMPLE_EVERY * 100) == 0:
            self._frames_file.flush()

    def log_generation(self, phase: int, gen: int, cars: list, extra: dict = {}) -> None:
        self._current_gen = gen
        self._total_gens = max(self._total_gens, gen)

        scores = [getattr(c, "score", 0.0) for c in cars]
        laps = [getattr(c, "best_lap", None) for c in cars]
        valid_laps = [l for l in laps if l is not None and l > 0]

        best_score = max(scores) if scores else 0.0
        avg_score = sum(scores) / len(scores) if scores else 0.0
        best_lap = min(valid_laps) if valid_laps else ""
        avg_lap = sum(valid_laps) / len(valid_laps) if valid_laps else ""

        if valid_laps:
            lap_val = min(valid_laps)
            if self._best_lap is None or lap_val < self._best_lap:
                self._best_lap = lap_val

        finished = sum(1 for c in cars if getattr(c, "finished", False))
        alive_end = sum(1 for c in cars if getattr(c, "alive", False))

        row: dict = {
            "phase": phase,
            "gen": gen,
            "best_score": round(best_score, 3),
            "avg_score": round(avg_score, 3),
            "best_lap": best_lap,
            "avg_lap": avg_lap if avg_lap == "" else round(avg_lap, 3),
            "finished": finished,
            "alive_end": alive_end,
            "overtakes_done": extra.get("overtakes_done", 0),
            "overtakes_defended": extra.get("overtakes_defended", 0),
            "bp_loss": extra.get("bp_loss", ""),
            "ppo_reward": extra.get("ppo_mean_reward", ""),
            "ppo_vloss": extra.get("ppo_value_loss", ""),
        }
        self._gens_writer.writerow(row)
        self._gens_file.flush()

    def close_phase(self, convergence_gen: int | None) -> None:
        self._frames_file.close()
        self._gens_file.close()

        summary = {
            "algorithm": self._algorithm,
            "collision": self._collision,
            "track": self._track,
            "total_gens": self._total_gens,
            "best_lap": self._best_lap,
            "convergence_gen": convergence_gen,
        }
        summary_path = os.path.join(self._log_dir, "summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
