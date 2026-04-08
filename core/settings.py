import math

# --- Population / evolution ---
NUM_CARS: int = 20
MUTATION_RATE: float = 0.3

# --- Sensors ---
NUM_SENSORS_BASIC: int = 5         # phases 1-3
NUM_SENSORS_FULL: int = 25         # phases 4-6 (20×360° + 5 forward)
SENSOR_LENGTH: int = 200
SENSOR_ANGLES = [
    -math.pi / 2.5,
    -math.pi / 5,
    0.0,
    math.pi / 5,
    math.pi / 2.5,
]

# --- Neural network ---
HIDDEN_SIZE: int = 32

# --- PPO ---
PPO_HIDDEN: int = 64
PPO_UPDATE_STEPS: int = 512
PPO_CLIP: float = 0.2
PPO_GAMMA: float = 0.99
PPO_LAMBDA: float = 0.95
PPO_EPOCHS: int = 4           # B: epochs per rollout update
PPO_ENTROPY_COEF: float = 0.01  # C: entropy bonus coefficient

# --- Rewards ---
REWARD_LAP: float = 500.0
REWARD_CRASH_WALL: float = -50.0
REWARD_CRASH_CAR: float = -20.0

# --- Physics ---
CAR_RADIUS: int = 18
SPEED_MULT: float = 1.0

# --- Simulation ---
USE_TIMEOUT: bool = False
MAX_FRAMES: int = 1200
LOG_SAMPLE_EVERY: int = 10         # frames between CSV rows

# --- Track ---
TRACK_SCALE: float = 4.0           # multiplied in build_track()

# --- Window ---
WINDOW_WIDTH: int = 1400
WINDOW_HEIGHT: int = 900
FPS: int = 60

# --- Colour palette (dark theme) ---
BG           = (0, 0, 0)
TRACK_FILL   = (10, 10, 10)
TRACK_BOUND  = (255, 255, 255)
GLOW_COLOR   = (180, 220, 255, 40)  # RGBA for glow overlay
HUD_PRIMARY  = (255, 255, 255)
HUD_SECONDARY = (136, 136, 170)
ACCENT       = (0, 212, 255)
CURVE_REWARD = (0, 212, 255)
CURVE_LOSS   = (255, 68, 102)

GOOD = (80, 255, 140)
BAD  = (255, 90, 90)

# --- F1 teams ---
F1_TEAMS = [
    {"name": "Red Bull",      "main": (54, 113, 198),  "accent": (255, 205, 0)},
    {"name": "Ferrari",       "main": (232, 0, 45),    "accent": (255, 255, 255)},
    {"name": "McLaren",       "main": (255, 128, 0),   "accent": (0, 0, 0)},
    {"name": "Mercedes",      "main": (39, 244, 210),  "accent": (0, 0, 0)},
    {"name": "Aston Martin",  "main": (0, 111, 98),    "accent": (206, 220, 0)},
    {"name": "Alpine",        "main": (0, 147, 204),   "accent": (255, 87, 164)},
    {"name": "Williams",      "main": (100, 196, 255), "accent": (0, 55, 120)},
    {"name": "RB",            "main": (102, 146, 255), "accent": (255, 0, 0)},
    {"name": "Kick Sauber",   "main": (82, 226, 82),   "accent": (0, 0, 0)},
    {"name": "Haas",          "main": (182, 186, 189), "accent": (232, 0, 45)},
]
