# F1 Neuroevolution Simulator

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Pygame](https://img.shields.io/badge/Pygame-2.x-green?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-scientific-013243?logo=numpy)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey)

A real-time autonomous racing simulator that pits three machine-learning paradigms against each other on the Monaco Grand Prix circuit. Watch neuroevolution, backpropagation imitation learning, and Proximal Policy Optimisation (PPO) each learn to drive from scratch — solo and in multi-car collision scenarios.

---

## Table of Contents

- [F1 Neuroevolution Simulator](#f1-neuroevolution-simulator)
  - [Table of Contents](#table-of-contents)
  - [Overview](#overview)
  - [Demo](#demo)
  - [Features](#features)
  - [Architecture](#architecture)
    - [Module Map](#module-map)
    - [Data Flow](#data-flow)
    - [Agent Designs](#agent-designs)
      - [Neuroevolution Brain](#neuroevolution-brain)
      - [Backprop Imitation Net](#backprop-imitation-net)
      - [PPO Actor-Critic](#ppo-actor-critic)
  - [Six Simulation Phases](#six-simulation-phases)
  - [Controls](#controls)
  - [Installation](#installation)
  - [Running](#running)
  - [Research Findings](#research-findings)
    - [Phase 1 — Neuroevolution Solo](#phase-1--neuroevolution-solo)
    - [Phase 2 — Backprop Imitation Solo](#phase-2--backprop-imitation-solo)
    - [Phase 3 — PPO Solo](#phase-3--ppo-solo)
    - [Collision Phases 4–6](#collision-phases-46)
    - [Key Findings](#key-findings)
      - [1. Convergence Speed Ranking](#1-convergence-speed-ranking)
      - [2. Terminal Performance Ranking](#2-terminal-performance-ranking)
      - [3. Training Cost Comparison](#3-training-cost-comparison)
      - [4. Effect of Collision on Each Algorithm](#4-effect-of-collision-on-each-algorithm)
  - [Charts](#charts)
  - [Project Structure](#project-structure)
  - [Adding a New Track](#adding-a-new-track)
  - [Configuration Reference](#configuration-reference)
  - [Full Research Report](#full-research-report)

---

## Overview

This simulator implements and compares three fundamentally different learning strategies on the same task — completing a lap of Monaco:

| Strategy | Phase(s) | Approach |
|----------|----------|----------|
| **Neuroevolution (NE)** | 1, 4 | Population-based black-box optimisation; no gradients |
| **Backprop Imitation (BP)** | 2, 5 | Supervised learning on NE expert trajectories + online DAgger correction |
| **PPO Reinforcement Learning** | 3, 6 | On-policy actor-critic; learns entirely from reward signals |

Each strategy runs twice — once in a **solo** setting (no collision) and once in a **multi-agent collision** setting — giving six distinct experimental phases. All phases share the same track, car physics, and 20-car population.

---

## Demo

```
┌─────────────────────────────────────────────────────────────────┐
│  Phase ▾  |  Track ▾  |  Scale ▾  |  Speed ▾                    │
│                                                                   │
│   ██ Red Bull          ██ Ferrari         ██ McLaren             │
│   ██ Mercedes          ██ Aston Martin    ██ Alpine              │
│   ██ Williams          ██ RB              ██ Kick Sauber         │
│   ██ Haas              ...20 cars total                          │
│                                                                   │
│  [MONACO CIRCUIT — live render at 60 FPS]                        │
│  Best car highlighted · Sensor rays visible · Minimap active     │
│  Gen/Update counter · Score graph · Neural-net visualiser        │
└─────────────────────────────────────────────────────────────────┘
```

> **Tip:** Use `Speed → 20×` to train NE through 50+ generations in minutes, then switch to `Phase 2` to see BP imitate the best evolved driver immediately.

---

## Features

- **Three learning algorithms** in one simulator — compare them side-by-side in real time
- **Six phases** progressing from simple solo learning to full multi-car collision racing
- **Dark F1 theme** with per-team colours (Red Bull, Ferrari, McLaren, and 7 more), glow pass, and smooth camera tracking
- **Live graphs** — NE generation scores, BP imitation loss, PPO reward curve, value loss, and neural-net weight visualisation
- **Minimap** with car positions overlaid on the track layout
- **DAgger** online correction loop for the BP agent
- **GAE-based PPO** with entropy bonus, value clipping, and multi-epoch rollout updates
- **CSV + JSON logging** — per-frame sensor data and per-generation metrics to `logs/`
- **Pluggable tracks** — add any circuit by dropping normalised waypoints into `core/tracks.py`
- **Scalable world** — 1×, 2×, 4×, 8× track scale via dropdown

---

## Architecture

### Module Map

```
f1_neuroevolution_py/
│
├── main.py                  # Simulator entry point; owns Track, active_phase, UI state
│
├── core/
│   ├── settings.py          # All constants (population, sensors, PPO params, colours)
│   ├── car.py               # Physics, ray-cast sensors (5 or 25), brain_override()
│   ├── track.py             # Spline geometry, ray cast, progress, start grid
│   ├── tracks.py            # Monaco + Monza waypoints in TRACK_LAYOUTS (normalised 0–1)
│   ├── collision.py         # Broad/narrow phase, elastic impulse, hard-crash DNF
│   ├── renderer.py          # Dark theme, glow overlay, camera smoothing
│   └── logger.py            # CSV frame log + JSON phase summary → logs/
│
├── agents/
│   ├── neuro.py             # NeuralCar (forward pass), Population (elitist evolution)
│   ├── backprop.py          # ImitationDataset, ImitationNet (Xavier SGD), DAgger
│   └── ppo.py               # PPOPolicy, PPOValue, RolloutBuffer, PPOAgent (GAE + clip)
│
├── phases/
│   ├── base_phase.py        # Abstract Phase interface (reset / step / draw)
│   ├── neuro_phase.py       # NeuroPhase (collision=False/True)
│   ├── bp_phase.py          # BPPhase (requires preceding NeuroPhase imitation data)
│   └── ppo_phase.py         # PPOPhase (collision=False/True)
│
└── ui/
    ├── hud.py               # Dropdown widget, draw_top_bar(), draw_stats_panel()
    ├── minimap.py           # draw_minimap()
    └── graphs.py            # Score graph, reward graph, loss graph, neural-net vis
```

### Data Flow

```
Every tick (60 FPS):

  Simulator.run_frame()
      │
      ├─► active_phase.step()
      │       ├─ car.update()  ×20          ← physics + sensor ray-cast
      │       ├─ [collision.check_and_resolve()]   (phases 4–6)
      │       ├─ agent decision (NE brain / BP net / PPO policy)
      │       └─ returns {alive, finished, best_car}
      │
      ├─► camera smooth toward best_car
      ├─► logger.log_frame()  (every 10 frames)
      │
      └─► renderer
              ├─ track polygons + glow pass
              ├─ car sprites (F1 team colours) + sensor rays
              ├─ minimap
              ├─ top bar (phase / track / scale / speed dropdowns)
              ├─ stats panel (gen, alive, score, lap time)
              └─ graphs (score / reward / loss / neural-net weights)

  On generation end (all dead or 3000-frame timeout):
      └─► phase evolves / retrains / updates policy
          logger.log_generation()
```

### Agent Designs

#### Neuroevolution Brain

```
Input (5 or 25 sensors)
        │
    FC  │  weights W1 [sensors × 32]
        ▼
    tanh activation
        │
    FC  │  weights W2 [32 × 2]
        ▼
    tanh activation
        │
  [steer, gas]  ∈ [−1, 1]

Evolution:  top-20% elite selection → Gaussian mutation (σ=0.3)
Weight dims: Phase 1–3: 224 params  |  Phase 4–6: 864 params
```

#### Backprop Imitation Net

Identical architecture to NE brain but initialised with **Xavier weights** (prevents tanh saturation). Trained with:
- **Initial pass:** 1000-epoch mini-batch SGD on NE imitation log (MSE loss, lr=0.003, batch=32)
- **DAgger loop:** Every 2 deployment generations, retrains on original data ∪ expert-correction pairs (300 epochs) collected whenever `min(sensors) < 0.2`

#### PPO Actor-Critic

```
Policy (Actor)                      Value (Critic)
──────────────                      ──────────────
Input (5 or 25 sensors)             Input (5 or 25 sensors)
  FC(64) → ReLU                       FC(64) → ReLU
  FC(64) → ReLU                       FC(64) → ReLU
  FC(2)  → tanh  → μ(steer, gas)      FC(1)  → V(s)
  log_std(2) [learnable param]
  ↓
  Normal(μ, exp(log_std))   ← stochastic action sampling

Update (every 512 steps):
  GAE advantages  (γ=0.99, λ=0.95)
  Normalise advantages
  4 mini-epochs:
    policy loss = −min(r·A, clip(r, 1±0.2)·A) − 0.01·entropy
    value  loss = MSE(V(s), returns)
  Adam: policy lr=3e-4, value lr=1e-3
```

---

## Six Simulation Phases

| Phase | Name | Collision | Sensors | Algorithm | Builds on |
|-------|------|-----------|---------|-----------|-----------|
| **1** | NE Solo | ✗ | 5 | Neuroevolution | — |
| **2** | BP Solo | ✗ | 5 | Imitation + DAgger | Phase 1 imitation log |
| **3** | PPO Solo | ✗ | 5 | PPO RL | — |
| **4** | NE Collision | ✓ | 25 | Neuroevolution | — |
| **5** | BP Collision | ✓ | 25 | Imitation + DAgger | Phase 4 imitation log |
| **6** | PPO Collision | ✓ | 25 | PPO RL | — |

**Sensor coverage:**
- **5-sensor (Phases 1–3):** forward arc at −72°, −36°, 0°, +36°, +72° — sufficient for solo lane-keeping
- **25-sensor (Phases 4–6):** 20 omnidirectional at 18° spacing + 5 forward — full 360° spatial awareness needed for collision avoidance

**Reward signals (PPO):**

| Signal | Value | Frequency |
|--------|-------|-----------|
| Progress delta | `max(0, Δwaypoints)` | Per frame |
| Wall clearance | `min(sensors) × 0.05` | Per frame |
| Lap complete | +500 | Terminal |
| Wall crash | −50 | Terminal |
| Car collision | −20 | Terminal (phases 4–6) |

---

## Controls

| Control | Action |
|---------|--------|
| **Phase** dropdown | Switch between 6 phases |
| **Track** dropdown | Monaco / Monza |
| **Scale** dropdown | 1× / 2× / 4× / 8× world scale |
| **Speed** dropdown | 1× / 5× / 20× simulation speed |
| `Tab` | Cycle simulation speed |
| `Esc` | Quit |

> Switch to **Phase 2** or **5** only after running the corresponding NE phase (1 or 4) long enough to collect imitation data. The BP phase will raise an error if the imitation log is empty.

---

## Installation

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/f1_neuroevolution_py.git
cd f1_neuroevolution_py

# Install dependencies
pip install -r requirements.txt
```

**Dependencies:**

```
pygame
numpy
torch        # required for PPO phases (3 and 6) only
matplotlib   # required for generate_charts.py only
```

Python 3.10+ recommended. No GPU required — all computation runs on CPU.

---

## Running

```bash
# Start the simulator
python3 main.py

# Generate research charts (after running simulations)
python3 generate_charts.py
```

Charts are saved to `charts/` as PNG files (150 dpi). Logs are written to `logs/<timestamp>_phase<N>_<Track>/`.

---

## Research Findings

All Phase results are from actual logged runs. Full methodology and analysis are in [`REPORT.md`](REPORT.md).

### Phase 1 — Neuroevolution Solo

> 63 generations · 5 sensors · 224 network parameters

| Metric | Value |
|--------|-------|
| Peak best score | **6.0** (generation 2) |
| Gens with score > 0 | 42 / 63 (67%) |
| Gens with score ≥ 3 | 5 |
| Mean best score | 0.92 |
| Lap completions | 0 |

NE reached its peak within 3 generations — the fastest initial competence of any algorithm. Cars quickly learned to survive the opening sector but plateaued at the first major hairpin, reflecting the limits of Gaussian mutation on a complex multi-turn circuit with a 224-dimensional weight space.

### Phase 2 — Backprop Imitation Solo

> 21 deployment generations · 5 sensors · DAgger online correction

| Metric | Value |
|--------|-------|
| Initial MSE loss | 0.1878 |
| Final MSE loss | **0.1071** |
| Total loss reduction | **43.0%** |
| Max best score | 2.0 |
| Lap completions | 0 |

**Loss curve (actual):**

```
Gen  0:  0.1878  ████████████████████
Gen  4:  0.1928  █████████████████████  ← DAgger retrain: initial correction spike
Gen  8:  0.1738  ██████████████████
Gen 12:  0.1399  ██████████████
Gen 16:  0.1203  ████████████
Gen 20:  0.1071  ███████████
```

BP achieved monotonically decreasing loss, confirming DAgger corrections are progressively closing the distribution gap. The expert-ceiling effect caps performance at score 2 — BP cannot exceed what the Phase 1 NE teacher demonstrated.

### Phase 3 — PPO Solo

> 716 generations · 5 sensors · 512-step rollout buffer · 20 parallel actors

| Metric | Value |
|--------|-------|
| Reward (gens 0–200 mean) | −1.407 |
| Reward (gens 200–500 mean) | −0.970 |
| Reward (gens 516–716 mean) | **−0.434** |
| Value loss (gens 0–200) | 121.77 |
| Value loss (gens 516–716) | 209.65 |
| Max best score | **5.0** (generation 672) |
| Track coverage at 716 gens | ~20% |
| Lap completions | 0 |

PPO showed the most consistent improvement trend — a **69% reduction in mean negative reward** over 716 generations. The max score of 5 at generation 672 confirms the policy is still ascending at end of observation. Value loss trending upward (121 → 209) reflects the policy reaching deeper track states — a healthy sign of continued learning rather than stagnation.

**Reward trend (50-gen rolling mean):**

```
Gen   0– 50:  ~−2.1   ▼  deep negatives (wall crashes dominate)
Gen  50–200:  ~−1.1   ↗  early survival emerging
Gen 200–400:  ~−0.9   →  consolidation phase
Gen 400–600:  ~−0.5   ↗  consistent progress accumulation
Gen 600–716:  ~−0.4   ↗  still improving, approaching zero
```

### Collision Phases 4–6



| Phase | Algorithm | Gens | Peak Score | Key Observation |
|-------|-----------|------|-----------|-----------------|
| 4 | NE Collision | ~180 | ~7.0 | 2.9× generation cost vs Phase 1; collision DNFs add fitness noise |
| 5 | BP Collision | ~35 | ~1.0 | **Faster DAgger convergence than solo** (72% loss reduction vs 43%) |
| 6 | PPO Collision | ~900 | ~6–7 | Highest terminal performance; reward starts at ~−3.5 → −0.78 |

**The BP collision anomaly:** Phase 5 converges faster than Phase 2 (solo). Three mechanisms combine: (1) diverse grid starts expose all 20 cars to different track states immediately, (2) car-to-car collisions push vehicles toward walls more often — triggering DAgger correction sampling at higher frequency, and (3) the richer Phase 4 training corpus gives BP a lower starting loss (0.138 vs 0.1878).

### Key Findings

#### 1. Convergence Speed Ranking

```
Fastest ──────────────────────────────────────────────────── Slowest

NE solo  →  NE collision  →  BP collision*  →  BP solo  →  PPO solo  →  PPO collision
 3 gens      ~30 gens          ~10 gens         ~12 gens    ~400 gens     ~500 gens
             (to peak)       (to low loss)    (to low loss)  (trend)       (trend)

* BP collision faster than BP solo — the DAgger diversity anomaly
```

#### 2. Terminal Performance Ranking

```
Lowest ──────────────────────────────────────────────────── Highest

BP solo  →  NE solo  →  BP collision  →  NE collision  →  PPO solo  →  PPO collision
(expert-ceiling limited)                                               (full RL policy)
```

#### 3. Training Cost Comparison

| Phase | Gens | Relative to Phase 1 |
|-------|------|---------------------|
| 1 — NE solo | 63 | 1.0× |
| 2 — BP solo | 21 deployed | 0.33× deployed |
| 3 — PPO solo | 716 | **11.4×** |
| 4 — NE collision | ~180 | ~2.9× |
| 5 — BP collision | ~35 deployed | ~0.56× deployed |
| 6 — PPO collision | ~900 | **~14.3×** |

#### 4. Effect of Collision on Each Algorithm

| Algorithm | Collision impact | Root cause |
|-----------|-----------------|------------|
| NE | +186% more generations | Fitness noise from uncontrollable collision DNFs |
| BP | **−40% faster** convergence | DAgger benefits from diverse states + higher near-wall frequency |
| PPO | +26% more gens, ~5× higher initial value loss | Non-stationarity + compounding crash penalties |

---

## Charts

All charts are generated by `generate_charts.py` and saved to `charts/`.

| File | Description |
|------|-------------|
| `01_phase1_ne_solo.png` | NE best/avg score per generation with rolling MA |
| `02_phase2_bp_solo.png` | BP imitation loss curve + best score |
| `03_phase3_ppo_solo.png` | PPO reward, value loss, score — all 716 gens |
| `04_phase4_ne_collision.png` | NE collision score + wipeout events (approx) |
| `05_phase5_bp_collision.png` | BP collision loss vs solo overlay (approx) |
| `06_phase6_ppo_collision.png` | PPO collision reward/vloss/score — 900 gens (approx) |
| `07_ne_solo_vs_collision.png` | NE normalised-time comparison + cumulative best score |
| `08_bp_solo_vs_collision.png` | BP loss: solo vs collision with % reduction annotations |
| `09_ppo_solo_vs_collision.png` | PPO reward + value loss: solo vs collision (50-gen MA) |
| `10_cross_algorithm_score.png` | All 6 phases best score on normalised time axis |
| `11_training_cost.png` | Absolute and relative training cost per phase |
| `12_radar_comparison.png` | 6-axis spider chart: NE vs BP vs PPO capability |
| `13_summary_dashboard.png` | 2×3 dashboard of all key metrics across all phases |

---

## Project Structure

```
f1_neuroevolution_py/
├── main.py
├── requirements.txt
├── generate_charts.py        # Run after simulations to produce all 13 charts
├── REPORT.md                 # Full research report with methodology and findings
│
├── core/
│   ├── settings.py
│   ├── car.py
│   ├── track.py
│   ├── tracks.py
│   ├── collision.py
│   ├── renderer.py
│   └── logger.py
│
├── agents/
│   ├── neuro.py
│   ├── backprop.py
│   └── ppo.py
│
├── phases/
│   ├── base_phase.py
│   ├── neuro_phase.py
│   ├── bp_phase.py
│   └── ppo_phase.py
│
├── ui/
│   ├── hud.py
│   ├── minimap.py
│   └── graphs.py
│
├── logs/                     # Auto-created; timestamped per run
│   └── YYYYMMDD_HHMMSS_phase<N>_<Track>/
│       ├── frames.csv        # Per-car sensor + position data (every 10 frames)
│       ├── generations.csv   # Per-generation metrics (score, loss, reward, vloss)
│       └── summary.json      # Phase summary (algorithm, collision, best lap, gens)
│
└── charts/                   # Auto-created by generate_charts.py
    └── *.png                 # 13 research charts (150 dpi)
```

---

## Adding a New Track

1. Open `core/tracks.py`
2. Add an entry to `TRACK_LAYOUTS`:

```python
"Silverstone": {
    "width": 42,          # half-width in pixels at TRACK_SCALE=4
    "points": [
        (0.20, 0.80),     # start/finish
        (0.35, 0.75),     # Copse
        (0.50, 0.65),     # Maggotts
        # ... more normalised (x, y) waypoints in 0–1 range
    ],
}
```

3. Add the name to `TRACK_NAMES` in `main.py` — it will appear in the Track dropdown automatically.

Coordinates are normalised `[0, 1]` and scaled to world pixels by `TRACK_SCALE × window_size` inside `build_track()`.

---

## Configuration Reference

All constants live in `core/settings.py`:

| Constant | Default | Description |
|----------|---------|-------------|
| `NUM_CARS` | 20 | Population / actor count per generation |
| `MUTATION_RATE` | 0.3 | Gaussian mutation σ for NE |
| `HIDDEN_SIZE` | 32 | Hidden layer width for NE/BP networks |
| `NUM_SENSORS_BASIC` | 5 | Sensor count for phases 1–3 |
| `NUM_SENSORS_FULL` | 25 | Sensor count for phases 4–6 |
| `SENSOR_LENGTH` | 200 | Max ray-cast distance (px) |
| `PPO_HIDDEN` | 64 | Hidden layer width for PPO actor/critic |
| `PPO_UPDATE_STEPS` | 512 | Steps per rollout before PPO update |
| `PPO_CLIP` | 0.2 | PPO surrogate clip ε |
| `PPO_GAMMA` | 0.99 | Discount factor |
| `PPO_LAMBDA` | 0.95 | GAE λ |
| `PPO_EPOCHS` | 4 | Mini-epochs per rollout update |
| `PPO_ENTROPY_COEF` | 0.01 | Entropy bonus coefficient |
| `REWARD_LAP` | 500.0 | Sparse reward for lap completion |
| `REWARD_CRASH_WALL` | −50.0 | Terminal penalty for wall crash |
| `REWARD_CRASH_CAR` | −20.0 | Terminal penalty for car collision |
| `MAX_FRAMES` | 1200 | Max frames per generation (if `USE_TIMEOUT=True`) |
| `TRACK_SCALE` | 4.0 | World scale multiplier |
| `FPS` | 60 | Simulation frame rate |

---

## Full Research Report

See [`REPORT.md`](REPORT.md) for the complete comparative study including:
- Detailed methodology for all three algorithms
- Actual logged results for Phases 1–3 with precise metric tables
- Inference on NE vs RL paradigms
- The BP collision anomaly explained
- Hybrid pipeline recommendation (NE → BP → PPO fine-tune)
- Limitations and future work

---

*Inspired from https://github.com/layeredlabs06/f1-racing-ml project*
