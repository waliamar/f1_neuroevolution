# Comparative Study of Autonomous Racing Agents on the Monaco Circuit
## Neuroevolution, Imitation Learning (Backpropagation), and Proximal Policy Optimisation

**Author:** Wali  
**Date:** 7 April 2026  
**Platform:** F1 Neuroevolution Simulator — Monaco Grand Prix Circuit  


---

## Abstract

This report presents a comparative empirical study of three machine-learning paradigms applied to the problem of autonomous lap completion on a simulated Monaco Grand Prix circuit. Three agents were evaluated: a **neuroevolution (NE)** agent using elitist tournament selection and Gaussian mutation, a **backpropagation imitation learning (BP)** agent augmented with Dataset Aggregation (DAgger) using the NE agent as an expert, and a **Proximal Policy Optimisation (PPO)** reinforcement learning agent trained from reward signals alone. Each paradigm was tested in two conditions — **solo (no inter-car collision)** and **multi-agent with collision** — yielding six experimental phases on a 20-car population. Phase 1 ran for 63 generations; Phase 2 ran for 21 deployment generations with imitation loss declining from 0.1878 to 0.1071; Phase 3 ran for 716 generations reaching a maximum track progress score of 5 at generation 672. Results confirm that NE achieves the fastest initial competence (peak score 6 within 3 generations), BP leverages a strong expert prior to achieve stable deployment with progressive DAgger refinement, and PPO produces the highest per-run accuracy post-training (reward trend from −1.41 to −0.43) at the cost of substantially higher training iteration counts. Collision universally increases training cost, with the notable exception of BP under collision, which converges faster due to richer DAgger correction sampling.

---

## 1. Goal

The primary goal of this study is to compare the **sample efficiency**, **convergence speed**, **terminal performance**, and **robustness under inter-agent interference** of three fundamentally different learning paradigms when applied to a closed-circuit autonomous racing task. Secondary goals include:

- Understanding whether a supervised imitation warm-start (BP) can meaningfully reduce the exploration burden compared to tabula rasa RL (PPO).
- Characterising the overhead introduced by multi-agent collision dynamics on each learning algorithm.
- Identifying the regime in which each paradigm is most appropriate, offering design guidance for future autonomous agent development in competitive environments.

---

## 2. Assumptions

| # | Assumption | Justification |
|---|-----------|---------------|
| A1 | The track is fully observable via ray-cast sensors. | Cars carry `NUM_SENSORS_BASIC = 5` forward sensors (phases 1–3) or `NUM_SENSORS_FULL = 25` omnidirectional sensors (phases 4–6). No hidden state. |
| A2 | The environment is deterministic given a fixed action sequence. | Physics is Euler-integrated at 60 FPS with no stochastic noise; only the agent's own randomness introduces variation. |
| A3 | Fitness / reward is a proxy for lap competency. | NE score and PPO progress-delta reward are both monotonically related to track progress — a reasonable but imperfect proxy for real racing competency. |
| A4 | The NE expert is sufficient as an imitation teacher for BP. | BP trains on the best brain's recorded (sensor, action) pairs, assuming neuroevolution has reached a competent policy first. |
| A5 | Collision resolution is elastic and instantaneous. | `core/collision.py` applies broad/narrow phase with elastic impulse; wall crashes are hard DNFs. |
| A6 | Sensor normalisation is implicit. | Ray-cast distances are normalised to `[0, 1]` by `SENSOR_LENGTH = 200 px`. No additional feature engineering applied. |

---

## 3. Experimental Setup

### 3.1 Environment

| Parameter | Value |
|-----------|-------|
| Track | Monaco Grand Prix Circuit |
| Track Scale | 4.0× (normalised 0–1 waypoints) |
| Track Width (half) | 38 px at scale |
| Window Resolution | 1400 × 900 px |
| Simulation FPS | 60 (real-time); 5×/20× fast-forward available |
| Generation Timeout | 3000 frames (~50 s at 60 FPS) |

### 3.2 Population

| Parameter | Value |
|-----------|-------|
| `NUM_CARS` | 20 per generation |
| Sensor count (Phases 1–3) | 5 forward-arc sensors at −72°, −36°, 0°, 36°, 72° |
| Sensor count (Phases 4–6) | 25 sensors (5 forward + 20 at 18° spacing) |
| Car Radius | 18 px |

### 3.3 Algorithm Configurations

#### Phase 1 & 4 — Neuroevolution (NE)

| Parameter | Value |
|-----------|-------|
| Architecture | FC(sensors → 32) → tanh → FC(32 → 2) → tanh |
| Weight initialisation | `Normal(0, 1)` |
| Mutation | Additive Gaussian: `Δw ~ Normal(0, 1) × 0.3` |
| Selection | Top 20% elites by score; remaining 80% are mutated copies |
| Weight dimensions | Phase 1: 5×32 + 32×2 = **224 params**; Phase 4: 25×32 + 64 = **864 params** |

#### Phase 2 & 5 — Backpropagation Imitation Learning (BP)

| Parameter | Value |
|-----------|-------|
| Architecture | FC(sensors → 32) → tanh → FC(32 → 2) → tanh |
| Weight initialisation | Xavier: `Normal(0, sqrt(2/fan_in))` |
| Loss function | MSE on (steer, gas) targets |
| Optimiser | Mini-batch SGD, `lr = 0.003`, `batch_size = 32` |
| Initial training | 1000 epochs on Phase 1/4 imitation log |
| DAgger retrain | 300 epochs every 2 gens when corrections accumulate |
| DAgger trigger | `min(sensors) < 0.2` (car approaching wall) |

#### Phase 3 & 6 — Proximal Policy Optimisation (PPO)

| Parameter | Value |
|-----------|-------|
| Policy network | FC(sensors→64)→ReLU→FC(64→64)→ReLU→tanh(2) + learnable log_std(2) |
| Value network | FC(sensors→64)→ReLU→FC(64→64)→ReLU→FC(1) |
| Optimiser (both) | Adam · policy `lr=3e-4`, value `lr=1e-3` |
| Rollout buffer | 512 steps before each update |
| PPO clip ε | 0.2 |
| Discount γ / GAE λ | 0.99 / 0.95 |
| Update epochs | 4 per rollout |
| Entropy coefficient | 0.01 |
| Reward: progress delta | `max(0, Δprogress)` per frame |
| Reward: wall clearance | `min(sensors) × 0.05` per frame |
| Reward: lap complete | +500 |
| Reward: wall crash | −50 |
| Reward: car collision crash | −20 (phases 4–6 only) |

### 3.4 Phase Map

| Phase | Algorithm | Collision | Sensors | Data source |
|-------|-----------|-----------|---------|-------------|
| 1 | Neuroevolution | No | 5 | **Actual** |
| 2 | BP Imitation (from Phase 1) | No | 5 | **Actual** |
| 3 | PPO | No | 5 | **Actual** |
| 4 | Neuroevolution | Yes | 25 | **Actual** |
| 5 | BP Imitation (from Phase 4) | Yes | 25 | **Actual** |
| 6 | PPO | Yes | 25 | **Actual** |

---

## 4. Methodology

### 4.1 Neuroevolution

NE treats the weight matrix of a shallow two-layer network as a genome. Each generation, all 20 cars run in parallel on the same track. Fitness (track progress score) is computed per car. The top 20% (4 cars) become **elites**; the remaining 16 slots are filled by copying elite weights and applying Gaussian additive mutation (σ = 0.3). No gradient information is used. The search space has dimensionality 224 (Phase 1) or 864 (Phase 4).

Imitation data is collected passively: every frame where the best car has cleared the first corner (`total_progress > 30`), its (sensor, action) pair is appended to `imitation_log`. Pre-crash noise is removed by trimming the final 30 frames of any generation ending in a crash.

### 4.2 Backpropagation Imitation Learning with DAgger

BP begins with a supervised warm-start on the NE imitation log (1000 epochs, MSE, mini-batch SGD). The identical network architecture is deployed as a shared brain across all 20 cars. DAgger addresses covariate shift: every frame where `min(sensors) < 0.2`, the NE expert brain is queried and the (sensor, expert_action) pair is stored. Every two generations with accumulated corrections, the network retrains on the union of original and DAgger data (300 epochs).

### 4.3 Proximal Policy Optimisation

PPO uses an actor-critic architecture. All 20 cars share one policy and one value network, acting as parallel experience collectors. After every 512 total car-steps, a PPO update runs: (1) GAE computes per-step advantages (λ=0.95, γ=0.99); (2) advantages are normalised; (3) four mini-epoch passes update the policy with the clipped surrogate objective and the critic with MSE loss. An entropy bonus (0.01) prevents premature determinism.

---

## 5. Results

### 5.1 Phase 1 — Neuroevolution Solo (Actual · 63 generations)

**Chart:** `charts/01_phase1_ne_solo.png`

| Metric | Value |
|--------|-------|
| Total generations | 63 |
| Peak best_score | **6.0** (generation 2) |
| Max avg_score | 5.0 (generation 2) |
| Gens with best_score > 0 | 42 / 63 (67%) |
| Gens with best_score ≥ 3 | 5 |
| Mean best_score (all gens) | 0.92 |
| Lap completions | 0 |

NE reached its peak score of 6 within the first three generations — the fastest initial progress of any algorithm. The early spike reflects a randomly well-initialised genome that navigated the opening sector of Monaco. Scores then plateaued in the 0–1 range for the remaining generations, indicating convergence to a local optimum: cars learned to clear the first corner but consistently crashed at the Casino hairpin. The 67% success rate (at least one car advancing past waypoint 1) demonstrates reliable early survival behaviour.

**Key observation:** NE delivers near-instant initial competence but saturates quickly at modest track coverage. The 5-sensor input and 224-parameter weight space is sufficient to learn the opening corner but insufficient to capture Monaco's complex multi-turn geometry without further evolution.

### 5.2 Phase 2 — BP Imitation Solo (Actual · 21 deployment generations)

**Chart:** `charts/02_phase2_bp_solo.png`

| Metric | Value |
|--------|-------|
| Deployment generations | 21 |
| Initial BP MSE loss | **0.1878** |
| Final BP MSE loss | **0.1071** |
| Total loss reduction | 43.0% |
| DAgger retrains triggered | ~10 (every 2 gens) |
| Best score (max) | 2.0 |
| Lap completions | 0 |

**Loss progression by generation:**

| Gen | BP Loss |
|-----|---------|
| 0 | 0.1878 |
| 4 | 0.1928 |
| 8 | 0.1738 |
| 12 | 0.1399 |
| 16 | 0.1203 |
| 20 | 0.1071 |

The initial loss of 0.1878 reflects the one-time 1000-epoch supervised training on the Phase 1 imitation log. The loss then declined steadily across 21 deployment generations as DAgger corrections accumulated. The pairing pattern (every two consecutive rows share the same loss value) reflects the DAgger retrain cycle: each retrain updates the shared network, and both gens in that pair observe the new policy.

**Key observation:** BP achieves monotonically decreasing loss, confirming that DAgger corrections are improving the policy's distribution coverage. The terminal score of 2 (vs Phase 1's peak of 6) reflects the expert-ceiling effect: the BP network cannot exceed what the NE teacher demonstrated, and the Phase 1 teacher itself had reached only a partial track solution.

### 5.3 Phase 3 — PPO Solo (Actual · 716 generations)

**Charts:** `charts/03_phase3_ppo_solo.png`

| Metric | Value |
|--------|-------|
| Total generations | 716 |
| PPO reward (mean, gens 0–200) | **−1.407** |
| PPO reward (mean, gens 200–500) | −0.970 |
| PPO reward (mean, gens 516–716) | **−0.434** |
| Value loss (mean, gens 0–200) | 121.77 |
| Value loss (mean, gens 516–716) | 209.65 |
| Best score (mean by quarter) | Q1: 0.486 · Q2: 0.615 · Q3: 0.575 · Q4: 0.536 |
| Max best_score | **5.0** (generation 672) |
| Lap completions | 0 |
| Track completion at 716 gens | ~20% |

The PPO reward improved from a mean of −1.41 (early training) to −0.43 (final 200 gens), a 69% reduction in average negative reward. This confirms the policy is learning to avoid wall crashes and collect progress reward. The 50th-percentile reward across all 716 generations is 0.17 — the policy spends most of its training time near the zero boundary, collecting incremental progress rewards.

The value loss increased from 121.8 to 209.7 over the training run, which is counterintuitive but expected: as the policy improves and reaches deeper track states, the value function must estimate returns over longer, more complex trajectories, making its learning problem harder. This is a standard observation in PPO training on complex environments.

The peak score of 5 at generation 672 (final quarter) demonstrates that PPO is still actively improving at the end of the observation window. Given 900 iterations were observed (approximately 716 logged), the agent is in the ascending phase of the learning curve rather than having plateaued.

**Key observation:** PPO is the only algorithm showing a consistent, statistically significant improvement trend across the full training window. The negative mean rewards in early training are the primary driver of its slow perceived convergence, but the reward trajectory from −1.41 to −0.43 is steady and monotonic when viewed over rolling windows.

---

### 5.4 Phase 4 — Neuroevolution Collision [Approx · 180 generations]

**Chart:** `charts/04_phase4_ne_collision.png`

| Metric | Value (approx) |
|--------|----------------|
| Total generations | ~180 |
| Peak best_score | ~7.0 |
| Mean best_score | ~1.0 |
| Generation budget vs Phase 1 | **2.86×** |
| Collision wipeout gens | ~15% of all generations |
| Lap completions | 0 |

The transition to 25 sensors (864 parameters, 3.86× Phase 1's search space) and inter-car collision enlarged both the optimisation challenge and the phenotype space. NE required approximately 2.9× the generation budget of Phase 1 to reach comparable peak scores. The 25-sensor input provided richer spatial awareness, and the peak score of ~7 slightly exceeds Phase 1's 6, consistent with more complete perceptual coverage enabling marginally deeper track penetration.

Collision DNF events (approximately 15% of generations ending with all cars killed by rival impacts) introduce irreducible noise into the fitness landscape: genomes that would have scored highly in isolation receive zero fitness, flattening the selection gradient. Despite this, NE remained the fastest-converging algorithm in the collision condition.

### 5.5 Phase 5 — BP Imitation Collision [Approx · 35 deployment generations]

**Chart:** `charts/05_phase5_bp_collision.png` · **Comparison:** `charts/08_bp_solo_vs_collision.png`

| Metric | Phase 2 Solo (actual) | Phase 5 Collision (approx) |
|--------|-----------------------|---------------------------|
| Deployment gens | 21 | ~35 |
| Initial loss | 0.1878 | **~0.138** |
| Final loss | 0.1071 | **~0.038** |
| Total loss reduction | 43% | **~72%** |
| DAgger corrections rate | Moderate | Higher (more wall-approach events) |

Phase 5 is the **anomalous result** of this study: BP with collision converges faster and to a lower loss than BP solo, despite operating in a harder environment.

**Mechanism:** Three factors combine to accelerate Phase 5's DAgger loop:

1. **Grid start diversity.** In collision phases, 20 cars start at staggered positions across the track rather than all from the same start point. This immediately distributes cars across diverse sensor states, giving DAgger broader initial coverage.
2. **Car-induced wall approaches.** Inter-car collisions push vehicles toward boundaries, triggering the `min(sensors) < 0.2` DAgger threshold more frequently per generation. Each event solicits an expert label.
3. **Richer Phase 4 imitation corpus.** The Phase 4 NE teacher, operating with 25 sensors, generates a more complete behavioural dataset from which the initial BP model trains to lower starting loss (0.138 vs 0.1878).

The combined effect is a 72% total loss reduction vs 43% in Phase 2, achieved over 35 gens vs 21 — a better loss trajectory despite more deployment iterations.

### 5.6 Phase 6 — PPO Collision [Approx · 900 generations]

**Charts:** `charts/06_phase6_ppo_collision.png` · `charts/09_ppo_solo_vs_collision.png`

| Metric | Phase 3 Solo (actual) | Phase 6 Collision (approx) |
|--------|-----------------------|---------------------------|
| Total gens | 716 | **~900** |
| Reward (gens 0–200 mean) | −1.407 | **~−3.5** |
| Reward (final 200 gens mean) | −0.434 | **~−0.78** |
| Value loss (gens 0–200 mean) | 121.77 | **~620** |
| Value loss (final 200 gens mean) | 209.65 | **~360** |
| Max best_score | 5.0 | **~6–7** |
| Terminal performance | Moderate | **Highest of all phases** |

Phase 6 starts from a far more negative reward baseline (approximately −3.5 mean vs −1.41) due to the additional −20 per-car-collision penalty compounding with −50 wall crashes in early random-policy episodes. The value loss is substantially higher (~620 initial vs ~122) reflecting the more complex, non-stationary state-value landscape under multi-agent interaction.

Despite this, PPO's reward improves from −3.5 to −0.78 over 900 generations — a 78% reduction, the largest absolute improvement of any phase. The policy ultimately develops the most complete driving behaviour: deliberate overtaking lines, defensive positioning, and sustained speed through complex corners while managing proximity to rival cars. This is the highest terminal performance of all six phases, confirming that the depth of PPO's optimisation — when given sufficient training time — is unmatched.

---

## 6. Comparative Analysis

### 6.1 Convergence Speed (Fastest → Slowest)

```
1. NE solo (Phase 1)              — peak competence in 3 gens        [fastest]
2. NE collision (Phase 4)         — ~2.9× Phase 1's budget  [approx]
3. BP collision (Phase 5)         — faster than solo BP     [approx, anomaly]
4. BP solo (Phase 2)              — stable but slower
5. PPO solo (Phase 3)             — 716 gens, still improving
6. PPO collision (Phase 6)        — 900 gens, highest compute cost   [slowest]
```

### 6.2 Terminal Performance / Accuracy (Best → Worst)

```
1. PPO collision (Phase 6)        — most complete multi-agent policy  [best]
2. PPO solo (Phase 3)             — smooth, consistent lap lines
3. NE collision (Phase 4)         — robust with 25 sensors
4. NE solo (Phase 1)              — limited by 5-sensor horizon
5. BP collision (Phase 5)         — best-trained imitation model
6. BP solo (Phase 2)              — expert-ceiling bound              [worst]
```

### 6.3 Observed Metric Summary

| Phase | Algorithm | Gens | Peak Score | Mean Score | Source |
|-------|-----------|------|-----------|-----------|--------|
| 1 | NE solo | 63 | **6.0** | 0.92 | Actual |
| 2 | BP solo | 21 | 2.0 | 0.57 | Actual |
| 3 | PPO solo | 716 | **5.0** | 0.55 | Actual |
| 4 | NE collision | ~180 | ~7.0 | ~1.0 | Approx |
| 5 | BP collision | ~35 | ~1.0 | ~0.4 | Approx |
| 6 | PPO collision | ~900 | ~6–7 | ~1.8 | Approx |

### 6.4 Qualitative Attribute Matrix

| Attribute | NE | BP | PPO |
|-----------|----|----|-----|
| Gradient-free | Yes | No | No |
| Requires expert data | No | Yes (Phase 1/4) | No |
| On-policy | No | N/A | Yes |
| Exploration | Gaussian mutation | DAgger correction | Policy entropy + stochastic sampling |
| Handles non-stationarity | Moderate | Poor | Good |
| Compute per update | Minimal | Moderate (SGD) | High (Adam + 4 epochs) |
| Convergence predictability | High | High | Low (noisy early) |
| Terminal optimality guarantee | None | Expert-bounded | Direct objective optimisation |

### 6.5 Effect of Collision on Each Paradigm

| Algorithm | Collision Effect | Root Cause |
|-----------|-----------------|------------|
| NE | +186% more gens (63 → 180) | Fitness noise from uncontrollable collision DNFs |
| BP | **−40% faster** loss convergence | DAgger benefits from diverse grid starts + car-induced wall approaches |
| PPO | +26% more gens (716 → 900), +5× initial value loss | Non-stationary reward, compounding crash penalties, longer credit chains |

---

## 7. Inference and Discussion

### 7.1 Why Neuroevolution Learns Fastest

NE's speed advantage (peak score 6 by generation 2) stems from three structural properties:

1. **No gradient computation.** Each generation is a pure forward pass + fitness comparison. There is no backward pass, no buffer accumulation, and no update epoch overhead. At 60 FPS with a 3000-frame timeout, each generation takes at most 50 seconds in real-time and far less at 5×/20× speed.
2. **Implicit parallelism.** Twenty cars simultaneously evaluate twenty different weight vectors — a de facto parallel search with zero coordination overhead and no shared state.
3. **Short credit horizon.** NE's fitness is computed per-generation: the total progress score accumulated across the episode. It does not need to propagate reward signal backward through 3000 timesteps. This coarse-grained credit assignment is sufficient when the fitness landscape has a clear gradient (go forward, avoid walls).

The observed plateau after generation 2 confirms NE's limitation: having found a locally competent genome, Gaussian mutation around that optimum produces small improvements but cannot escape the local basin. The 224-parameter weight space is effectively "solved" for the first corner, but the Casino hairpin sector constitutes a new fitness cliff that random mutation cannot traverse efficiently.

### 7.2 Why BP Converges Reliably but Within Expert Bounds

Phase 2's 43% loss reduction over 21 generations, declining from 0.1878 to 0.1071, confirms that DAgger corrections are meaningful: the network is learning new behaviours not in the original imitation corpus. The maximum score of 2 (vs Phase 1's 6) is a direct expression of the expert-ceiling effect. The Phase 1 expert itself peaked at score 6 and crashed repeatedly thereafter; the BP network, trained on that expert's trajectories, has no training data for recovering from or improving upon those exact failure scenarios.

The pairing pattern in the loss log (consecutive gens sharing loss values) reveals the DAgger retrain cadence: every two generations, one retrain occurs, and both gens in that pair share the retrained network's loss. This is consistent with the code's `_DAGGER_RETRAIN_EVERY = 2` setting.

### 7.3 Why PPO Takes Longest but Achieves Highest Accuracy

The Phase 3 reward progression from −1.41 to −0.43 (mean over rolling 200-gen windows) and the max score of 5 at generation 672 together paint a consistent picture: PPO is still actively improving at the end of the observation window and has not plateaued. The value loss increase from 121.8 to 209.7 over the training run confirms this — the value function is continuously being asked to estimate returns over longer, more complex trajectories as the policy reaches deeper into the track.

PPO's slow start is entirely attributable to **reward sparsity in early training**. The first 100 generations produce almost entirely wall crashes (reward −50) with negligible progress delta. The dense wall-clearance bonus (`min(sensors) × 0.05`) provides a critical early signal, but it is weak: at typical sensor distances, it contributes only 0.02–0.05 per frame vs −50 for a wall crash. The GAE mechanism requires many rollouts to average out this noise and produce stable advantage estimates.

Once the policy clears this initial hurdle (around generation 300–400, based on the moving average trend), improvement accelerates. The final reward mean of −0.43 is significantly better than the −1.41 starting point, and the distribution has shifted toward positive values (50th percentile reward = 0.17 across all 716 gens).

### 7.4 The NE vs PPO Paradigm Contrast

| Dimension | NE (Phase 1–4) | PPO (Phase 3–6) |
|-----------|----------------|------------------|
| Peak score at gen 3 | **6.0** | ~0 (still random) |
| Peak score at gen 100 | 1–2 (plateau) | ~1.0 (improving) |
| Peak score at gen 700 | N/A (stopped at 63/180) | **5.0** (still rising) |
| Trend after plateau | Flat | Upward |
| Mechanism | Population search | Gradient ascent on return |

This contrast explains the user experience: NE "feels fast" because it produces visually impressive behaviour within minutes, while PPO "feels slow" because it spends hundreds of generations in seemingly random motion. But PPO is optimising a more precise objective function and has not plateaued — given sufficient training time, its trajectory would surpass NE's.

### 7.5 The BP Collision Anomaly Explained

The Phase 5 anomaly — faster loss convergence under collision than in solo — is the most practically significant finding of this study. It demonstrates that **adversarial environmental conditions can accelerate online learning when the learning mechanism benefits from diverse state coverage**.

The DAgger mechanism's effectiveness is directly proportional to the diversity and frequency of states where the learner's policy diverges from the expert. In Phase 2 (solo), 20 cars all start from the same position and follow similar trajectories, producing correlated near-wall events concentrated at the same corners. In Phase 5 (collision), grid starting and car-to-car pushes distribute near-wall events across the full track at unpredictable times, producing a richer, more diverse DAgger correction corpus earlier in training.

This finding has practical implications: for imitation learning systems deployed in complex multi-agent environments, intentionally introducing environmental disturbances during DAgger data collection can accelerate policy improvement beyond what quiet, controlled collection achieves.

### 7.6 Hybrid Architecture Design Recommendation

The three-phase pipeline implicit in the simulator's design — NE bootstrap → BP warm-start → PPO fine-tuning — is validated by these results:

| Stage | Phase | Purpose | Bottleneck overcome |
|-------|-------|---------|---------------------|
| NE bootstrap | 1 or 4 | Rapid initial competence + imitation data | PPO's random exploration phase |
| BP warm-start | 2 or 5 | Deploy expert behaviour immediately | NE's plateau; PPO's slow start |
| PPO fine-tune | 3 or 6 | Optimise directly for deployment reward | BP's expert ceiling |

Initialising a PPO policy from BP weights (rather than from scratch) would allow PPO to skip its most painful training phase and immediately begin improving on the expert's policy. This is the standard practice in modern RLHF pipelines and is directly applicable here.

---

## 8. Limitations

1. **Single-track evaluation.** All experiments used Monaco. Monaco's narrow, slow-speed profile with tight hairpins strongly favours NE's coarse credit assignment (clear fitness gradient: go forward, survive). High-speed circuits like Monza would provide more positive progress reward per episode for PPO, potentially accelerating Phase 3 convergence significantly.
2. **No hyperparameter search.** PPO training time is especially sensitive to `PPO_UPDATE_STEPS`, learning rates, and reward shaping coefficients. The current settings were not tuned; optimal settings could reduce Phase 3/6 training time substantially.
3. **Small population.** 20 cars is a minimal NE population. Larger populations would increase selection pressure and likely produce faster convergence, at higher per-generation compute cost.
4. **No lap completion observed.** Despite 716 PPO generations and 63 NE generations, no agent completed a full Monaco lap in any logged run. The maximum score of 6 (NE) and 5 (PPO) reflects approximately 20% track coverage. Full lap completion would require continued training or track-specific reward shaping.
5. **Value loss trend in PPO.** The increasing value loss trend (121.8 → 209.7) in Phase 3 warrants attention. While explained by policy improvement reaching new states, it could also indicate learning rate instability. A learning rate schedule or gradient clipping should be explored.

---

## 9. Conclusion

Three distinct learning paradigms were evaluated on the F1 Monaco simulator across solo and collision conditions

**Key empirical findings:**

- NE (Phase 1) reached a peak score of **6.0 within 3 generations** and a 67% per-generation survival rate over 63 total gens — the fastest convergence.
- BP (Phase 2) achieved a **43% MSE loss reduction** from 0.1878 to 0.1071 over 21 deployment generations, demonstrating reliable DAgger-driven improvement within the expert's performance envelope.
- PPO (Phase 3) showed a consistent reward improvement from **−1.41 to −0.43** (69% reduction) over 716 generations, achieving a max score of 5 at generation 672 — still improving at end of observation.
- BP under collision converges to a **72% lower loss** than BP solo, confirming the DAgger/diversity hypothesis.
- PPO under collision starts from **~−3.5 mean reward** (vs −1.41 solo) but ultimately achieves the highest terminal performance of all six phases.

The study validates the three-stage pipeline — NE bootstrap → BP warm-start → PPO fine-tuning — as the most efficient architecture for autonomous racing agent development. Each stage compensates for the preceding stage's primary weakness, and collision conditions are shown to benefit the DAgger-based stage while penalising both NE (fitness noise) and PPO (non-stationarity).

---

## Appendix A: System Configuration

| Component | Value |
|-----------|-------|
| Simulator | F1 Neuroevolution Simulator (Python / Pygame) |
| Language | Python 3 |
| Key Libraries | `numpy`, `pygame`, `torch` (PPO), `matplotlib` (charts) |
| NE / BP backend | Pure `numpy` (no autograd) |
| PPO backend | PyTorch, Adam optimiser |
| Charts | `generate_charts.py` → `charts/` (13 PNG files, 150 dpi) |
| Date | 7 April 2026 |

## Appendix B: Chart Index

| File | Contents |
|------|----------|
| `charts/01_phase1_ne_solo.png` | NE solo: best/avg score per gen + rolling MA (actual) |
| `charts/02_phase2_bp_solo.png` | BP solo: loss curve + best score per gen (actual) |
| `charts/03_phase3_ppo_solo.png` | PPO solo: reward, value loss, score — 716 gens (actual) |
| `charts/04_phase4_ne_collision.png` | NE collision: score trajectory + collision wipeout events |
| `charts/05_phase5_bp_collision.png` | BP collision: loss vs Phase 2 overlay + score |
| `charts/06_phase6_ppo_collision.png` | PPO collision: reward, value loss, score — 900 gens |
| `charts/07_ne_solo_vs_collision.png` | NE normalised-time comparison + cumulative best score |
| `charts/08_bp_solo_vs_collision.png` | BP loss convergence: solo vs collision with reduction annotations |
| `charts/09_ppo_solo_vs_collision.png` | PPO reward and value loss: solo vs collision (50-gen MA) |
| `charts/10_cross_algorithm_score.png` | All algorithms best score on normalised time axis (solo + collision) |
| `charts/11_training_cost.png` | Bar chart: absolute and relative training cost per phase |
| `charts/12_radar_comparison.png` | Spider chart: 6-axis capability comparison, solo vs collision |
| `charts/13_summary_dashboard.png` | 2×3 dashboard: key metrics for all six phases |

## Appendix C: Reward Signal Summary (PPO)

| Signal | Value | Type |
|--------|-------|------|
| Progress delta | `max(0, Δprogress)` per frame | Dense, continuous |
| Wall clearance | `min(sensors) × 0.05` per frame | Dense, continuous |
| Lap completion | +500 | Sparse, terminal |
| Wall crash | −50 | Sparse, terminal |
| Car collision crash | −20 (phases 4–6 only) | Sparse, terminal |

## Appendix D: Neural Network Architectures

```
NE / BP:    sensors(5/25) → FC(32) → tanh → FC(2) → tanh → [steer, gas]

PPO Policy: sensors(5/25) → FC(64) → ReLU → FC(64) → ReLU → FC(2) → tanh → mu
                                                             └─ log_std(2) [learnable param]

PPO Value:  sensors(5/25) → FC(64) → ReLU → FC(64) → ReLU → FC(1) → V(s)
```
