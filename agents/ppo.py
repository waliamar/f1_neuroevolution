import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from core.settings import (
    PPO_HIDDEN, PPO_CLIP, PPO_GAMMA, PPO_LAMBDA,
    PPO_UPDATE_STEPS, PPO_EPOCHS, PPO_ENTROPY_COEF,
)


class PPOPolicy(nn.Module):
    def __init__(self, sensor_count: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(sensor_count, PPO_HIDDEN), nn.ReLU(),
            nn.Linear(PPO_HIDDEN, PPO_HIDDEN), nn.ReLU(),
        )
        self.mu_head = nn.Linear(PPO_HIDDEN, 2)
        self.log_std = nn.Parameter(torch.zeros(2))

    def forward(self, x):
        h = self.net(x)
        mu = torch.tanh(self.mu_head(h))
        std = self.log_std.exp().expand_as(mu)
        return mu, std

    def get_dist(self, x):
        mu, std = self.forward(x)
        return torch.distributions.Normal(mu, std)


class PPOValue(nn.Module):
    def __init__(self, sensor_count: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(sensor_count, PPO_HIDDEN), nn.ReLU(),
            nn.Linear(PPO_HIDDEN, PPO_HIDDEN), nn.ReLU(),
            nn.Linear(PPO_HIDDEN, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class RolloutBuffer:
    def __init__(self):
        self.states: list = []
        self.actions: list = []
        self.log_probs: list = []
        self.rewards: list = []
        self.dones: list = []
        self.values: list = []

    def push(self, states, actions, log_probs, rewards, dones, values):
        """Push one timestep of data for N actors (variable N supported).

        Flattens per-actor experiences immediately so the buffer handles
        changing numbers of alive cars without shape mismatches.
        """
        for i in range(len(states)):
            self.states.append(states[i])
            self.actions.append(actions[i])
            self.log_probs.append(float(log_probs[i]))
            self.rewards.append(float(rewards[i]))
            self.dones.append(float(dones[i]))
            self.values.append(float(values[i]))

    def flush(self) -> dict:
        """Return dict of tensors for PPO update, then clear buffer."""
        result = {
            "states":    torch.tensor(np.array(self.states),    dtype=torch.float32),
            "actions":   torch.tensor(np.array(self.actions),   dtype=torch.float32),
            "log_probs": torch.tensor(self.log_probs,           dtype=torch.float32),
            "rewards":   torch.tensor(self.rewards,             dtype=torch.float32),
            "dones":     torch.tensor(self.dones,               dtype=torch.float32),
            "values":    torch.tensor(self.values,              dtype=torch.float32),
        }
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.values.clear()
        return result

    def __len__(self):
        return len(self.states)


def _compute_gae(rewards: torch.Tensor, values: torch.Tensor,
                 dones: torch.Tensor, last_value: float) -> tuple[np.ndarray, np.ndarray]:
    """A: Generalised Advantage Estimation (Schulman et al. 2015).

    Returns advantages and value-targets (advantages + values) as numpy arrays.
    Uses PPO_LAMBDA from settings — previously stored but never applied.
    """
    N = len(rewards)
    r = rewards.numpy()
    v = values.numpy()
    d = dones.numpy()

    advantages = np.zeros(N, dtype=np.float32)
    last_gae = 0.0

    for t in reversed(range(N)):
        next_val = last_value if t == N - 1 else v[t + 1]
        delta = r[t] + PPO_GAMMA * next_val * (1.0 - d[t]) - v[t]
        last_gae = delta + PPO_GAMMA * PPO_LAMBDA * (1.0 - d[t]) * last_gae
        advantages[t] = last_gae

    returns = advantages + v
    return advantages, returns


class PPOAgent:
    def __init__(self, sensor_count: int):
        self.sensor_count = sensor_count
        self.policy = PPOPolicy(sensor_count)
        self.value = PPOValue(sensor_count)
        self.opt_policy = optim.Adam(self.policy.parameters(), lr=3e-4)
        self.opt_value = optim.Adam(self.value.parameters(), lr=1e-3)
        self.buffer = RolloutBuffer()
        self._step_count = 0

    def act(self, states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """states shape (N, sensor_count) → actions (N,2), log_probs (N,)"""
        with torch.no_grad():
            t = torch.tensor(states, dtype=torch.float32)
            dist = self.policy.get_dist(t)
            actions = dist.sample()
            actions = torch.clamp(actions, -1.0, 1.0)
            log_probs = dist.log_prob(actions).sum(dim=-1)
        return actions.numpy(), log_probs.numpy()

    def get_values(self, states: np.ndarray) -> np.ndarray:
        """Return value estimates for states."""
        with torch.no_grad():
            t = torch.tensor(states, dtype=torch.float32)
            return self.value(t).numpy()

    def update(self, buffer: RolloutBuffer, last_value: float = 0.0) -> tuple[float, float]:
        """PPO update with GAE (A), multiple epochs (B), entropy bonus (C)."""
        data = buffer.flush()
        states    = data["states"]
        actions   = data["actions"]
        old_lp    = data["log_probs"]
        rewards   = data["rewards"]
        dones     = data["dones"]
        values    = data["values"]

        # A: compute GAE advantages and returns
        advantages_np, returns_np = _compute_gae(rewards, values, dones, last_value)
        advantages_t = torch.tensor(advantages_np, dtype=torch.float32)
        returns_t    = torch.tensor(returns_np,    dtype=torch.float32)
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        total_policy_loss = 0.0
        total_value_loss  = 0.0

        # B: multiple epochs over the same rollout
        for _ in range(PPO_EPOCHS):
            dist   = self.policy.get_dist(states)
            new_lp = dist.log_prob(actions).sum(dim=-1)
            ratio  = (new_lp - old_lp).exp()

            surr1 = ratio * advantages_t
            surr2 = torch.clamp(ratio, 1 - PPO_CLIP, 1 + PPO_CLIP) * advantages_t

            # C: entropy bonus — discourages premature determinism
            entropy     = dist.entropy().sum(dim=-1).mean()
            policy_loss = -torch.min(surr1, surr2).mean() - PPO_ENTROPY_COEF * entropy

            self.opt_policy.zero_grad()
            policy_loss.backward()
            self.opt_policy.step()

            pred_vals  = self.value(states)
            value_loss = nn.functional.mse_loss(pred_vals, returns_t)

            self.opt_value.zero_grad()
            value_loss.backward()
            self.opt_value.step()

            total_policy_loss += policy_loss.item()
            total_value_loss  += value_loss.item()

        return total_policy_loss / PPO_EPOCHS, total_value_loss / PPO_EPOCHS
