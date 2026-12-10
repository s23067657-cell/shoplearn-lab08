"""Q-learning that can stop and continue; mirrors lab08_core.run_q_learning."""

from dataclasses import dataclass

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95


@dataclass
class Settings:
    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2


class Trainer:
    """Everything the next training day depends on."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.params = ShopParams(order_fixed_cost=settings.fee)
        self.mask = legal_mask(self.params)
        self.q = np.where(self.mask, 0.0, -np.inf)
        self.visits = np.zeros(self.mask.shape)
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        self.rng = np.random.default_rng(agent_seed)
        self.env = InventoryEnv(self.params)
        self.state, _ = self.env.reset(seed=env_seed)
        self.days = 0

    def train(self, days: int) -> None:
        s = self.settings
        for _ in range(days):
            state = self.state
            action = epsilon_greedy(self.q, state, s.epsilon, self.mask, self.rng)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            step = s.alpha / (1.0 + self.visits[state, action] / s.half_life)
            self.visits[state, action] += 1
            q_update(self.q, state, action, reward, next_state, step, GAMMA, self.mask)
            self.state = next_state
            if terminated or truncated:
                self.state, _ = self.env.reset()
            self.days += 1
