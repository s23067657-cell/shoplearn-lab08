"""Value-iteration backup and the two halves of Q-learning."""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma) -> np.ndarray:
    """One-step lookahead q[s, a] = R[s, a] + gamma * sum_s' P[s, a, s'] v[s']."""
    return np.where(mask, reward + gamma * (p_next @ v), -np.inf)


def epsilon_greedy(q, state, epsilon, mask, rng) -> int:
    """Random legal order with probability epsilon, otherwise the best one."""
    if rng.random() < epsilon:
        return int(rng.choice(np.flatnonzero(mask[state])))
    return int(np.where(mask[state], q[state], -np.inf).argmax())


def q_update(q, state, action, reward, next_state, alpha, gamma, mask) -> None:
    """Move q[state, action] towards reward + gamma * best legal value of next_state."""
    target = reward + gamma * q[next_state][mask[next_state]].max()
    q[state, action] += alpha * (target - q[state, action])
