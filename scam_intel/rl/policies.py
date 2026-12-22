"""Tactic policies: random, hand-written rule, and tabular Q-learning."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .env import ACTIONS, FIELDS, SCAMMERS_TRAIN, ScamCallEnv

A = {name: i for i, name in enumerate(ACTIONS)}


class RandomPolicy:
    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs) -> int:
        return int(self.rng.integers(len(ACTIONS)))


class RulePolicy:
    """Hand-written tactic order. `rapport_first` is tuned on the training scammers only."""

    def __init__(self, rapport_first: int = 2) -> None:
        self.rapport_first = rapport_first

    def act(self, obs) -> int:
        _, captured, unconfirmed, mood, repeat, rapport, _ = obs
        if unconfirmed:
            return A["read_back"]
        if mood == 1:
            return A["feign_compliance"]
        if mood == 2:
            return A["stall_story"]
        if rapport < self.rapport_first:
            return A["feign_compliance"] if repeat < 1 else A["act_confused"]
        if captured < FIELDS:
            return A["ask_payment_details"] if repeat < 1 else A["feign_compliance"]
        return A["stall_story"] if repeat < 1 else A["feign_compliance"]


def tune_rule(seed: int, episodes: int = 2000) -> RulePolicy:
    """Give the baseline a fair chance: pick its one setting on the training scammers."""
    def score(n: int) -> float:
        env = ScamCallEnv(SCAMMERS_TRAIN, seed=900_000 + seed)
        return float(np.mean([run_episode(env, RulePolicy(n))["reward"] for _ in range(episodes)]))
    return RulePolicy(max(range(6), key=score))


class QPolicy:
    """Greedy over learned action values; states never seen in training act randomly."""

    def __init__(self) -> None:
        self.q = defaultdict(lambda: np.zeros(len(ACTIONS)))
        self.fallback = RandomPolicy(0)

    def act(self, obs) -> int:
        return int(np.argmax(self.q[obs])) if obs in self.q else self.fallback.act(obs)


def train_q(episodes: int, seed: int, gamma: float = 0.97, lam: float = 0.9) -> QPolicy:
    """Q-learning with lambda-returns, epsilon decaying 1.0 -> 0.05.

    The scammer's trust is hidden, so one-step targets blur states together;
    longer returns pass the value of late confirmations back to early turns.
    """
    policy, env = QPolicy(), ScamCallEnv(SCAMMERS_TRAIN, seed=seed)
    rng = np.random.default_rng(seed + 10_000)
    visits = defaultdict(lambda: np.zeros(len(ACTIONS)))
    for ep in range(episodes):
        eps = max(0.05, 1.0 - ep / (0.7 * episodes))
        obs, done, steps = env.reset(), False, []
        while not done:
            a = int(rng.integers(len(ACTIONS))) if rng.random() < eps else int(np.argmax(policy.q[obs]))
            nxt, r, done, _ = env.step(a)
            steps.append((obs, a, r, nxt, done))
            obs = nxt
        g = 0.0
        for o, a, r, nxt, end in reversed(steps):
            g = r if end else r + gamma * ((1 - lam) * policy.q[nxt].max() + lam * g)
            visits[o][a] += 1
            policy.q[o][a] += (g - policy.q[o][a]) / visits[o][a] ** 0.7
    return policy


def run_episode(env: ScamCallEnv, policy) -> dict:
    obs, done, total, info = env.reset(), False, 0.0, {}
    while not done:
        obs, r, done, info = env.step(policy.act(obs))
        total += r
    return {"reward": round(total, 6), "confirmed": info["confirmed"], "turns": info["turns"]}
