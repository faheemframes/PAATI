"""Simulated scam call for learning which stalling tactic Paatti should use next.

This is a SIMULATION. The scammer behaviour numbers below are hand-set assumptions,
not estimates from real calls. It exists to compare tactic policies safely offline.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ACTIONS = ["stall_story", "act_confused", "feign_compliance", "ask_payment_details", "read_back"]
FIELDS = 3  # account number, IFSC code, UPI ID
MOODS = ("cooperative", "impatient", "suspicious")


@dataclass(frozen=True)
class Scammer:
    """Hidden traits. Policies never see these."""
    name: str
    patience: float      # higher: tolerates more stalling
    suspicion: float     # higher: repeated or early probing alarms them faster
    disclosure: float    # base chance of giving a payment detail when asked


SCAMMERS_TRAIN = (
    Scammer("digital_arrest", patience=0.75, suspicion=0.35, disclosure=0.55),
    Scammer("kyc_update", patience=0.50, suspicion=0.50, disclosure=0.50),
    Scammer("courier_parcel", patience=0.60, suspicion=0.40, disclosure=0.60),
    Scammer("loan_offer", patience=0.40, suspicion=0.30, disclosure=0.65),
)
SCAMMERS_HELD_OUT = (
    Scammer("wary_professional", patience=0.55, suspicion=0.70, disclosure=0.40),
    Scammer("rushed_caller", patience=0.25, suspicion=0.45, disclosure=0.60),
)


class ScamCallEnv:
    observation_names = ("turn", "fields", "unconfirmed", "mood", "repeat", "rapport", "probes")

    def __init__(self, scammers=SCAMMERS_TRAIN, seed: int = 0, max_turns: int = 24) -> None:
        self.scammers, self.max_turns = tuple(scammers), max_turns
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.scammer = self.scammers[self.rng.integers(len(self.scammers))]
        self.turn = self.captured = self.confirmed = self.repeats = 0
        self.rapport = self.probes = 0  # the agent's own past moves, which it can always see
        self.irritation = self.alarm = self.trust = 0.0
        self.last_action = -1
        return self._observe()

    def _observe(self):
        if self.alarm > 0.45:
            mood = 2
        elif self.irritation > 0.45:
            mood = 1
        else:
            mood = 0
        if self.rng.random() < 0.10:  # tone of voice is read wrongly 10% of the time
            mood = int(self.rng.integers(3))
        turn_bucket = min(self.turn // 4, 4)
        return (turn_bucket, self.captured, self.captured - self.confirmed, mood, min(self.repeats, 2),
                min(self.rapport, 5), min(self.probes, 3))

    def step(self, action: int):
        s, name = self.scammer, ACTIONS[action]
        self.repeats = self.repeats + 1 if action == self.last_action else 0
        self.last_action = action
        self.turn += 1
        self.rapport += name in ("act_confused", "feign_compliance")
        self.probes += name == "ask_payment_details"
        reward = 0.1  # each turn wastes some scammer time

        if name == "stall_story":
            self.irritation += 0.22 * (1 - s.patience)
            self.alarm -= 0.06
        elif name == "act_confused":
            self.irritation += 0.16 * (1 - s.patience)
            self.trust += 0.06
        elif name == "feign_compliance":
            self.irritation -= 0.18
            self.trust += 0.14
            self.alarm += 0.03 * s.suspicion
        elif name == "ask_payment_details":
            self.alarm += 0.24 * s.suspicion * (1.5 - min(self.trust, 1.0))
            chance = s.disclosure * (0.35 + min(self.trust, 0.65)) * (1 - min(self.alarm, 0.9))
            if self.captured < FIELDS and self.rng.random() < chance:
                self.captured += 1
                reward += 1.0
        elif name == "read_back":
            self.irritation += 0.08
            if self.captured > self.confirmed and self.rng.random() < 0.8:
                self.confirmed += 1
                reward += 2.0  # a confirmed value is what an investigator can use

        self.alarm += 0.05 * self.repeats * s.suspicion
        self.irritation += 0.04 * self.repeats
        self.irritation, self.alarm = (float(np.clip(x, 0, 1)) for x in (self.irritation, self.alarm))
        hung_up = self.rng.random() < 0.02 + 0.30 * self.irritation**2 + 0.45 * self.alarm**2
        done = bool(hung_up or self.turn >= self.max_turns)
        return self._observe(), reward, done, {"confirmed": self.confirmed, "turns": self.turn}
