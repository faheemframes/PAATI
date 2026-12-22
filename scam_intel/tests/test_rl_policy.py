"""Tests for the simulated scam-call environment and the Q-learning tactic policy."""
import numpy as np

from scam_intel.rl.env import ACTIONS, SCAMMERS_HELD_OUT, SCAMMERS_TRAIN, ScamCallEnv
from scam_intel.rl.policies import RulePolicy, run_episode, train_q


def test_same_seed_gives_same_call():
    runs = []
    for _ in range(2):
        env = ScamCallEnv(SCAMMERS_TRAIN, seed=7)
        runs.append([run_episode(env, RulePolicy()) for _ in range(20)])
    assert runs[0] == runs[1]


def test_state_does_not_reveal_scammer_type():
    env = ScamCallEnv(SCAMMERS_TRAIN, seed=0)
    assert set(env.observation_names) == {"turn", "fields", "unconfirmed", "mood", "repeat", "rapport", "probes"}


def test_read_back_without_a_captured_value_confirms_nothing():
    env = ScamCallEnv(SCAMMERS_TRAIN, seed=0)
    env.reset()
    _, _, _, info = env.step(ACTIONS.index("read_back"))
    assert info["confirmed"] == 0


def test_state_tracks_the_agents_own_past_moves():
    env = ScamCallEnv(SCAMMERS_TRAIN, seed=3)
    env.reset()
    obs, _, _, _ = env.step(ACTIONS.index("feign_compliance"))
    assert obs[-2:] == (1, 0)
    obs, _, _, _ = env.step(ACTIONS.index("ask_payment_details"))
    assert obs[-2:] == (1, 1)


def test_calls_always_end():
    env = ScamCallEnv(SCAMMERS_TRAIN, seed=1)
    for _ in range(50):
        assert run_episode(env, RulePolicy())["turns"] <= env.max_turns


def test_held_out_scammers_are_not_in_training():
    assert not {s.name for s in SCAMMERS_TRAIN} & {s.name for s in SCAMMERS_HELD_OUT}


def test_training_improves_on_untrained_q_table():
    policy = train_q(episodes=4000, seed=0)
    blank = train_q(episodes=0, seed=0)

    def score(p):
        env = ScamCallEnv(SCAMMERS_TRAIN, seed=99)
        return np.mean([run_episode(env, p)["reward"] for _ in range(500)])

    assert score(policy) > score(blank)
